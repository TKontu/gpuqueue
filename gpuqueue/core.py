"""Lease model and scheduler. Pure logic over a list of leases; no I/O except SQLite in Store."""
from __future__ import annotations

import bisect
import functools
import hashlib
import itertools
import json
import re
import secrets
import sqlite3
import statistics
import threading
import time
import tomllib
import uuid
from dataclasses import dataclass, field

from . import advice

HEARTBEAT_TTL = 300        # s without heartbeat before a heartbeat lease expires
GRACE = 900                # s past est_end before a non-heartbeat lease expires
TURN_WEIGHT = 1.0          # how far a project stands back per second of whole-pool time it has used
REPLAN = 10                # s a plan stays valid when nothing has changed


class ClaimError(ValueError):
    pass


# ---------------------------------------------------------------- resources

@dataclass
class Resources:
    pools: dict
    services: dict
    device_pool: dict = field(default_factory=dict)   # device index -> pool name
    load_times: dict = field(default_factory=dict)    # [load_times] seed / override, seconds
    priority: dict = field(default_factory=dict)      # [priority] high / medium repositories, aliases
    live_ids: object = None                           # () -> model ids known to llama-swap
    live: dict = field(default_factory=dict)          # [live] services and their limits

    @classmethod
    def load(cls, path: str) -> "Resources":
        with open(path, "rb") as f:
            cfg = tomllib.load(f)
        r = cls(cfg.get("pools", {}), cfg.get("services", {}), load_times=cfg.get("load_times", {}), priority=cfg.get("priority", {}),
                live=cfg.get("live", {}))
        for name, p in r.pools.items():
            if p["kind"] == "device":
                for d in p["devices"]:
                    r.device_pool[d] = name
        return r


    def external_placement(self, name: str) -> bool:
        return self.services.get(name, {}).get("placement") == "llamaswap"

    @functools.cached_property
    def keep_free(self) -> set[int]:
        """Cards of services marked keep_free (e.g. MinerU loading on request): other jobs get them last."""
        return {d for s in self.services.values() if s.get("keep_free")
                for d in (s["keep_free"] if isinstance(s["keep_free"], list) else s.get("devices", []))}

    def usable(self, pool: str) -> list[int]:
        """Devices of a pool that take new direct leases (paused cards left out)."""
        p = self.pools[pool]
        return [d for d in p["devices"] if str(d) not in p.get("paused", {})]

    def svc_devices(self, c: dict) -> list[int]:
        """Devices a service claim really uses: by key prefix if configured, else the service's."""
        svc = self.services[c["name"]]
        for prefix, devs in svc.get("key_devices", {}).items():
            if c.get("key", "").startswith(prefix):
                return devs
        return svc.get("devices", [])

    def key_options(self, name: str, key: str) -> list[str]:
        """Per-card ids for a plain model name (qwen -> c0.qwen, c2.qwen) on cards that are not paused.
        Empty: the key is already a full id, or it is unknown and stands for all service devices."""
        svc = self.services[name]
        ids = self.live_ids() if self.live_ids else set()
        if not ids:            # llama-swap unreachable: fall back to its config file
            try:
                with open(svc["catalog"]) as f:
                    ids = set(re.findall(r'^  "([^"]+)":\s*$', f.read(), re.M))
            except (KeyError, OSError):
                return []
        # Before any exact match: llama-swap may list the plain name too, as a selector over the cards.
        cards = {p + key: d for p, d in svc.get("key_devices", {}).items() if p + key in ids}
        usable = [k for k, devs in cards.items() if all(d in self.usable(self.device_pool[d]) for d in devs)]
        if cards and not usable:
            raise ClaimError(f"every card that can run {key!r} is paused")
        return usable


# ---------------------------------------------------------------- claims
# Syntax (one string per claim):
#   gpu.3090:2         any 2 whole devices of the pool (picked at grant)
#   gpu.a2000#4        whole device 4, exclusive
#   gpu.a2000#2:6GB    6 GB of VRAM on device 2 (shared with other VRAM claims)
#   gpu.a2000:6GB      6 GB of VRAM on any one device of the pool (picked at grant)
#   cpu:8  ram:64      counted amounts
#   llm=qwen3.6-35b    a llama-swap model; the card is picked at grant (c0.<model>/c2.<model> pin it)
#   tei  tei:2         service slots (default 1)

CLAIM_RE = re.compile(
    r"^(?P<name>[a-z0-9._-]+)"
    r"(?:#(?P<dev>\d+))?"
    r"(?:=(?P<key>[A-Za-z0-9._:/@+-]+))?"
    r"(?::(?P<amt>\d+(?:\.\d+)?)(?P<unit>GB|gb|G)?)?$"
)


def parse_claim(s: str, res: Resources) -> dict:
    m = CLAIM_RE.match(s.strip())
    if not m:
        raise ClaimError(f"bad claim syntax: {s!r}")
    name, dev, key, amt, unit = m["name"], m["dev"], m["key"], m["amt"], m["unit"]
    if name in res.services:
        svc = res.services[name]
        if svc.get("keyed"):
            if not key:
                raise ClaimError(f"{name} needs a key, e.g. {name}=<model>")
            opts = res.key_options(name, key)
            return {"t": "svc", "name": name, "key": key, "n": 1, "raw": s, **({"options": opts} if opts else {})}
        if key or dev:
            raise ClaimError(f"{name}: unexpected key/device")
        c = {"t": "svc", "name": name, "n": int(float(amt or 1)), "raw": s}
        if svc.get("variants"):           # one copy per card, e.g. a2.mineru / a4.mineru: any free card will do
            opts = [v for v in svc["variants"]
                    if all(d in res.usable(res.device_pool[d]) for d in res.svc_devices({"name": name, "key": v}))]
            if not opts:
                raise ClaimError(f"every card that can run {name} is paused")
            c.update(key=name, options=opts)
        return c
    if name not in res.pools:
        raise ClaimError(f"unknown resource {name!r} (have: {', '.join([*res.pools, *res.services])})")
    pool = res.pools[name]
    if pool["kind"] == "counted":
        if dev or key or not amt:
            raise ClaimError(f"{name} needs an amount, e.g. {name}:8")
        n = float(amt)
        if n > pool["capacity"]:
            raise ClaimError(f"{name}:{amt} exceeds capacity {pool['capacity']}")
        return {"t": "count", "name": name, "n": n, "raw": s}
    # device pool
    if key:
        raise ClaimError(f"{name}: unexpected key")
    if dev is not None:
        d = int(dev)
        if d not in pool["devices"]:
            raise ClaimError(f"device {d} is not in {name} {pool['devices']}")
        if d not in res.usable(name):
            raise ClaimError(f"GPU {d} is paused: {pool['paused'][str(d)]}. Do not run on it anyway; "
                             f"use another card of {name}: {res.usable(name)}")
        if amt and unit:
            gb = float(amt)
            if gb > pool["vram_gb"]:
                raise ClaimError(f"{gb} GB exceeds {pool['vram_gb']} GB on device {d}")
            return {"t": "vram", "dev": d, "gb": gb, "raw": s}
        if amt:
            raise ClaimError(f"{s}: use #<dev> alone for exclusive or #<dev>:<n>GB for VRAM")
        return {"t": "excl", "dev": d, "raw": s}
    if unit:
        gb = float(amt)
        if not 0 < gb <= pool["vram_gb"] or not res.usable(name):
            raise ClaimError(f"{s}: no usable {name} card has {amt} GB")
        return {"t": "anyvram", "pool": name, "gb": gb, "raw": s}
    n = int(float(amt or 1))
    if n > len(res.usable(name)):
        raise ClaimError(f"{name} has only {len(res.usable(name))} usable devices")
    return {"t": "any", "pool": name, "n": n, "raw": s}


# ---------------------------------------------------------------- usage / fit

class Usage:
    """Aggregate of what a set of granted leases holds."""

    def __init__(self, res: Resources):
        self.res = res
        self.excl: dict[int, str] = {}           # dev -> lease id
        self.vram: dict[int, float] = {}
        self.dev_svc: dict[int, int] = {}        # dev -> number of service holders using it
        self.dev_full: set[int] = set()          # devs held by a service that fills the card
        self.svc_n: dict[str, int] = {}
        self.svc_at: dict[tuple, str] = {}       # (service, dev) -> key ("" if not keyed)
        self.count: dict[str, float] = {}

    def add(self, claims: list[dict], lid: str = ""):
        for c in claims:
            t = c["t"]
            if t == "excl":
                self.excl[c["dev"]] = lid
            elif t == "vram":
                self.vram[c["dev"]] = self.vram.get(c["dev"], 0) + c["gb"]
            elif t == "count":
                self.count[c["name"]] = self.count.get(c["name"], 0) + c["n"]
            elif t == "svc":
                self.svc_n[c["name"]] = self.svc_n.get(c["name"], 0) + c["n"]
                for d in self.res.svc_devices(c):
                    self.svc_at[c["name"], d] = c.get("key", "")
                    self.dev_svc[d] = self.dev_svc.get(d, 0) + 1
                    if not self.res.services[c["name"]].get("shares_vram"):
                        self.dev_full.add(d)

    def dev_free(self, d: int) -> bool:
        return d not in self.excl and not self.vram.get(d) and not self.dev_svc.get(d)

    def copy(self) -> "Usage":
        u = Usage(self.res)
        for k, v in self.__dict__.items():
            if k != "res":
                setattr(u, k, v.copy())
        return u

    def fit(self, claims: list[dict]) -> list[dict] | None:
        """The claims if they fit beside this usage, else None. Takes concrete claims (see choices)."""
        out, taken, mine = [], set(), {}
        for c in claims:
            t = c["t"]
            if t == "excl":
                if not self.dev_free(c["dev"]) or c["dev"] in taken:
                    return None
                taken.add(c["dev"])
                out.append(c)
            elif t == "vram":
                d = c["dev"]
                cap = self.res.pools[self.res.device_pool[d]]["vram_gb"]
                if d in self.excl or d in taken or d in self.dev_full or self.vram.get(d, 0) + mine.get(d, 0) + c["gb"] > cap:
                    return None
                mine[d] = mine.get(d, 0) + c["gb"]
                out.append(c)
            elif t == "count":
                if self.count.get(c["name"], 0) + c["n"] > self.res.pools[c["name"]]["capacity"]:
                    return None
                out.append(c)
            elif t == "svc":
                svc = self.res.services[c["name"]]
                devs = self.res.svc_devices(c)
                if any(d in self.excl or d in taken for d in devs):
                    return None
                if not svc.get("shares_vram") and any(self.vram.get(d) for d in devs):
                    return None
                # services that exclude each other clash only on a device both use
                rivals = [o for o, s2 in self.res.services.items()
                          if o in svc.get("excludes", []) or c["name"] in s2.get("excludes", [])]
                if any((o, d) in self.svc_at for o in rivals for d in devs):
                    return None
                if svc.get("keyed"):
                    if any(self.svc_at.get((c["name"], d), c["key"]) != c["key"] for d in devs):
                        return None
                elif self.svc_n.get(c["name"], 0) + c["n"] > svc.get("capacity", 1):
                    return None
                out.append(c)
        return out


# ---------------------------------------------------------------- planning

def choices(claims: list[dict], res: Resources) -> list[list[dict]]:
    """Every concrete form of the claims: which card for a plain model name, 'any' card or 'any' VRAM share.
    Entries gq chose itself are marked picked."""
    per = []
    for c in claims:
        base = {k: v for k, v in c.items() if k != "options"}
        if c.get("options"):
            ext = {"external": 1, "model": c["key"], "options": c["options"]} if res.external_placement(c["name"]) else {}
            per.append([[{**base, "key": k, "picked": 1, **ext}] for k in c["options"]])
        elif c["t"] == "any":
            per.append([[{"t": "excl", "dev": d, "raw": c["raw"], "picked": 1} for d in ds]
                        for ds in itertools.combinations(res.usable(c["pool"]), c["n"])])
        elif c["t"] == "anyvram":
            per.append([[{"t": "vram", "dev": d, "gb": c["gb"], "raw": c["raw"], "picked": 1}] for d in res.usable(c["pool"])])
        else:
            per.append([[c]])
    out = []
    for combo in itertools.product(*per):
        flat, at = [c for part in combo for c in part], {}
        for c in flat:
            if c["t"] == "svc" and "key" in c:
                for d in res.svc_devices(c):
                    at.setdefault(d, []).append(c)
        # never choose two different models of one lease onto the same card
        if not any(len({c["key"] for c in v}) > 1 and any(c.get("picked") for c in v) for v in at.values()):
            out.append(flat)
    return out


class Timeline:
    """Planned use of everything from now on: consecutive segments, the last one open-ended."""

    def __init__(self, res: Resources, now: float):
        self.res, self.t, self.u = res, [now], [Usage(res)]

    def _split(self, t):
        i = bisect.bisect_left(self.t, t)
        if i == len(self.t) or self.t[i] != t:
            self.t.insert(i, t)
            self.u.insert(i, self.u[i - 1].copy())
        return i

    def add(self, claims, start, end, lid=""):
        i, j = self._split(start), self._split(end)
        for k in range(i, j):
            self.u[k].add(claims, lid)

    def earliest(self, claims, duration):
        """(start, finish_by) for concrete claims: the first gap of this length, and when the gap closes (None: never)."""
        start = None
        for t, u in zip(self.t, self.u):
            if start is not None and t >= start + duration:
                break
            if u.fit(claims) is None:
                start = None
            elif start is None:
                start = t
        if start is None:
            return None
        return start, next((t for t, u in zip(self.t, self.u) if t > start and u.fit(claims) is None), None)

    def place(self, options, duration, rank=None):
        """(start, finish_by, claims) for the choice that can start first; ties go to the preferred card."""
        best = None
        for n, claims in enumerate(options):
            r = self.earliest(claims, duration)
            if r is None or (best and r[0] > best[0][0]):
                continue
            key = (r[0], self._score(claims, self.u[bisect.bisect_left(self.t, r[0])], rank), n)
            if best is None or key < best[0]:
                best = (key, r[1], claims)
        return (best[0][0], best[1], best[2]) if best else None

    def _score(self, claims, usage, rank):
        score = 0.0
        for c in claims:
            if not c.get("picked"):
                continue
            if c["t"] in ("vram", "excl") and c["dev"] in self.res.keep_free:
                score += 10      # e.g. MinerU fills that card when it loads: use it last
            if c["t"] == "vram":
                score += usage.vram.get(c["dev"], 0) / 100        # spread small jobs over the cards
            elif c["t"] == "excl":
                score += rank(None, c["dev"]) if rank else 0
            else:
                for d in self.res.svc_devices(c):
                    shared = usage.svc_at.get((c["name"], d)) == c["key"]
                    score += -1 if shared else rank(c["key"], d) if rank else 0
        return score


def kind(claims: list[dict], res: Resources) -> str:
    """The scarcest thing a lease uses; projects take turns per kind."""
    for c in claims:
        if c["t"] in ("any", "anyvram"):
            return c["pool"]
        devs = [c["dev"]] if "dev" in c else res.svc_devices(c) if c["t"] == "svc" else []
        if devs:
            return res.device_pool.get(devs[0], "service")
    return claims[0]["name"]


def uses_llama_swap(claims: list[dict]) -> bool:
    return any(c["t"] == "svc" and c["name"] in ("llm", "comfyui", "comfyui.a2000", "mineru") for c in claims)


def share(claims: list[dict], kind_: str, res: Resources) -> float:
    """Fraction of that pool a lease takes."""
    pool, x = res.pools.get(kind_), 0.0
    if not pool:
        return 1.0
    for c in claims:
        if pool["kind"] == "counted":
            x += c["n"] / pool["capacity"] if c["t"] == "count" and c["name"] == kind_ else 0
        elif c["t"] == "any":
            x += c["n"] / len(pool["devices"]) if c["pool"] == kind_ else 0
        elif c["t"] == "anyvram" or c["t"] == "vram" and res.device_pool.get(c["dev"]) == kind_:
            x += c["gb"] / pool["vram_gb"] / len(pool["devices"])
        elif c["t"] == "excl":
            x += 1 / len(pool["devices"]) if res.device_pool.get(c["dev"]) == kind_ else 0
        elif c["t"] == "svc":
            devs = res.svc_devices({**c, "key": c["options"][0]} if c.get("options") else c)
            x += sum(res.device_pool.get(d) == kind_ for d in devs) / len(pool["devices"]) / res.services[c["name"]].get("capacity", 1)
    return min(1.0, x)


def group(holder: dict, res: Resources) -> str:
    """Who takes turns: the main repository, shared by all its worktrees and agents."""
    p, name = res.priority, holder.get("repo")
    if not name:          # older clients: recognise a listed repository by its folder name
        known = [*p.get("high", []), *p.get("medium", []), *p.get("aliases", {})]
        folders = [p for p in (holder.get("cwd") or "").split("/") if p]
        name = next((k for f in folders for k in sorted(known, key=len, reverse=True) if f == k or f.startswith(k + "-")),
                    holder.get("project") or "?")
    return p.get("aliases", {}).get(name, name)


LEVELS = ("low", "medium", "high", "live")
LIVE = 3


def live_conf(res: Resources) -> dict:
    """[live] in resources.toml: services that may use the live level, and the limits that protect other work."""
    c = res.live
    return {"services": list(c.get("services", [])), "max_est": 60.0 * c.get("max_est_min", 15),
            "budget": 60.0 * c.get("card_min_per_hour", 30), "cards": float(c.get("cards", 1))}


def is_live(holder: dict, res: Resources) -> bool:
    """Only a service that says so and whose repository the owner listed; never an agent's job."""
    return bool(holder.get("service")) and holder.get("repo") in live_conf(res)["services"]


def level(repo: str, res: Resources, holder: dict | None = None) -> int:
    """3 live (listed services only), 2 high, 1 medium, 0 low."""
    if holder is not None and is_live(holder, res):
        return LIVE
    return 2 if repo in res.priority.get("high", []) else 1 if repo in res.priority.get("medium", []) else 0


# ---------------------------------------------------------------- store

SCHEMA = """
create table if not exists leases (
  id text primary key,
  state text not null,            -- queued granted released expired cancelled
  holder text not null,           -- json {project, agent, pane, host, pid, note}
  claims text not null,           -- json list as requested
  granted_claims text,            -- json list, 'any' resolved
  priority integer not null default 0,
  heartbeat integer not null default 0,
  duration real not null,         -- planned seconds
  created real not null,
  granted_at real,
  est_end real,                   -- set at grant (granted_at + duration), revisable
  last_hb real,
  ended_at real,
  end_reason text,
  revisions integer not null default 0
);
create table if not exists events (
  ts real not null, lease text, kind text not null, data text
);
create table if not exists model_loads (ts real not null, model text not null, seconds real not null);
create index if not exists leases_granted on leases (granted_at);
create index if not exists leases_state on leases (state);
create index if not exists events_lease on events (lease);
create table if not exists settings (key text primary key, value text not null);
create table if not exists cloud_usage (
  ts real not null, project text not null, provider text not null, sku text,
  units real, unit text, cost real, currency text default 'USD', note text
);
"""


def locked(f):
    @functools.wraps(f)
    def g(self, *a, **k):
        with self.lock:
            return f(self, *a, **k)
    return g


class Store:
    def __init__(self, path: str, res: Resources):
        self.res = res
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("pragma journal_mode=wal")
        self.db.executescript(SCHEMA)
        self.db.executescript(advice.SCHEMA)
        if "finish_by" not in [r[1] for r in self.db.execute("pragma table_info(leases)")]:
            self.db.execute("alter table leases add column finish_by real")   # went ahead of a waiting job
        if "pass_sha256" not in [r[1] for r in self.db.execute("pragma table_info(leases)")]:
            self.db.execute("alter table leases add column pass_sha256 text")
        self._bookings, self._version = None, int(time.time())       # version differs after a restart
        self.plan, self.planned = {}, (0.0, -1)      # queued lease id -> planned start; (time, db change count)
        self.lock = threading.RLock()
        self.started = time.time()       # holders could not heartbeat before this
        self.rank = None         # (model id, device) -> preference for that card, low is better
        self.placed = None       # (plain model, options) -> loaded/starting card id, or None
        self.changed = threading.Condition(self.lock)

    # -- helpers
    def _event(self, lid, kind, **data):
        self.db.execute("insert into events values (?,?,?,?)", (time.time(), lid, kind, json.dumps(data)))

    def _rows(self, where="1", args=()):
        return [dict(r) for r in self.db.execute(f"select * from leases where {where} order by priority desc, created", args)]

    def get(self, lid):
        with self.lock:   # one connection shared by all request threads
            r = self.db.execute("select * from leases where id=?", (lid,)).fetchone()
        return dict(r) if r else None

    # -- operations
    def create(self, holder: dict, claims: list[str], duration: float, priority=0, heartbeat=False):
        if not claims:
            raise ClaimError("at least one claim is required")
        if duration <= 0:
            raise ClaimError("estimate must be positive")
        parsed = [parse_claim(c, self.res) for c in claims]
        if is_live(holder, self.res) and duration > live_conf(self.res)["max_est"]:
            raise ClaimError(f"a live lease is estimated at most {live_conf(self.res)['max_est'] / 60:.0f} min;"
                             " book a smaller batch, or extend while it runs")
        mw = holder.get("max_wait")
        if mw is not None and not (isinstance(mw, (int, float)) and not isinstance(mw, bool) and mw > 0):
            raise ClaimError("max_wait must be a positive number of seconds")
        if not any(Usage(self.res).fit(c) for c in choices(parsed, self.res)):
            raise ClaimError("these claims can never be granted together, even on an empty machine")
        lid = uuid.uuid4().hex[:10]
        now = time.time()
        with self.lock:
            self.db.execute(
                "insert into leases (id,state,holder,claims,priority,heartbeat,duration,created,last_hb)"
                " values (?,?,?,?,?,?,?,?,?)",
                (lid, "queued", json.dumps(holder), json.dumps(parsed), int(priority), int(bool(heartbeat)), duration, now, now),
            )
            secret = "gqp_" + secrets.token_urlsafe(32)      # only its hash is kept; the caller gets it once
            self.db.execute("update leases set pass_sha256=? where id=?", (hashlib.sha256(secret.encode()).hexdigest(), lid))
            self._event(lid, "requested", claims=claims, duration=duration)
            self.schedule()
            return {**self.get(lid), "pass": secret}

    def heartbeat(self, lid):
        with self.lock:
            self.db.execute("update leases set last_hb=? where id=? and state in ('queued','granted')", (time.time(), lid))
            return self.get(lid)

    def revise(self, lid, est_end: float):
        with self.lock:
            l = self.get(lid)
            if not l or l["state"] not in ("queued", "granted"):
                raise ClaimError("lease is not active")
            now = time.time()
            if l["state"] == "granted":
                self.db.execute("update leases set est_end=?, last_hb=?, revisions=revisions+1 where id=?", (est_end, now, lid))
            else:  # queued: revise the planned duration
                self.db.execute("update leases set duration=?, last_hb=?, revisions=revisions+1 where id=?",
                                (max(60.0, est_end - now), now, lid))
            self._event(lid, "revised", est_end=est_end, old=l["est_end"])
            self.schedule()
            return self.get(lid)

    def reclaim(self, lid, raw: list[str]):
        """Change a lease's claims. Queued: anything, and it keeps its place in the queue.
        Granted: only smaller, within what it holds (a whole card to a share of it, fewer threads, fewer services)."""
        with self.lock:
            l = self.get(lid)
            if not l or l["state"] not in ("queued", "granted"):
                raise ClaimError("lease is not active")
            new = [parse_claim(x, self.res) for x in raw]
            if not new:
                raise ClaimError("give at least one claim; release the lease to give everything back")
            if l["state"] == "queued":
                choices(new, self.res)
                self.db.execute("update leases set claims=? where id=?", (json.dumps(new), lid))
            else:
                held = json.loads(l["granted_claims"])
                whole = {c["dev"] for c in held if c["t"] == "excl"}
                share = {c["dev"]: c["gb"] for c in held if c["t"] == "vram"}
                threads = {c["name"]: c["n"] for c in held if c["t"] == "count"}
                svcs = [(c["name"], c.get("key")) for c in held if c["t"] == "svc"]
                for c in new:
                    ok = (c["t"] == "vram" and (c["dev"] in whole or c["gb"] <= share.get(c["dev"], -1))) or \
                         (c["t"] == "excl" and c["dev"] in whole) or \
                         (c["t"] == "count" and c["n"] <= threads.get(c["name"], -1)) or \
                         (c["t"] == "svc" and (c["name"], c.get("key")) in svcs) or \
                         (c["t"] == "svc" and any(x["t"] == "svc" and x["raw"] == c["raw"] for x in held))
                    if not ok:
                        raise ClaimError(f"{c['raw']}: a running lease can only shrink within what it holds"
                                         f" ({' '.join(x['raw'] if x['t'] != 'excl' else f'gpu#{x["dev"]}' for x in held)});"
                                         " name the card it has, e.g. gpu.a2000#2:4GB")
                keep = []
                for c in new:
                    if c["t"] == "svc":
                        c = next(x for x in held if x["t"] == "svc" and (x["raw"] == c["raw"] or (x["name"], x.get("key")) == (c["name"], c.get("key"))))
                    keep.append(c)
                self.db.execute("update leases set claims=?, granted_claims=? where id=?", (json.dumps(new), json.dumps(keep), lid))
            self._event(lid, "reclaimed", claims=raw, old=[c["raw"] for c in json.loads(l["claims"])])
            self.schedule()
            return self.get(lid)

    def end(self, lid, state="released", reason=""):
        with self.lock:
            l = self.get(lid)
            if not l:
                raise ClaimError("no such lease")
            if l["state"] in ("queued", "granted"):
                if l["state"] == "queued" and state == "released":
                    state = "cancelled"
                self.db.execute("update leases set state=?, ended_at=?, end_reason=? where id=?", (state, time.time(), reason, lid))
                self._event(lid, state, reason=reason)
                self.schedule()
            return self.get(lid)

    # -- scheduler
    def expire(self, now):
        for l in self._rows("state in ('queued','granted')"):
            if l["heartbeat"]:
                dead = now - max(l["last_hb"], self.started) > HEARTBEAT_TTL
            elif l["state"] == "granted":
                dead = now > max(l["est_end"] + GRACE, self.started + HEARTBEAT_TTL)
            else:
                dead = now - max(l["last_hb"], self.started) > max(HEARTBEAT_TTL, 3600)   # abandoned queue entry
            mw = json.loads(l["holder"]).get("max_wait") if l["state"] == "queued" else None
            if not dead and mw and now - l["created"] > mw:
                self.db.execute("update leases set state='cancelled', ended_at=?, end_reason='max_wait' where id=?", (now, l["id"]))
                self._event(l["id"], "cancelled", reason="max_wait")
            if dead:
                self.db.execute("update leases set state='expired', ended_at=?, end_reason=? where id=?",
                                (now, "no heartbeat" if l["heartbeat"] else "past est_end + grace", l["id"]))
                self._event(l["id"], "expired")

    def _sync_placed(self):
        """Read back which card llama-swap chose for externally-placed plain models, and keep unconfirmed
        tentative slots off cards that are now occupied."""
        if not self.placed:
            return
        granted = self._rows("state='granted'")
        claims_by = {g["id"]: json.loads(g["granted_claims"]) for g in granted}
        dirty = set()
        for gid, claims in claims_by.items():
            for c in claims:
                if not c.get("external"):
                    continue
                actual = self.placed(c["model"], c.get("options") or [])
                if actual and (c["key"] != actual or not c.get("confirmed")):
                    c["key"], c["confirmed"] = actual, 1
                    dirty.add(gid)
        # Re-home any unconfirmed tentative slot that now collides with a fixed/confirmed lease.
        fixed = Usage(self.res)
        for gid, claims in claims_by.items():
            fixed.add([c for c in claims if not c.get("external") or c.get("confirmed")], gid)
        for gid, claims in claims_by.items():
            for c in claims:
                if c.get("external") and not c.get("confirmed"):
                    if fixed.fit([c]) is None:
                        for opt in c.get("options") or []:
                            alt = {**c, "key": opt}
                            if fixed.fit([alt]) is not None:
                                c["key"] = opt
                                dirty.add(gid)
                                break
                    fixed.add([c], gid)
        for gid in dirty:
            self.db.execute("update leases set granted_claims=? where id=?", (json.dumps(claims_by[gid]), gid))

    def schedule(self, force=False):
        """Plan every waiting lease in turn order and grant those whose planned start is now.

        Each one gets the earliest gap that leaves all running leases and all plans before it untouched, so a
        later lease can go ahead only where it delays nobody (conservative backfill). Plans are rebuilt from
        scratch each time, so work that ends early moves everybody up."""
        with self.lock:
            now = time.time()
            self._sync_placed()
            if not force and self.planned[1] == self.db.total_changes and 0 <= now - self.planned[0] < REPLAN:
                return
            self.expire(now)
            granted, queued = self._rows("state='granted'"), self._rows("state='queued'")
            tl = Timeline(self.res, now)
            for g in granted:
                tl.add(json.loads(g["granted_claims"]), now, self._assumed_end(g, now), g["id"])
            plan, hold = {}, self.maintenance()
            for q in self._turns(queued, granted, now):
                if hold and uses_llama_swap(json.loads(q["claims"])):
                    plan[q["id"]] = float("inf")
                    continue
                p = tl.place(choices(json.loads(q["claims"]), self.res), max(60.0, q["duration"]), self.rank)
                if p is None:            # e.g. every card it could use is paused now
                    plan[q["id"]] = float("inf")
                    continue
                start, finish_by, fit = p
                tl.add(fit, start, start + max(60.0, q["duration"]), q["id"])
                if start > now:
                    plan[q["id"]] = start
                    continue
                self.db.execute(
                    "update leases set state='granted', granted_at=?, est_end=?, granted_claims=?, last_hb=?, finish_by=? where id=?",
                    (now, now + q["duration"], json.dumps(fit), now, finish_by, q["id"]))
                self._event(q["id"], "granted", claims=[c["raw"] for c in fit], finish_by=finish_by)
            self.plan, self.planned = plan, (now, self.db.total_changes)
            self.changed.notify_all()

    @staticmethod
    def _assumed_end(g, now):
        """est_end, or for an overdue lease a guess: a quarter of its run so far, 5 to 60 minutes more."""
        if g["est_end"] > now:
            return g["est_end"]
        return now + min(3600.0, max(300.0, 0.25 * (now - g["granted_at"])))

    def _turns(self, queued, granted, now):
        """Project level first (high, medium, low). Within a level projects take turns per kind of resource, by
        machine time; a lease's own priority only orders the leases of its project. Turns: a lease's place
        is its arrival plus the time its project has used the whole pool since the oldest lease still waiting for
        that kind arrived (its earlier waiting leases count with their estimates). A light user therefore goes
        ahead of a heavy one, and nobody is passed over for ever."""
        if not queued:
            return []
        oldest, seen = {}, {}
        for q in queued:
            k = kind(json.loads(q["claims"]), self.res)
            oldest[k] = min(oldest.get(k, now), q["created"])
        used = {g["id"]: g for g in granted}
        first = min(oldest.values())
        used.update((r["id"], r) for r in self._rows("state not in ('queued','granted') and ended_at>? and granted_at is not null", (first,)))
        for g in used.values():
            claims = json.loads(g["granted_claims"])
            k = kind(claims, self.res)
            t = (g["ended_at"] or now) - max(g["granted_at"], oldest.get(k, now))
            if t > 0:
                who = group(json.loads(g["holder"]), self.res), k
                seen[who] = seen.get(who, 0) + t * share(claims, k, self.res)
        order, ahead = [], {}        # ahead: repo -> [(own priority, place)]
        for q in sorted(queued, key=lambda q: (-q["priority"], q["created"])):
            claims = json.loads(q["claims"])
            k = kind(claims, self.res)
            repo = group(json.loads(q["holder"]), self.res)
            before = seen.get((repo, k), 0)
            seen[repo, k] = before + q["duration"] * share(claims, k, self.res)
            own = ahead.setdefault(repo, [])          # never before a lease its own project prefers
            place = max([q["created"] + TURN_WEIGHT * before] + [p for pr, p in own if pr > q["priority"]])
            own.append((q["priority"], place))
            holder = json.loads(q["holder"])
            lv, h = level(repo, self.res, holder), self.res.priority.get("promote_after_h")
            if lv == LIVE and not self._live_allowed(repo, granted, now):
                lv = level(repo, self.res)     # over its limits: queues like any job of its repository
            if h and lv < LIVE:   # one level up for every h hours of waiting
                lv = min(2, lv + int((now - q["created"]) / 3600 / h))
            order.append((-lv, place, -q["priority"], q["created"], q))
        return [o[4] for o in sorted(order, key=lambda o: o[:4])]

    def _live_allowed(self, repo, granted, now):
        """A service keeps the live level only within its limits: GPU cards in use at once by its live leases,
        and card time in the last hour. Beyond them it waits like other work, so development keeps moving."""
        conf, cards, used = live_conf(self.res), 0, 0.0
        for g in [*granted, *self._rows("state not in ('queued','granted') and ended_at>? and granted_at is not null", (now - 3600,))]:
            h = json.loads(g["holder"])
            if not is_live(h, self.res) or group(h, self.res) != repo:
                continue
            claims = json.loads(g["granted_claims"])
            gpu = [(p, share(claims, p, self.res) * len(self.res.pools[p]["devices"]))
                   for p in self.res.pools if self.res.pools[p]["kind"] != "counted"]
            n = sum(x for _, x in gpu)
            if g["state"] == "granted":
                cards += n
            used += n * max(0.0, (g["ended_at"] or now) - max(g["granted_at"], now - 3600))
        return cards < conf["cards"] and used < conf["budget"]

    def _late(self, active, now):
        """{lease id: [projects]}: running leases past their estimate, or past the time they had to finish by,
        and the waiting leases that could start now if that one lease were gone."""
        out = {}
        granted = [l for l in active if l["state"] == "granted"]
        for g in granted:
            if g["est_end"] >= now and not (g["finish_by"] and g["est_end"] > g["finish_by"] + 60):
                continue
            u = Usage(self.res)
            for o in granted:
                if o["id"] != g["id"]:
                    u.add(json.loads(o["granted_claims"]), o["id"])
            mine = json.loads(g["granted_claims"])
            full = u.copy()
            full.add(mine, g["id"])
            out[g["id"]] = sorted({json.loads(q["holder"]).get("project") or "?" for q in active if q["state"] == "queued"
                                   for opts in [choices(json.loads(q["claims"]), self.res)]
                                   if any(u.fit(c) for c in opts) and not any(full.fit(c) for c in opts)})
        return out

    def late_view(self, lid):
        with self.lock:
            active = self._rows("state in ('granted','queued')")
            late = self._late(active, time.time())
            l = self.get(lid)
            return {**self.view(l), "late": lid in late, "blocking": late.get(lid, [])}

    @locked
    def estimate_record(self, holder: dict, claims: list[dict]):
        """How this project's latest finished leases of the same kind compared with their first estimates."""
        g, k, ratios = group(holder, self.res), kind(claims, self.res), []
        for r in self.db.execute("select l.*, (select json_extract(data,'$.duration') from events e where e.lease=l.id"
                                 " and e.kind='requested') first from leases l where state='released' and granted_at"
                                 " is not null order by ended_at desc limit 600"):
            if group(json.loads(r["holder"]), self.res) == g and kind(json.loads(r["claims"]), self.res) == k:
                ratios.append((r["ended_at"] - r["granted_at"]) / (r["first"] or r["duration"]))
                if len(ratios) == 30:
                    break
        if len(ratios) < 5:
            return None
        return {"kind": k, "n": len(ratios), "median": statistics.median(ratios), "over": sum(x > 1 for x in ratios)}

    # -- views
    def state(self):
        with self.lock:
            self.schedule()
            now = time.time()
            active = self._rows("state in ('granted','queued')")
            late, pos = self._late(active, now), {}
            for l in sorted((l for l in active if l["state"] == "queued"), key=lambda l: (self.plan.get(l["id"], float("inf")), l["created"])):
                pos[l["id"]] = len(pos) + 1
            out = []
            for l in active:
                v = self.view(l, now)
                v["level"] = LEVELS[level(group(v["holder"], self.res), self.res, v["holder"])]
                if l["state"] == "queued":
                    start = self.plan.get(l["id"], float("inf"))
                    v["predicted_start"] = None if start == float("inf") else start      # JSON has no infinity
                    v["queue_pos"] = pos[l["id"]]
                else:
                    v["late"], v["blocking"] = l["id"] in late, late.get(l["id"], [])
                out.append(v)
            return {"now": now, "maintenance": self.maintenance_view(), "leases": out, "resources": {"pools": self.res.pools, "services": self.res.services}}

    @staticmethod
    def view(l, now=None):
        now = now or time.time()
        v = dict(l)
        v.pop("pass_sha256", None)
        v.pop("pass", None)
        v["holder"] = json.loads(l["holder"])
        v["claims"] = [c["raw"] for c in json.loads(l["claims"])]
        v["granted_claims"] = json.loads(l["granted_claims"]) if l["granted_claims"] else None
        # what the lease really holds: card-specific id once chosen (or confirmed by llama-swap), else plain name
        v["resolved"] = [f"{c['name']}={c['model'] if c.get('external') and not c.get('confirmed') else c['key']}"
                         if "key" in c else c["raw"] for c in v["granted_claims"] or json.loads(l["claims"])]
        v["models"] = [c.get("model", c["key"]) for c in v["granted_claims"] or [] if c["t"] == "svc" and c["name"] == "llm"]
        v["level"] = None          # filled in by state()
        v["overdue"] = bool(l["state"] == "granted" and l["est_end"] and now > l["est_end"])
        return v

    @locked
    def history(self, limit=100):
        return [self.view(l) for l in (dict(r) for r in self.db.execute(
            "select * from leases where state not in ('queued','granted') order by ended_at desc limit ?", (limit,)))]

    @locked
    def events(self, since=0.0, limit=200):
        return [dict(r) for r in self.db.execute(
            "select * from events where ts>? order by ts desc limit ?", (since, limit))]

    def group_of(self, holder):
        return group(holder, self.res)

    def first_estimate(self, l):
        with self.lock:
            r = self.db.execute("select json_extract(data,'$.duration') from events where lease=? and kind='requested'", (l["id"],)).fetchone()
        return max(1.0, (r and r[0]) or l["duration"])

    @locked
    def hint(self, l):
        """For a waiting lease: what earlier runs of this job suggest, and when that could start."""
        claims, holder = json.loads(l["claims"]), json.loads(l["holder"])
        if not holder.get("job"):
            return None
        pools = [c["pool"] if "pool" in c else self.res.device_pool[c["dev"]] for c in claims if c["t"] in ("excl", "any", "vram", "anyvram")]
        a = advice.advice(self, group(holder, self.res), holder["job"], pools[0] if pools else None)
        if not a["claims"]:
            return None
        best = None
        cpu = [x for x in a["claims"] if x.startswith("cpu")]
        keep = [c["raw"] for c in claims if c["t"] not in ("excl", "any", "vram", "anyvram") and not (cpu and c["raw"].startswith("cpu"))]
        tl = Timeline(self.res, time.time())
        for g in self._rows("state='granted'"):
            tl.add(json.loads(g["granted_claims"]), tl.t[0], self._assumed_end(g, tl.t[0]), g["id"])
        for q in self._turns([q for q in self._rows("state='queued'") if q["id"] != l["id"]], self._rows("state='granted'"), time.time()):
            p = tl.place(choices(json.loads(q["claims"]), self.res), max(60.0, q["duration"]), self.rank)
            if p:
                tl.add(p[2], p[0], p[0] + max(60.0, q["duration"]), q["id"])
        gpu = [x for x in a["claims"] if not x.startswith("cpu")] or [c["raw"] for c in claims if c["t"] in ("excl", "any", "vram", "anyvram")][:1] or [None]
        for g in gpu:
            new = [x for x in (g, *cpu, *keep) if x]
            p = tl.place(choices([parse_claim(x, self.res) for x in new], self.res), max(60.0, a["est_s"] or l["duration"]), self.rank)
            if p and (best is None or p[0] < best[1]):
                best = (new, p[0])
        return best and {"claims": best[0], "start": best[1], "runs": a["runs"], "text": a["text"]}

    def active_holders(self):
        with self.lock:
            return [(l["id"], json.loads(l["holder"])) for l in self._rows("state in ('queued','granted')")]

    @locked
    def set_repo(self, lid, repo):
        self.db.execute("update leases set holder=json_set(holder,'$.repo',?) where id=?", (repo, lid))

    # -- maintenance: llama-swap jobs under way finish, new ones wait
    def maintenance(self):
        with self.lock:
            r = self.db.execute("select value from settings where key='maintenance'").fetchone()
        return json.loads(r[0]) if r else None

    @locked
    def set_maintenance(self, on, reason=""):
        if on:
            self.db.execute("insert or replace into settings values ('maintenance',?)", (json.dumps({"since": time.time(), "reason": reason}),))
        else:
            self.db.execute("delete from settings where key='maintenance'")
        self._event(None, "maintenance", on=bool(on), reason=reason)
        self.schedule(force=True)

    @locked
    def maintenance_view(self):
        m = self.maintenance()
        return m and {**m, "running": [l["id"] for l in self._rows("state='granted'") if uses_llama_swap(json.loads(l["granted_claims"]))],
                      "held": sum(uses_llama_swap(json.loads(l["claims"])) for l in self._rows("state='queued'"))}

    # -- for llama-swap
    @locked
    def bookings(self):
        """Granted bookings, cards held by direct GPU jobs, and what is expected next. version changes with the content."""
        self.schedule()

        def models(claims):
            return [c["key"] for c in claims if c["t"] == "svc" and c["name"] == "llm"]
        out, direct = [], []
        for l in sorted(self._rows("state='granted'"), key=lambda l: l["id"]):
            claims, got = json.loads(l["claims"]), json.loads(l["granted_claims"])
            repo = group(json.loads(l["holder"]), self.res)
            out.append({"id": l["id"], "project": repo, "level": LEVELS[level(repo, self.res, json.loads(l["holder"]))],
                        "models": models(claims), "services": [c["name"] for c in claims if c["t"] == "svc" and c["name"] != "llm"],
                        "pass_sha256": l["pass_sha256"], "granted_at": l["granted_at"], "est_end": l["est_end"]})
            direct += [{"gpu": c["dev"], "id": l["id"], "exclusive": c["t"] == "excl", **({"gb": c["gb"]} if c["t"] == "vram" else {})}
                       for c in got if c["t"] in ("excl", "vram")]
        waiting = [(self.plan.get(q["id"], float("inf")), q["created"], models(json.loads(q["claims"]))) for q in self._rows("state='queued'")]
        nxt = min((w for w in waiting if w[2] and w[0] < float("inf")), default=(0, 0, []))[2]
        body = {"bookings": out, "direct": direct, "next_models": nxt,
                "paused_gpus": sorted(int(d) for p in self.res.pools.values() for d in p.get("paused", {}))}
        if body != self._bookings:
            self._bookings, self._version = body, self._version + 1
        return {"version": self._version, "now": time.time(), **body}

    # -- model load times
    @locked
    def add_load(self, model, seconds):
        self.db.execute("insert into model_loads values (?,?,?)", (time.time(), model, seconds))

    @locked
    def load_times(self):
        """{model: {typical_s, slowest_s, last_s, last_at, n, source}} from the latest 10 loads of each model."""
        cfg, seen, out = self.res.load_times, {}, {}
        for r in self.db.execute("select * from model_loads order by ts desc"):
            v = seen.setdefault(r["model"], [])
            if len(v) < 10:
                v.append((r["seconds"], r["ts"]))
        for m, v in seen.items():
            s = [x[0] for x in v]
            out[m] = {"typical_s": statistics.median(s), "slowest_s": max(s), "last_s": s[0], "last_at": v[0][1],
                      "n": len(s), "source": "measured"}
        for kind in ("seed", "override"):      # a seed only fills a gap; an override always wins
            for m, s in cfg.get(kind, {}).items():
                if kind == "override" or m not in out:
                    out[m] = {"typical_s": s, "slowest_s": None, "last_s": None, "last_at": None, "n": 0, "source": "manual"}
        return out

    # -- cloud usage
    @locked
    def cloud_add(self, d: dict):
        for k in ("project", "provider"):
            if not d.get(k):
                raise ClaimError(f"{k} is required")
        self.db.execute("insert into cloud_usage values (?,?,?,?,?,?,?,?,?)", (
            d.get("ts") or time.time(), d["project"], d["provider"], d.get("sku"), d.get("units"),
            d.get("unit"), d.get("cost"), d.get("currency") or "USD", d.get("note")))

    @locked
    def cloud_summary(self, since=0.0):
        rows = self.db.execute(
            "select project, provider, currency, sum(cost) cost, sum(units) units, count(*) n from cloud_usage"
            " where ts>=? group by project, provider, currency order by cost desc", (since,))
        return [dict(r) for r in rows]
