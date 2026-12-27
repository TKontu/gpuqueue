"""HTTP API for the lease broker (stdlib only).

    python3 -m gpuqueue.server [--port 8800] [--db var/gq.db] [--resources resources.toml]
    gq-server --demo                 simulated GPUs and jobs on http://127.0.0.1:8765/, no NVIDIA needed

In a checkout, files live next to the code (resources.toml, .env, var/). Installed as a package, they live in
$GQ_HOME or the current folder.
"""
from __future__ import annotations

import argparse
import functools
import importlib.machinery
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import advice
from .core import ClaimError, Resources, Store
from .llamaswap import Watcher, claim_model, read_env
from .usage import UsageLog, to_csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))


def home():
    """Where resources.toml, .env and var/ are: GQ_HOME, else the checkout, else the current folder."""
    if os.environ.get("GQ_HOME"):
        return os.environ["GQ_HOME"]
    return ROOT if os.path.exists(os.path.join(ROOT, "resources.toml")) else os.getcwd()


def asset(*path):
    """A file shipped with gpuqueue: from the checkout, else from the installed package."""
    p = os.path.join(ROOT, *path)
    return p if os.path.exists(p) else os.path.join(HERE, "_assets", path[-1])
STORE: Store
SWAP: Watcher
USAGE: UsageLog
_gpu_cache = {"t": 0.0, "data": []}


GPU_FIELDS = ("index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit,"
              "fan.speed,temperature.memory,clocks_event_reasons.hw_thermal_slowdown,"
              "clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.sw_power_cap")


def _num(v):
    try:
        return float(v)
    except ValueError:
        return None   # "N/A", "[N/A]"


def gpu_stats():
    """Live nvidia-smi snapshot, cached 3 s."""
    if time.time() - _gpu_cache["t"] < 3:
        return _gpu_cache["data"]
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        data = []
        for line in out.strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            data.append({"index": int(f[0]), "name": f[1], "mem_used": int(f[2]), "mem_total": int(f[3]),
                         "util": int(f[4]), "temp": _num(f[5]), "power": _num(f[6]), "power_limit": _num(f[7]),
                         "fan": _num(f[8]), "mem_temp": _num(f[9]),
                         "thermal_throttle": "Active" in (f[10], f[11]), "power_cap": f[12] == "Active"})
    except Exception as e:  # noqa: BLE001
        data = [{"error": str(e)}]
    _gpu_cache.update(t=time.time(), data=data)
    return data


@functools.lru_cache(maxsize=1)
def _uuids():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=5, check=True).stdout
    return {int(i): u.strip() for i, u in (line.split(",") for line in out.strip().splitlines())}


def gpu_uuids():
    try:
        return _uuids()
    except Exception:  # noqa: BLE001  (not cached, so it is tried again)
        return {}


_temps = {"t": 0.0, "by_index": {}}     # pushed by host/gputemps-push.py (hotspot and VRAM)


def put_temps(body):
    def ok(x):
        return x if isinstance(x, (int, float)) and 0 < x < 150 else None
    _temps.update(t=time.time(), by_index={
        int(g["index"]): {"junction_temp": ok(g.get("junction")), "mem_temp": ok(g.get("vram"))}
        for g in body["gpus"][:16]})


def gpus_with_temps():
    fresh = time.time() - _temps["t"] < 30      # never show old temperatures as current
    return [{**g, **(_temps["by_index"].get(g.get("index"), {}) if fresh else {})} for g in gpu_stats()]


def host_stats():
    m = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            m[k] = int(v.split()[0])
    with open("/proc/loadavg") as f:
        load = [float(x) for x in f.read().split()[:3]]
    return {"ram_total_gb": m["MemTotal"] / 2**20, "ram_avail_gb": m["MemAvailable"] / 2**20,
            "swap_used_gb": (m.get("SwapTotal", 0) - m.get("SwapFree", 0)) / 2**20,
            "load": load, "threads": os.cpu_count()}


def parse_duration(v) -> float:
    """'90', '90s', '40m', '2h', '1h30m' -> seconds."""
    if isinstance(v, (int, float)):
        return float(v)
    s, total, num = str(v).strip().lower(), 0.0, ""
    for ch in s:
        if ch.isdigit() or ch == ".":
            num += ch
        elif ch in "smhd" and num:
            total += float(num) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[ch]
            num = ""
        else:
            raise ClaimError(f"bad duration {v!r}")
    if num:
        total += float(num) * 60   # bare number = minutes
    return total


class H(BaseHTTPRequestHandler):
    server_version = "gpuqueue/0.1"

    def log_message(self, fmt, *a):
        pass

    def _send(self, code, obj=None, ctype="application/json", body=None):
        body = body if body is not None else json.dumps(obj, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def _route(self, method):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        parts = [p for p in u.path.split("/") if p]
        try:
            return self._dispatch(method, parts, q)
        except ClaimError as e:
            self._send(400, {"error": str(e)})
        except (ValueError, KeyError, TypeError, AttributeError, json.JSONDecodeError) as e:
            self._send(400, {"error": f"bad request: {e}"})
        except (BrokenPipeError, ConnectionResetError):
            pass   # client went away

    def _dispatch(self, method, parts, q):
        S = STORE
        if method == "GET" and parts in ([], ["dashboard"]):
            with open(asset("web", "index.html"), "rb") as f:
                return self._send(200, ctype="text/html; charset=utf-8", body=f.read())
        if method == "GET" and parts == ["healthz"]:
            return self._send(200, {"ok": True})
        if method == "GET" and parts == ["state"]:
            st = S.state()
            st["gpus"] = gpus_with_temps()
            st["host"] = host_stats()
            st["llamaswap"] = SWAP.view(st["leases"], model_devices)
            st["load_times"] = S.load_times()
            return self._send(200, st)
        if method == "GET" and parts == ["advice"]:
            return self._send(200, advice.overview(S, advice_repo(q.get("repo")), float(q.get("days", 14))))
        if method == "POST" and parts == ["maintenance"]:
            b = self._body()
            S.set_maintenance(bool(b["on"]), str(b.get("reason") or ""))
            return self._send(200, {"maintenance": S.maintenance_view()})
        if method == "GET" and parts == ["bookings"]:
            deadline = time.time() + min(float(q.get("timeout", 30)), 60)
            with S.changed:
                b = S.bookings()
                while q.get("after") == str(b["version"]) and time.time() < deadline:
                    S.changed.wait(min(2, max(0.05, deadline - time.time())))
                    b = S.bookings()
            uuids = gpu_uuids()
            return self._send(200, {**b, "direct": [{**d, "uuid": uuids.get(d["gpu"])} for d in b["direct"]]})
        if method == "GET" and parts == ["history"]:
            return self._send(200, S.history(int(q.get("limit", 100))))
        if method == "GET" and parts == ["events"]:
            return self._send(200, S.events(float(q.get("since", 0))))
        if parts[:1] == ["leases"]:
            if method == "POST" and len(parts) == 1:
                b = self._body()
                holder = b.get("holder") or {}
                if not isinstance(holder, dict):
                    raise ClaimError("holder must be an object")
                if "max_wait" in b:
                    holder = {**holder, "max_wait": b["max_wait"]}
                claims, est, notes = b.get("claims") or [], parse_duration(b.get("est", 0)), []
                if b.get("tighten") and est > 0:
                    claims, est, notes = advice.tighten(S, holder, claims, est, big_busy)
                l = S.create(holder, claims, est, b.get("priority", 0), b.get("heartbeat", False))
                return self._send(201, {**self._lease_view(l["id"]), "pass": l["pass"], "tightened": notes,
                                        "estimate_record": S.estimate_record(b.get("holder") or {}, json.loads(l["claims"])),
                                        "hint": S.hint(S.get(l["id"])) if S.get(l["id"])["state"] == "queued" else None})
            lid = parts[1] if len(parts) > 1 else None
            if not lid or not S.get(lid):
                return self._send(404, {"error": "no such lease"})
            if method == "GET" and len(parts) == 2:
                return self._send(200, self._lease_view(lid))
            if method == "GET" and parts[2:] == ["wait"]:
                timeout = min(float(q.get("timeout", 30)), 120)
                deadline = time.time() + timeout
                with S.changed:
                    S.heartbeat(lid)
                    while S.get(lid)["state"] == "queued" and time.time() < deadline:
                        S.changed.wait(min(5, max(0.1, deadline - time.time())))
                        S.schedule()
                return self._send(200, self._lease_view(lid))
            if method == "POST" and parts[2:] == ["heartbeat"]:
                return self._send(200, (S.heartbeat(lid), S.late_view(lid))[1])
            if method == "POST" and parts[2:] == ["usage"]:
                l = S.get(lid)
                if l["state"] != "granted":
                    raise ClaimError("lease is not active")
                devs = [c["dev"] for c in json.loads(l["granted_claims"]) if c["t"] in ("excl", "vram")]
                load = [USAGE.average(f"gpu{d}", l["granted_at"], time.time()) for d in devs]
                load = [x for x in load if x is not None]
                row = advice.record(S, l, self._body(), sum(load) / len(load) if load else None)
                return self._send(200, {"report": advice.report(S, row)})
            if method == "PATCH" and len(parts) == 2:
                b = self._body()
                l = S.get(lid)
                if "claims" in b:
                    if not isinstance(b["claims"], list) or not all(isinstance(x, str) for x in b["claims"]):
                        raise ClaimError("claims must be a list of claim strings")
                    S.reclaim(lid, b["claims"])
                    if not ({"est_end", "est_remaining", "extend"} & set(b)):
                        return self._send(200, S.late_view(lid))
                if "est_end" in b:
                    est_end = float(b["est_end"])
                elif "est_remaining" in b:
                    est_end = time.time() + parse_duration(b["est_remaining"])
                elif "extend" in b:
                    base = l["est_end"] or (time.time() + l["duration"])
                    est_end = base + parse_duration(b["extend"])
                else:
                    raise ClaimError("give est_end (epoch), est_remaining or extend")
                return self._send(200, (S.revise(lid, est_end), S.late_view(lid))[1])
            if method == "DELETE" and len(parts) == 2:
                return self._send(200, S.view(S.end(lid, "released", q.get("reason", ""))))
        if method == "POST" and parts == ["gputemps"]:
            put_temps(self._body())
            return self._send(200, {"ok": True})
        if method == "GET" and parts in (["usage"], ["usage", "summary"]):
            until = float(q.get("until") or time.time())
            since = float(q["since"]) if "since" in q else until - parse_duration(q.get("last", "24h"))
            if parts[1:]:
                return self._send(200, USAGE.summary(since, until))
            rows = USAGE.series(since, until, parse_duration(q.get("step", "1m")), q.get("resource"))
            if q.get("format") == "csv":
                return self._send(200, ctype="text/csv; charset=utf-8", body=to_csv(rows))
            return self._send(200, rows)
        if parts == ["usage", "cloud"]:
            if method == "POST":
                S.cloud_add(self._body())
                return self._send(201, {"ok": True})
            if method == "GET":
                return self._send(200, S.cloud_summary(float(q.get("since", 0))))
        return self._send(404, {"error": "not found"})

    def _lease_view(self, lid):
        for v in STORE.state()["leases"]:
            if v["id"] == lid:
                return {**v, "model_loads": model_loads(v["resolved"])}
        return STORE.view(STORE.get(lid))

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def do_PATCH(self):
        self._route("PATCH")

    def do_DELETE(self):
        self._route("DELETE")


def model_loads(claims):
    """For each llama-swap model the claims will use: is it loaded, and how long does loading take."""
    times = STORE.load_times()
    out = []
    for m in filter(None, map(claim_model, claims)):
        opts = STORE.res.key_options("llm", m) if "llm" in STORE.res.services else []
        loaded = SWAP.is_ready(m) or any(SWAP.is_ready(o) for o in opts)
        t = times.get(m) or next((times[o] for o in opts if o in times), {})
        out.append({"model": m, "loaded": loaded, **t})
    return out


def card_rank(model, device):
    """Which card to prefer for a plain model name: 0 already loaded there, 1 empty, 2 idle unleased model,
    3 in use by something without a lease."""
    on, busy = SWAP.card_use(device, model_devices)
    if model in on:
        return 0
    if busy:
        return 3
    if on:
        return 2
    used = next((g["mem_used"] for g in _gpu_cache["data"] if g.get("index") == device), 0)   # MiB, at most ~10 s old
    return 3 if used > 2048 else 1


def model_devices(model):
    svc = STORE.res.services.get("llm", {})
    for prefix, devs in svc.get("monitor_devices", {}).items():
        if model.startswith(prefix):
            return devs
    return STORE.res.svc_devices({"name": "llm", "key": model}) if svc else []


def big_busy():
    """True if llama-swap has a model loaded on a 3090."""
    return any(SWAP.card_use(d, model_devices)[0] for d in STORE.res.pools.get("gpu.3090", {}).get("devices", []))


def advice_repo(name):
    return STORE.group_of({"repo": name}) if name else None


def backfill_repos():
    """Leases booked by a gq that did not send its repository yet: find it from their folder and process."""
    loader = importlib.machinery.SourceFileLoader("gq_client", asset("bin", "gq"))
    gq = importlib.util.module_from_spec(importlib.util.spec_from_loader("gq_client", loader))
    sys.dont_write_bytecode = True
    loader.exec_module(gq)
    for l in STORE.active_holders():
        h = l[1]
        if "repo" not in h:          # newer clients always send it, so this costs nothing from now on
            repo = gq.repo_name(h.get("cwd") or "/", h.get("pid") or 1)
            if repo and repo != h.get("repo"):
                STORE.set_repo(l[0], repo)


def ticker():
    while True:
        time.sleep(15)
        try:
            STORE.schedule()
        except Exception as e:  # noqa: BLE001
            print("schedule error:", e, flush=True)


def main():
    global STORE, SWAP, USAGE
    ap = argparse.ArgumentParser(description="gpuqueue broker")
    ap.add_argument("--host", default=None, help="default 0.0.0.0; with --demo 127.0.0.1")
    ap.add_argument("--port", type=int, default=None, help="default GQ_PORT or 8800; with --demo 8765")
    ap.add_argument("--db", default=None, help="default <home>/var/gq.db")
    ap.add_argument("--resources", default=None, help="default <home>/resources.toml")
    ap.add_argument("--demo", action="store_true", help="simulated GPUs, jobs and history; nothing real is touched")
    a = ap.parse_args()
    if a.demo:
        from .demo import serve
        return serve(a.host or "127.0.0.1", a.port or 8765)
    base = home()
    a.host = a.host or "0.0.0.0"
    a.port = a.port or int(os.environ.get("GQ_PORT", 8800))
    a.db = a.db or os.path.join(base, "var", "gq.db")
    a.resources = a.resources or os.path.join(base, "resources.toml")
    if not os.path.exists(a.resources):
        sys.exit(f"gq-server: no {a.resources}. Copy resources.example.toml there and edit it"
                 f" (or try: gq-server --demo).")
    os.makedirs(os.path.dirname(os.path.abspath(a.db)), exist_ok=True)
    STORE = Store(a.db, Resources.load(a.resources))
    try:
        backfill_repos()
    except Exception as e:  # noqa: BLE001
        print("repository lookup failed:", e, flush=True)
    env = read_env(os.path.join(base, ".env"))
    SWAP = Watcher(env.get("LLAMASWAP_URL"), env.get("LLAMASWAP_API_KEY"), on_load=STORE.add_load)
    STORE.res.live_ids = SWAP.model_ids
    STORE.rank = card_rank
    STORE.placed = SWAP.placed_id
    SWAP.start()
    USAGE = UsageLog(os.path.join(os.path.dirname(a.db), "usage.db"), gpus_with_temps, host_stats)
    USAGE.start()
    threading.Thread(target=ticker, daemon=True).start()
    srv = ThreadingHTTPServer((a.host, a.port), H)
    srv.daemon_threads = True
    print(f"gpuqueue listening on {a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
