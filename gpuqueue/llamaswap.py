"""Read-only view of llama-swap: loaded models (/running) and live requests (/api/events).

Never loads or unloads anything. Address and key come from .env (LLAMASWAP_URL, LLAMASWAP_API_KEY);
the key and the model launch commands never leave this module.
"""
import json
import threading
import time
import urllib.request

POLL = 10             # s between /running polls
IDLE_LEASE = 1200     # s without requests before an llm lease is flagged idle
LOAD_GRACE = 300      # s after grant before "model not loaded" is flagged
RECENT = 60           # s: a request this recent counts as current use

PLACEHOLDER = "not-loaded"   # llama-swap dummy that answers plain names loaded nowhere; uses no GPU


def read_env(path):
    try:
        with open(path) as f:
            return {k.strip(): v.strip().strip("\"'") for k, v in
                    (l.split("=", 1) for l in f if "=" in l and not l.lstrip().startswith("#"))}
    except OSError:
        return {}


class Watcher:
    def __init__(self, url, key, now=time.time, on_load=None):
        self.on_load = on_load or (lambda model, seconds: None)
        self.states = {}             # model -> state, every configured model (event stream)
        self.starting = {}           # model -> when it was seen to leave another state for 'starting'
        self.url, self.key, self.now = (url or "").rstrip("/"), key, now
        self.lock = threading.Lock()
        self.running = {}            # model -> state
        self.inflight = {}           # request id -> {model, path, since}
        self.last_req = {}           # model -> last time a request was in flight
        self.polled = 0.0            # last successful /running
        self.events_since = None     # start of the current unbroken event stream

    def start(self):
        if self.url:
            for f in (self._poll_loop, self._event_loop):
                threading.Thread(target=f, daemon=True).start()

    def _open(self, path, timeout):
        return urllib.request.urlopen(urllib.request.Request(
            self.url + path, headers={"Authorization": f"Bearer {self.key}"}), timeout=timeout)

    def _poll_loop(self):
        while True:
            try:
                with self._open("/running", 10) as r:
                    self.on_running(json.load(r)["running"])
            except Exception:  # noqa: BLE001  shown as unreachable once polled is stale
                pass
            time.sleep(POLL)

    def _event_loop(self):
        while True:
            try:
                # The timeout turns a silently dead connection into a reconnect.
                with self._open("/api/events", 300) as r:
                    for raw in r:
                        if raw.startswith(b"data:"):
                            e = json.loads(raw[5:])
                            if e.get("type") == "inflight":
                                self.on_inflight(json.loads(e["data"]))
                            elif e.get("type") == "modelStatus":
                                self.on_status(json.loads(e["data"]))
            except Exception:  # noqa: BLE001
                pass
            with self.lock:
                self.inflight, self.events_since = {}, None
                self.states, self.starting = {}, {}      # a load that spans the gap can't be timed
            time.sleep(3)

    # -- state updates
    def on_running(self, models):
        with self.lock:
            self.running = {m["model"]: m.get("state", "?") for m in models if m["model"] != PLACEHOLDER}
            self.polled = self.now()

    def on_inflight(self, u):
        now, op = self.now(), u.get("operation")
        if (u.get("request") or {}).get("model") == PLACEHOLDER:
            return
        if op == "snapshot":
            u = {**u, "requests": [r for r in u.get("requests") or [] if r.get("model") != PLACEHOLDER]}

        def rec(r):
            return {"model": r.get("model") or "?", "path": r.get("req_path"),
                    "since": now - (r.get("elapsed_ms") or 0) / 1000}
        with self.lock:
            if op == "snapshot":
                self.inflight = {r["id"]: rec(r) for r in u.get("requests") or []}
                self.events_since = self.events_since or now
            elif op == "upsert" and u.get("request"):
                r = u["request"]
                self.inflight.setdefault(r["id"], rec(r))
            elif op == "remove":
                gone = self.inflight.pop(u.get("id"), None)
                if gone:
                    self.last_req[gone["model"]] = now
            for r in self.inflight.values():
                self.last_req[r["model"]] = now

    def on_status(self, models):
        """Times starting -> ready. Failed starts, and starts already under way when first seen, don't count."""
        now, done = self.now(), []
        with self.lock:
            for m in models:
                if m["id"] == PLACEHOLDER:
                    continue
                mid, new, old = m["id"], m.get("state"), self.states.get(m["id"])
                self.states[mid] = new
                if new == old:
                    continue
                if new == "starting" and old is not None:
                    self.starting[mid] = now
                else:
                    t0 = self.starting.pop(mid, None)
                    if new == "ready" and t0 is not None:
                        done.append((mid, now - t0))
        for mid, s in done:
            self.on_load(mid, s)

    def model_ids(self):
        with self.lock:
            return set(self.states)

    def is_ready(self, model):
        with self.lock:
            return self.running.get(model) == "ready" or self.states.get(model) == "ready"

    def placed_id(self, model, options):
        """Which card-specific id from options llama-swap currently has loaded or starting, or None."""
        with self.lock:
            hits = [o for o in options if self.running.get(o) in ("ready", "starting") or self.states.get(o) in ("ready", "starting")]
            if not hits:
                return None
            # Prefer a card actively serving requests if more than one is loaded.
            busy = {r["model"] for r in self.inflight.values()}
            return next((o for o in hits if o in busy), hits[0])

    def card_use(self, device, devices_of):
        """(models on this card, True if any of them is serving requests)."""
        with self.lock:
            on = [m for m in self.running if device in devices_of(m)]
            return on, any(r["model"] in on for r in self.inflight.values())

    # -- view
    def view(self, leases, devices_of):
        """leases: Store views. devices_of(model) -> GPU indices."""
        if not self.url:
            return {"ok": False, "error": "not configured (.env)", "models": [], "warnings": []}
        now = self.now()
        with self.lock:
            if now - self.polled > 4 * POLL:
                return {"ok": False, "error": "llama-swap unreachable", "models": [], "warnings": []}
            live = self.events_since is not None
            models = []
            for m in sorted({*self.running, *(r["model"] for r in self.inflight.values())}):
                reqs = [r for r in self.inflight.values() if r["model"] == m]
                last = now if reqs else self.last_req.get(m)
                models.append({"model": m, "state": self.running.get(m, "starting"), "devices": devices_of(m),
                               "requests": len(reqs) if live else None,
                               "oldest_s": round(now - min(r["since"] for r in reqs)) if reqs else None,
                               "idle_s": round(now - last) if last else None})
            watched = now - self.events_since if live else 0
        granted = [l for l in leases if l["state"] == "granted"]
        warnings = []
        for m in models:
            if m["idle_s"] is not None and m["idle_s"] < RECENT and not any(
                    covers(c, m["model"]) for l in granted for c in l.get("resolved", l["claims"])):
                warnings.append(f"{m['model']} is serving requests without a lease")
        for l in granted:
            held = now - (l["granted_at"] or now)
            for c in l.get("resolved", l["claims"]):
                if not c.startswith("llm="):
                    continue
                ms = [m for m in models if covers(c, m["model"])]
                who = f"{l['holder'].get('project')} ({l['id']})"
                if not ms:
                    if held > LOAD_GRACE:
                        warnings.append(f"{who} holds {c}, but that model is not loaded")
                elif min(held, watched) > IDLE_LEASE and all(
                        m["idle_s"] is None or m["idle_s"] > IDLE_LEASE for m in ms):
                    warnings.append(f"{who} holds {c}, but it has had no requests for over {IDLE_LEASE // 60} min")
        return {"ok": True, "live": live, "models": models, "warnings": warnings}


SERVICE_MODELS = {"c2.comfyui": "comfyui", "a4.comfyui": "comfyui.a2000", "a2.mineru": "mineru"}


def claim_model(claim):
    """The llama-swap model a lease claim will load, or None."""
    if claim.startswith("llm="):
        return claim[4:]
    return {v: k for k, v in SERVICE_MODELS.items()}.get(claim.split(":")[0])


def covers(claim, model, prefixes=("c0.", "c2.")):
    """Does this lease claim cover use of this llama-swap model?"""
    if claim.startswith("llm="):
        want = claim[4:]
        return model == want or (not want.startswith(prefixes) and any(model == p + want for p in prefixes))
    return SERVICE_MODELS.get(model) == claim.split(":")[0]
