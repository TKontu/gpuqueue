"""A self-contained demo: the real broker and scheduler on simulated hardware.

    gq-server --demo [--port 8765]

Nothing real is touched: no nvidia-smi, no llama-swap, no files outside a temporary folder. Three simulated
GPUs, invented projects, a week of usage history, and a background loop that keeps jobs arriving and ending,
so the dashboard, the queue and `gq` itself (GQ_URL=http://127.0.0.1:8765) can be tried without a GPU.
"""
from __future__ import annotations

import json
import math
import os
import random
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer

from . import server
from .core import ClaimError, Resources, Store, parse_claim
from .usage import UsageLog

GPUS = [(0, "RTX 4090 (simulated)", 24564, 450), (1, "RTX 4090 (simulated)", 24564, 450), (2, "RTX A4000 (simulated)", 16376, 140)]


def resources_for(gpus):
    """A resources.toml for these cards: the largest ones form gpu.big (and run the LLMs), the rest gpu.small."""
    top = max(g[2] for g in gpus)
    big = [g[0] for g in gpus if g[2] == top]
    small = [g for g in gpus if g[2] != top]
    out = [f'[pools."gpu.big"]\nkind = "device"\ndevices = {big}\nvram_gb = {round(top / 1024)}\n']
    if small:
        out.append(f'[pools."gpu.small"]\nkind = "device"\ndevices = {[g[0] for g in small]}\nvram_gb = {round(min(g[2] for g in small) / 1024)}\n')
    out.append(f"""[pools.cpu]
kind = "counted"
capacity = 32

[pools.ram]
kind = "counted"
capacity = 128

[services.llm]
devices = {big}
keyed = true
""")
    out.append(f"""[services.embeddings]
devices = [{(small or [gpus[-1]])[0][0]}]
capacity = 4
shares_vram = true
""")
    out.append("""[priority]
high = ["thesis-experiments"]
medium = ["web-crawler"]
aliases = {}
promote_after_h = 4

[live]
services = ["pantry-app"]
max_est_min = 15
cards = 1
card_min_per_hour = 30

[load_times]
seed = {"qwen-32b" = 95, "llama-70b-q4" = 240, "gemma-12b" = 40}
override = {}
""")
    return "\n".join(out)

# (repo, agent note, claims, minutes, gpu memory GB used, cpu threads used)
JOBS = [
    ("thesis-experiments", "fine-tune run, seed {n}", ["gpu.big:1", "cpu:4"], 50, 9.5, 1.2),
    ("thesis-experiments", "eval sweep {n}/12", ["llm=qwen-32b", "cpu:2"], 25, None, 0.6),
    ("thesis-experiments", "ablation {n}", ["gpu.big:1", "cpu:4"], 35, 8.8, 1.1),
    ("web-crawler", "nightly summarise batch {n}", ["llm=gemma-12b"], 20, None, 0.4),
    ("web-crawler", "embed new pages {n}", ["embeddings", "cpu:4"], 10, None, 3.1),
    ("chatbot-dev", "integration tests", ["cpu:8"], 6, None, 5.5),
    ("chatbot-dev", "long-context eval {n}", ["llm=llama-70b-q4"], 40, None, 0.5),
    ("image-tools", "upscale batch {n}", ["gpu.small:6GB", "cpu:2"], 15, 3.9, 1.0),
    ("docs-site", "build and link check", ["cpu:4", "ram:8"], 4, None, 2.2),
    ("pantry-app", "receipt {n}", ["llm=gemma-12b"], 3, None, 0.2),
]


class DemoSwap:
    """Stands in for llama-swap: the models of granted leases count as loaded, with a few requests each."""

    def __init__(self):
        self.store = None

    def _models(self):
        out = {}
        for l in self.store.state()["leases"]:
            if l["state"] == "granted":
                for c in l.get("granted_claims") or []:
                    if c.get("name") == "llm":
                        out.setdefault(c["key"], []).append(c)
        return out

    def view(self, leases, devices_of):
        models = []
        for m, cs in sorted(self._models().items()):
            devs = sorted({d for c in cs for d in self.store.res.svc_devices(c)}) or [0]
            seed = sum(map(ord, m)) + int(time.time() // 20)
            models.append({"model": m, "state": "ready", "devices": devs[:1], "requests": seed % 4,
                           "oldest_s": 3 if seed % 4 else None, "idle_s": None if seed % 4 else 12})
        return {"ok": True, "live": True, "models": models, "warnings": []}

    def is_ready(self, model):
        return model in self._models()

    def card_use(self, device, devices_of):
        return [], False

    def placed_id(self, model, options):
        return None

    def model_ids(self):
        return set()


def gpu_stats(store):
    held = {}
    for l in store.state()["leases"]:
        if l["state"] != "granted":
            continue
        for c in l.get("granted_claims") or []:
            devs = [c["dev"]] if "dev" in c else store.res.svc_devices(c) if c.get("t") == "svc" else []
            for d in devs[:1]:
                held[d] = held.get(d, 0) + (c.get("gb") or (20 if c.get("name") == "llm" else 10))
    out, t = [], time.time()
    for i, name, total, plimit in GPUS:
        busy = i in held
        util = int(55 + 40 * abs(math.sin(t / 37 + i))) if busy else int(3 * abs(math.sin(t / 50 + i)))
        mem = min(total - 500, int(held.get(i, 0) * 1024 * 0.85) + 300)
        out.append({"index": i, "name": name, "mem_used": mem, "mem_total": total, "util": util,
                    "temp": round(38 + util * 0.35), "power": round(plimit * (0.12 + 0.8 * util / 100)), "power_limit": plimit,
                    "fan": 30 + util // 2, "mem_temp": None, "thermal_throttle": False, "power_cap": False})
    return out


def host_stats():
    t = time.time()
    return {"ram_total_gb": 128.0, "ram_avail_gb": 70 + 20 * math.sin(t / 300), "swap_used_gb": 0.0,
            "load": [round(9 + 5 * math.sin(t / 90 + k), 1) for k in range(3)], "threads": 32}


def fill_usage(usage, start, end, rng):
    """One row per minute and resource, with a daily rhythm: busy days, quieter nights and weekends."""
    rows = []
    for ts in range(int(start) // 60 * 60, int(end), 60):
        hour = time.gmtime(ts).tm_hour + time.gmtime(ts).tm_min / 60
        day = 0.55 + 0.45 * math.sin((hour - 9) / 24 * 2 * math.pi)
        weekend = 0.6 if time.gmtime(ts).tm_wday >= 5 else 1.0
        for i, name, total, plimit in GPUS:
            phase = math.sin(ts / (3600 * (2.3 + i)) + i)
            u = max(0.0, min(100.0, 100 * day * weekend * (0.55 + 0.45 * phase) + rng.uniform(-8, 8)))
            mem = total / 1024 * (0.2 + 0.7 * u / 100)
            rows.append((ts, f"gpu{i}", 6, u, min(100, u + rng.uniform(0, 12)), 100.0 if u > 95 else max(0.0, (u - 70) * 2),
                         mem, mem * 1.05, total / 1024, 38 + u * 0.4, 45 + u * 0.45, 50 + u * 0.4, plimit * (0.12 + 0.8 * u / 100)))
        cpu = max(2.0, min(100.0, 45 * day * weekend + rng.uniform(-6, 6)))
        rows.append((ts, "cpu", 6, cpu, min(100, cpu + 15), 0.0, None, None, None, None, None, None, None))
        ram = 35 + 25 * day + rng.uniform(-2, 2)
        rows.append((ts, "ram", 6, ram, ram + 1, 0.0, 128 * ram / 100, 128 * (ram + 1) / 100, 128.0, None, None, None, None))
    with usage.lock:                     # one transaction: row by row takes a minute on slow disks
        usage.db.execute("begin")
        usage.db.executemany("insert or replace into usage values (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        usage.db.execute("commit")


class Sim:
    def __init__(self, store, rng):
        self.store, self.rng, self.n = store, rng, 0

    def holder(self, repo, note):
        self.n += 1
        h = {"repo": repo, "project": repo if self.rng.random() < 0.6 else f"{repo}-wt{self.rng.randint(2, 9)}",
             "agent": self.rng.choice(["claude", "codex", "dev"]), "host": "demo", "note": note.format(n=self.n)}
        if repo == "pantry-app":
            h["service"] = "receipt-worker"
        return h

    def book(self, job, age=0.0, ran=None):
        repo, note, claims, minutes, gb, cpu = job
        est = minutes * 60 * self.rng.uniform(0.8, 1.3)
        try:
            l = self.store.create(self.holder(repo, note), claims, est, heartbeat=False)
        except ClaimError:            # e.g. no small cards in this layout
            return None
        if age or ran is not None:
            with self.store.lock:
                self.store.db.execute("update leases set created=created-? where id=?", (age, l["id"]))
                if l["state"] == "granted" and ran is not None:
                    self.store.db.execute("update leases set granted_at=granted_at-?, est_end=est_end-?, last_hb=last_hb-? where id=?",
                                          (ran, ran, ran, l["id"]))
        return l

    def past(self, hours):
        """Finished jobs over the last hours, with measured usage so `gq advice` has something to say."""
        now = time.time()
        for k in range(int(hours * 3)):
            job = self.rng.choice(JOBS)
            repo, note, claims, minutes, gb, cpu = job
            start = now - hours * 3600 + k * 1200 + self.rng.uniform(0, 600)
            ran = minutes * 60 * self.rng.uniform(0.4, 1.0)
            est = minutes * 60 * self.rng.uniform(1.2, 2.5)
            lid = f"p{k:04d}{self.rng.randint(100, 999)}"
            try:
                parsed = [parse_claim(c, self.store.res) for c in claims]
            except ClaimError:
                continue
            granted = []
            for c in parsed:              # what a grant would have resolved: a card for "any", the first fitting one
                if c["t"] == "any":
                    granted.append({"t": "excl", "dev": self.store.res.pools[c["pool"]]["devices"][0], "raw": c["raw"]})
                elif c["t"] == "anyvram":
                    granted.append({"t": "vram", "dev": self.store.res.pools[c["pool"]]["devices"][0], "gb": c["gb"], "raw": c["raw"]})
                else:
                    granted.append(c)
            ok = self.rng.random() > 0.08
            with self.store.lock:
                self.store.db.execute(
                    "insert into leases (id,state,holder,claims,granted_claims,priority,heartbeat,duration,created,granted_at,"
                    "est_end,ended_at,last_hb,end_reason) values (?,?,?,?,?,0,1,?,?,?,?,?,?,?)",
                    (lid, "released", json.dumps(self.holder(repo, note)),
                     json.dumps(parsed), json.dumps(granted),
                     est, start, start + 30, start + 30 + est, start + 30 + ran, start + 30 + ran, "exit 0" if ok else "exit 1"))
                gpu = next((c for c in claims if c.startswith("gpu.")), None)
                pool = gpu.split(":")[0].split("#")[0] if gpu else None
                whole = int(bool(gpu) and not gpu.endswith("GB"))
                vram = {"gpu.big": 24.0, "gpu.small": 16.0}.get(pool)
                gbc = vram if whole else (float(gpu.split(":")[1][:-2]) if gpu else None)
                threads = next((float(c.split(":")[1]) for c in claims if c.startswith("cpu:")), None)
                self.store.db.execute(
                    "insert or replace into job_usage values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (lid, start + 30 + ran, repo, note.split(" {")[0].split(",")[0], " ".join(claims), ran, est, int(ok),
                     threads, cpu * self.rng.uniform(0.8, 1.1), cpu * 1.3, self.rng.uniform(1, 6), pool, whole, gbc,
                     gb * self.rng.uniform(0.9, 1.05) if gb else None, self.rng.uniform(25, 45) if gpu else None))

    def step(self):
        """One minute of life: some jobs end, new ones arrive."""
        now = time.time()
        for l in self.store.state()["leases"]:
            if l["state"] == "granted" and (now > l["est_end"] - 30 or self.rng.random() < 0.04):
                self.store.end(l["id"], "released", "exit 0")
        active = [l for l in self.store.state()["leases"] if l["state"] in ("queued", "granted")]
        for _ in range(self.rng.choice([0, 1, 1, 2]) if len(active) < 14 else 0):
            self.book(self.rng.choice(JOBS))
        self.store.schedule(force=True)


def build(seed=7, gpus=None, history=True):
    """The demo broker's state, ready to serve: (store, swap, usage, sim). gpus: [(index, name, MiB, watts)]."""
    global GPUS
    GPUS = gpus or GPUS
    rng = random.Random(seed)
    tmp = tempfile.mkdtemp(prefix="gq-demo-")
    path = os.path.join(tmp, "resources.toml")
    with open(path, "w") as f:
        f.write(resources_for(GPUS))
    store = Store(os.path.join(tmp, "gq.db"), Resources.load(path))
    swap = DemoSwap()
    swap.store = store
    usage = UsageLog(os.path.join(tmp, "usage.db"))
    if history:
        fill_usage(usage, time.time() - 7 * 86400, time.time(), rng)
    sim = Sim(store, rng)
    sim.past(36)
    # Now: two long GPU jobs and a model run hold the big cards, and a queue has formed behind them.
    sim.book(JOBS[0], age=2400, ran=2300)
    sim.book(JOBS[1], age=900, ran=800)
    sim.book(JOBS[7], age=600, ran=500)
    for j in (JOBS[2], JOBS[6], JOBS[3], JOBS[5], JOBS[9], JOBS[4], JOBS[8], JOBS[2]):
        sim.book(j, age=rng.uniform(60, 1500))
    store.schedule(force=True)
    return store, swap, usage, sim


def install(store, swap, usage):
    """Point the HTTP handlers at the demo instead of real hardware."""
    server.STORE, server.SWAP, server.USAGE = store, swap, usage
    server.gpu_stats = lambda: gpu_stats(store)
    server.gpus_with_temps = lambda: gpu_stats(store)
    server.host_stats = host_stats
    server.gpu_uuids = lambda: {}
    store.res.live_ids = swap.model_ids
    store.rank = None
    store.placed = None


def serve(host="127.0.0.1", port=8765):
    store, swap, usage, sim = build()
    install(store, swap, usage)

    def life():
        while True:
            time.sleep(20)
            try:
                sim.step()
                fill_usage(usage, time.time() - 120, time.time(), sim.rng)
            except Exception as e:  # noqa: BLE001
                print("demo:", e, flush=True)
    threading.Thread(target=life, daemon=True).start()
    srv = ThreadingHTTPServer((host, port), server.H)
    srv.daemon_threads = True
    print(f"gpuqueue demo on http://{host}:{port}/  (simulated GPUs and jobs; Ctrl-C to stop)\n"
          f"Try the CLI against it:  GQ_URL=http://{host}:{port} gq status", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="gpuqueue demo: simulated GPUs and jobs")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    serve(a.host, a.port)
