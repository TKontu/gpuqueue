"""Export a static, read-only snapshot of the dashboard: no broker behind it, nothing private in it.

    gq-export --out site/ [--usage var/usage.db] [--days 7]

The jobs, queue, advice and history are the demo's invented projects. Only the usage charts come from your
machine: the busiest window of --days in usage.db, moved so that it ends now (no real dates). GPU names come
from nvidia-smi when it is there (no serial numbers or UUIDs). Serve the folder from any static host.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import tomllib
import urllib.request
from http.server import ThreadingHTTPServer

from . import demo, server

RANGES = {"1h": 60, "6h": 60, "24h": 300, "7d": 1800, "30d": 7200}    # as in web/index.html
PAST = 500


def local_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,power.limit", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        gpus = []
        for line in out.strip().splitlines():
            i, name, mem, watts = [x.strip() for x in line.split(",")]
            gpus.append((int(i), name.replace("NVIDIA ", "").replace("GeForce ", ""), int(mem), float(watts) if watts[:1].isdigit() else 200.0))
        return gpus or None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def busiest(db, days):
    """Start of the window of `days` with the highest average GPU use (stepping by 6 hours)."""
    lo, hi = db.execute("select min(ts), max(ts) from usage").fetchone()
    if lo is None:
        return None
    span, best = days * 86400, (None, -1.0)
    if hi - lo <= span:
        return lo
    for t in range(int(lo), int(hi - span) + 1, 6 * 3600):
        v = db.execute("select avg(util_avg) from usage where resource like 'gpu%' and ts>=? and ts<?", (t, t + span)).fetchone()[0] or 0
        if v > best[1]:
            best = (t, v)
    return best[0]


def copy_usage(src, dst, days):
    """The busiest window of src, shifted to end at the current minute. Returns its length in days."""
    a = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    start = busiest(a, days)
    if start is None:
        return 0
    end = min(start + days * 86400, a.execute("select max(ts) from usage").fetchone()[0] + 60)
    shift = int(time.time()) // 60 * 60 - end
    rows = a.execute("select * from usage where ts>=? and ts<? and (resource like 'gpu%' or resource in ('cpu','ram'))",
                     (start, end)).fetchall()
    with dst.lock:
        dst.db.execute("delete from usage")
        dst.db.execute("begin")
        dst.db.executemany("insert into usage values (?,?,?,?,?,?,?,?,?,?,?,?,?)", [(r[0] + shift, *r[1:]) for r in rows])
        dst.db.execute("commit")
    return (end - start) / 86400


def private_words(home):
    """Names that must never appear in a public snapshot: the real config's projects and services."""
    words = {"192.168.", "GPU-"}
    try:
        with open(os.path.join(home, "resources.toml"), "rb") as f:
            cfg = tomllib.load(f)
        p = cfg.get("priority", {})
        words |= {*p.get("high", []), *p.get("medium", []), *p.get("aliases", {}), *p.get("aliases", {}).values(),
                  *cfg.get("live", {}).get("services", [])}
    except (OSError, tomllib.TOMLDecodeError):
        pass
    return {w for w in words if len(w) >= 4}


def main():
    ap = argparse.ArgumentParser(description="Export a static dashboard snapshot (invented jobs, your usage charts)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--usage", default=None, help="usage.db with history (default <home>/var/usage.db; synthetic if absent)")
    ap.add_argument("--days", type=float, default=7)
    a = ap.parse_args()
    home = server.home()
    src = a.usage or os.path.join(home, "var", "usage.db")
    store, swap, usage, sim = demo.build(gpus=local_gpus(), history=not os.path.exists(src))
    got = copy_usage(src, usage, a.days) if os.path.exists(src) else 7.0
    demo.install(store, swap, usage)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    files = {"state.json": "/state", "history.json": f"/history?limit={PAST}", "advice.json": "/advice",
             "cloud.json": "/usage/cloud?since=0"}
    for r, step in RANGES.items():
        files[f"usage-{r}.json"] = f"/usage?last={r}&step={step}s"
        files[f"summary-{r}.json"] = f"/usage/summary?last={r}"
    os.makedirs(a.out, exist_ok=True)
    out = {}
    for name, path in files.items():
        with urllib.request.urlopen(base + path, timeout=30) as f:
            out[name] = f.read()
    srv.shutdown()
    now = json.loads(out["state.json"])["now"]
    with open(server.asset("web", "index.html"), encoding="utf-8") as f:
        page = f.read()
    tag = f'<script>window.GQ_STATIC = {{"base": "./", "now": {now}}};</script>\n'
    page = page.replace("<script>", tag + "<script>", 1).replace(
        "<title>gpuqueue</title>", "<title>gpuqueue · demo snapshot</title>", 1)
    out["index.html"] = page.encode()
    bad = private_words(home)
    for name, data in out.items():
        text = data.decode("utf-8", "replace")
        hit = sorted(w for w in bad if w in text)
        if hit or re.search(r"\b(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d+\.\d+\b", text):
            sys.exit(f"gq-export: {name} would contain private names or addresses ({', '.join(hit) or 'an IP address'}); nothing written")
    for name, data in out.items():
        with open(os.path.join(a.out, name), "wb") as f:
            f.write(data)
    print(f"gq-export: wrote {len(out)} files to {a.out} ({got:.1f} days of usage from {'your history' if os.path.exists(src) else 'the demo'})."
          f" Open {os.path.join(a.out, 'index.html')} through any static web server.")


if __name__ == "__main__":
    main()
