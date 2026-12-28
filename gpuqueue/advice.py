"""What finished jobs really used, and what to claim next time. `gq run` applies it (tighten) unless --exact.

`gq run` measures the process tree it started (CPU, RAM, GPU memory) and reports it when the job ends.
Jobs are matched by repository and job name (the module or script that ran), never by the full command."""
from __future__ import annotations

import json
import math
import statistics
import time

MIN_RUNS = 3         # runs of a job before a smaller claim is suggested
LONG = 600           # s: a run this long shows what the job uses even if it ended with an error
LOOK = 20            # latest runs considered
A2000_NOTE = "an A2000 is slower; keep the card your experiment needs"
GUARD_GB = 10        # a job that never passed this much GPU memory leaves a 3090 to a loaded model

SCHEMA = """create table if not exists job_usage (
  lease text primary key, ts real not null, repo text not null, job text not null, claims text not null,
  ran_s real not null, est_s real not null, ok integer,
  cpu_claim real, cpu_avg real, cpu_peak real, ram_peak_gb real,
  pool text, whole integer, gb_claim real, gpu_gb real, gpu_util real);
create index if not exists job_usage_job on job_usage (repo, job, ts);"""


def claimed(claims, granted, res):
    """(cpu threads, pool, whole card?, GB per card) of a lease; pool is None without a direct GPU claim."""
    cpu = sum(c["n"] for c in claims if c["t"] == "count" and c["name"] == "cpu")
    gpu = [c for c in granted if c["t"] in ("excl", "vram")]
    if not gpu:
        return cpu, None, 0, None
    pool = res.device_pool[gpu[0]["dev"]]
    whole = any(c["t"] == "excl" for c in gpu)
    return cpu, pool, int(whole), res.pools[pool]["vram_gb"] if whole else max(c["gb"] for c in gpu)


def _num(v, top):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= top else None


def record(store, lease, body, util):
    """Store one report from gq run. util: average load of the leased cards, % (other jobs on the card included)."""
    claims, granted = json.loads(lease["claims"]), json.loads(lease["granted_claims"] or "[]")
    cpu, pool, whole, gb = claimed(claims, granted, store.res)
    holder = json.loads(lease["holder"])
    row = (lease["id"], time.time(), store.group_of(holder), str(body.get("job") or "?")[:80],
           " ".join(c["raw"] for c in claims), max(0.0, time.time() - lease["granted_at"]), store.first_estimate(lease),
           int(bool(body.get("ok"))), cpu, _num(body.get("cpu_avg"), 1000), _num(body.get("cpu_peak"), 1000),
           _num(body.get("ram_peak_gb"), 10000), pool, whole, gb, _num(body.get("gpu_gb"), 1000), util)
    with store.lock:
        store.db.execute(f"insert or replace into job_usage values ({','.join('?' * len(row))})", row)
        return dict(store.db.execute("select * from job_usage where lease=?", (lease["id"],)).fetchone())


def runs(store, repo, job, pool):
    with store.lock:
        return [dict(r) for r in store.db.execute(
            "select * from job_usage where repo=? and job=? and pool is ? order by ts desc limit ?", (repo, job, pool, LOOK))]


def suggest(rows, res):
    """(claims to try, reasons) from the runs of one job, newest first. Uses peaks plus a margin."""
    # what a job uses shows in any long run; some jobs end every run with a non-zero code on purpose
    good = [r for r in rows if r["ok"] or r["ran_s"] >= LONG]
    if len(good) < MIN_RUNS:
        return [], []
    last, claims, why = good[0], [], []
    mem = [r["gpu_gb"] for r in good if r["gpu_gb"] is not None]
    if last["pool"] and len(mem) >= MIN_RUNS:
        need = math.ceil(max(mem) * 1.2 + 0.5)
        load = [r["gpu_util"] for r in good if r["gpu_util"] is not None and r["whole"]]
        small = res.pools.get("gpu.a2000", {}).get("vram_gb", 0)
        if last["whole"] and need <= last["gb_claim"] / 2 and load and statistics.mean(load) < 60:
            claims.append(f"{last['pool']}:{need}GB")
            why.append(f"peak {max(mem):.1f} GB and {statistics.mean(load):.0f}% load, so others can share the card")
        if last["pool"] == "gpu.3090" and need <= small - 1:
            claims.append(f"gpu.a2000:{need}GB")
            why.append(A2000_NOTE)
    peak = [r["cpu_peak"] for r in good if r["cpu_peak"] is not None]
    if last["cpu_claim"] and len(peak) >= MIN_RUNS:
        need = max(2, math.ceil(max(peak) * 1.5))      # wide margin: a busy machine makes jobs look smaller
        if need <= last["cpu_claim"] * 0.6:
            claims.append(f"cpu:{need}")
            why.append(f"peak {max(peak):.1f} threads")
    return claims, why


def estimate(rows):
    """A fair estimate in seconds, or None: the 90th percentile of good runs plus 20%, if theirs were far too long."""
    good = [r for r in rows if r["ok"]]
    if len(good) < MIN_RUNS or statistics.median(r["ran_s"] / r["est_s"] for r in good) > 0.5:
        return None
    ran = sorted(r["ran_s"] for r in good)
    return max(60.0, 1.2 * ran[min(len(ran) - 1, int(0.9 * len(ran)))])


def fmt(s):
    m = math.ceil(s / 60)
    return f"{m // 60}h{m % 60:02d}m" if m >= 60 else f"{m}m"


def advice(store, repo, job, pool):
    rows = runs(store, repo, job, pool)
    claims, why = suggest(rows, store.res)
    est = estimate(rows)
    text = ""
    if claims or est:
        gpu = [c for c in claims if not c.startswith("cpu")]
        rest = [f"-c {c}" for c in claims if c.startswith("cpu")] + ([f"-e {fmt(est)}"] if est else [])
        text = " or ".join(f"-c {c}" for c in gpu) + (" with " if gpu and rest else "") + " ".join(rest)
        text += f" ({'; '.join(why)})" if why else ""
    return {"runs": len(rows), "claims": claims, "est_s": est, "text": text}


def report(store, row):
    """Lines for the end of a job."""
    used = []
    if row["gpu_gb"] is not None:
        used.append(f"{row['gpu_gb']:.1f} of {row['gb_claim']:.0f} GB GPU memory")
    if row["gpu_util"] is not None:
        used.append(f"{row['gpu_util']:.0f}% card load" + ("" if row["whole"] else " (shared card)"))
    if row["cpu_avg"] is not None:
        used.append(f"{row['cpu_avg']:.1f} threads, peak {row['cpu_peak'] or row['cpu_avg']:.1f}"
                    + (f", of {row['cpu_claim']:.0f} claimed" if row["cpu_claim"] else ", none claimed"))
    used.append(f"{fmt(row['ran_s'])} of {fmt(row['est_s'])} estimated")
    out = ["used " + "; ".join(used)]
    top = max(row["cpu_peak"] or 0, 0)
    if top > 1.5 * max(1, row["cpu_claim"] or 0) and (row["cpu_avg"] or 0) > max(1, row["cpu_claim"] or 0):
        out.append(f"this job used more CPU than it claimed: next time claim cpu:{math.ceil(row['cpu_avg'])} or cap its threads")
    a = advice(store, row["repo"], row["job"], row["pool"])
    if a["text"]:
        out.append(f"next time for {row['job']} try {a['text']}; from {a['runs']} runs")
    return out


def overview(store, repo=None, days=14):
    """Per job: what was booked and used, worst waste first."""
    with store.lock:
        keys = store.db.execute("select repo, job, pool, count(*) n, max(ts) last, sum(ran_s) ran from job_usage where ts>?"
                                " and (? is null or repo=?) group by repo, job, pool", (time.time() - days * 86400, repo, repo)).fetchall()
    out = []
    for k in keys:
        rows = runs(store, k["repo"], k["job"], k["pool"])

        def top(c):
            return max((r[c] for r in rows if r[c] is not None), default=None)

        def mid(c):
            v = [r[c] for r in rows if r[c] is not None]
            return statistics.mean(v) if v else None
        out.append({"repo": k["repo"], "job": k["job"], "pool": k["pool"], "runs": k["n"], "last": k["last"], "hours": k["ran"] / 3600,
                    "claims": rows[0]["claims"], "gb_claim": rows[0]["gb_claim"], "gpu_gb": top("gpu_gb"), "gpu_util": mid("gpu_util"),
                    "cpu_claim": rows[0]["cpu_claim"], "cpu_avg": mid("cpu_avg"), "cpu_peak": top("cpu_peak"), "ram_peak_gb": top("ram_peak_gb"),
                    "est_used": statistics.median(r["ran_s"] / r["est_s"] for r in rows),
                    "advice": advice(store, k["repo"], k["job"], k["pool"])["text"]})
    return sorted(out, key=lambda r: (not r["advice"], -r["hours"]))


def tighten(store, holder, claims, est, big_busy):
    """(claims, estimate s, notes) for gq run from this job's own runs: the peaks plus a margin, as advice suggests.
    A job that never used 10 GB goes to an A2000 instead of a 3090 holding a loaded model (a reload costs minutes)."""
    try:
        from .core import parse_claim
        job = holder.get("job")
        gpu = [p for p in (parse_claim(c, store.res) for c in claims) if p["t"] in ("any", "anyvram", "excl", "vram")]
        if not job or job == "shell" or len(gpu) > 1:     # "shell": unrelated one-liners share that name
            return claims, est, []
        g = gpu[0] if gpu else None
        pool = (g.get("pool") or store.res.device_pool[g["dev"]]) if g else None
        good = [r for r in runs(store, store.group_of(holder), job, pool) if r["ok"] or r["ran_s"] >= LONG]
        if len(good) < MIN_RUNS:
            return claims, est, []
        out, notes = list(claims), []

        def swap(old, new, why):
            out[out.index(old)] = new
            notes.append(f"{old} -> {new} ({why})")
        mem = [r["gpu_gb"] for r in good if r["gpu_gb"] is not None]
        if g and g["t"] in ("any", "anyvram") and g.get("n", 1) == 1 and len(mem) >= MIN_RUNS:
            need, top = math.ceil(max(mem) * 1.2 + 0.5), max(mem)
            size = store.res.pools[pool]["vram_gb"]
            gb = g.get("gb", size)
            load = [r["gpu_util"] for r in good if r["gpu_util"] is not None]
            if pool == "gpu.3090" and top < GUARD_GB and need < store.res.pools.get("gpu.a2000", {}).get("vram_gb", 0) and big_busy():
                swap(g["raw"], f"gpu.a2000:{need}GB", f"peak {top:.1f} GB; a 3090 holds a loaded model")
            elif need <= gb * 0.6 and (g["t"] == "anyvram" or (load and statistics.mean(load) < 60)):
                swap(g["raw"], f"{pool}:{need}GB", f"peak {top:.1f} GB")
        peak = [r["cpu_peak"] for r in good if r["cpu_peak"] is not None]
        cpu = next((c for c in claims if parse_claim(c, store.res).get("name") == "cpu"), None)
        if cpu and len(peak) >= MIN_RUNS:
            have, need = parse_claim(cpu, store.res)["n"], max(2, math.ceil(max(peak) * 1.5))
            if need <= have * 0.6:
                swap(cpu, f"cpu:{need}", f"peak {max(peak):.1f} threads")
        e = estimate(good)
        if e and e < est * 0.8:
            notes.append(f"estimate {fmt(est)} -> {fmt(e)} (90th percentile of {len(good)} runs + 20%)")
            est = e
        return out, est, notes
    except Exception:            # advice only: never block a lease
        return claims, est, []
