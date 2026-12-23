"""Usage history: samples GPUs, CPU and RAM every 10 s and stores one row per resource and minute
in var/usage.db (separate from the lease DB). Minutes that were not recorded have no row."""
from __future__ import annotations

import csv
import io
import sqlite3
import threading
import time

SAMPLE_S = 10
FULL = 95            # % usage that counts as "at full load"

SCHEMA = """
create table if not exists usage (
  ts integer not null,          -- start of the minute, epoch seconds
  resource text not null,       -- gpu0.. cpu ram
  n integer not null,           -- samples in the minute
  util_avg real, util_max real, -- % (ram: % of memory in use)
  full_pct real,                -- % of samples at >= 95% usage
  mem_avg_gb real, mem_max_gb real, mem_total_gb real,
  temp_max real, hotspot_max real, vram_temp_max real, power_avg_w real,
  primary key (ts, resource)
) without rowid;
"""
COLS = ("ts", "resource", "n", "util_avg", "util_max", "full_pct", "mem_avg_gb", "mem_max_gb", "mem_total_gb",
        "temp_max", "hotspot_max", "vram_temp_max", "power_avg_w")
AGG = ("sum(n) n, sum(util_avg*n)/sum(n) util_avg, max(util_max) util_max, sum(full_pct*n)/sum(n) full_pct, "
       "sum(mem_avg_gb*n)/sum(n) mem_avg_gb, max(mem_max_gb) mem_max_gb, max(mem_total_gb) mem_total_gb, "
       "max(temp_max) temp_max, max(hotspot_max) hotspot_max, max(vram_temp_max) vram_temp_max, "
       "avg(power_avg_w) power_avg_w, count(*) minutes")


def _cpu_times():
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:9]]
    return sum(v), v[3] + v[4]          # total, idle + iowait


def _avg(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def _max(v):
    return max((x for x in v if x is not None), default=None)


class UsageLog:
    def __init__(self, path, gpus=None, host=None):
        self.gpus, self.host = gpus, host
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("pragma journal_mode=wal")
        self.db.executescript(SCHEMA)
        self.minute, self.buf, self.cpu = None, {}, _cpu_times()

    # -- recording
    def sample(self):
        """{resource: {util, mem, total, temp, hotspot, vram_temp, power}} right now."""
        out = {}
        for g in self.gpus():
            if "error" not in g:
                out[f"gpu{g['index']}"] = {
                    "util": g["util"], "mem": g["mem_used"] / 1024, "total": g["mem_total"] / 1024, "temp": g.get("temp"),
                    "hotspot": g.get("junction_temp"), "vram_temp": g.get("mem_temp"), "power": g.get("power")}
        total, idle = _cpu_times()
        dt, di = total - self.cpu[0], idle - self.cpu[1]
        self.cpu = (total, idle)
        if dt > 0:
            out["cpu"] = {"util": min(100.0, max(0.0, 100 * (1 - di / dt)))}
        h = self.host()
        used = h["ram_total_gb"] - h["ram_avail_gb"]
        out["ram"] = {"util": 100 * used / h["ram_total_gb"], "mem": used, "total": h["ram_total_gb"]}
        return out

    def add(self, now, sample):
        m = int(now // 60 * 60)
        if self.minute is not None and m != self.minute:
            self.flush()
        self.minute = m
        for res, s in sample.items():
            self.buf.setdefault(res, []).append(s)

    def flush(self):
        rows = []
        for res, ss in self.buf.items():
            def col(k):
                return [s.get(k) for s in ss]
            u = col("util")
            rows.append((self.minute, res, len(ss), _avg(u), _max(u), 100 * sum(x >= FULL for x in u) / len(u),
                         _avg(col("mem")), _max(col("mem")), _max(col("total")), _max(col("temp")),
                         _max(col("hotspot")), _max(col("vram_temp")), _avg(col("power"))))
        self.buf = {}
        with self.lock:        # after a restart the minute may already have a row: keep the first
            self.db.executemany(f"insert or ignore into usage values ({','.join('?' * len(COLS))})", rows)

    def run(self):
        while True:
            time.sleep(SAMPLE_S - time.time() % SAMPLE_S)
            try:
                self.add(time.time(), self.sample())
            except Exception as e:  # noqa: BLE001
                print("usage log error:", e, flush=True)

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()

    # -- reading
    def series(self, since, until, step=60, resource=None):
        step = max(60, int(step) // 60 * 60)
        if (until - since) / step > 50000:
            raise ValueError("too many points: use a larger step or a shorter range")
        q, args = "", [step, step, since, until]
        if resource:
            q, args = " and resource=?", args + [resource]
        with self.lock:
            return [dict(r) for r in self.db.execute(
                f"select ts/?*? t, resource, {AGG} from usage where ts>=? and ts<?{q} group by t, resource order by t, resource", args)]

    def average(self, resource, since, until):
        """Average usage over the whole minutes in between, or None."""
        with self.lock:
            return self.db.execute("select sum(util_avg*n)/sum(n) from usage where resource=? and ts>=? and ts<=?",
                                   (resource, since, until - 60)).fetchone()[0]

    def summary(self, since, until):
        with self.lock:
            return [dict(r) for r in self.db.execute(
                f"select resource, {AGG}, min(ts) first_ts, max(ts) last_ts from usage where ts>=? and ts<?"
                " group by resource order by resource", (since, until))]


def to_csv(rows):
    f = io.StringIO()
    if rows:
        w = csv.writer(f)
        keys = [k for k in rows[0] if k != "t"]
        w.writerow(["time_utc", "epoch", *keys])
        for r in rows:
            w.writerow([time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(r["t"])), r["t"],
                        *(round(r[k], 2) if isinstance(r[k], float) else r[k] for k in keys)])
    return f.getvalue().encode()
