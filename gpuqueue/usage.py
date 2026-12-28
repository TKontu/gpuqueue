"""Usage history: samples GPUs, CPU, RAM and I/O waits every 10 s and stores one row per resource and
minute in var/usage.db (separate from the lease DB). Minutes that were not recorded have no row.

I/O rows use the util columns with the unit in the resource name or below:
  iowait          % of CPU time idle while waiting for I/O (not counted in `cpu`)
  io.some         % of time at least one task was stalled on I/O (Linux PSI, /proc/pressure/io)
  io.full         % of time every non-idle task was stalled on I/O
  disk.<dev>      % of time the block device was busy (/proc/diskstats io_ticks)
  nfs.<mount>.ms  average milliseconds per NFS call on that mount (/proc/self/mountstats)
  nfs.<mount>.ops NFS calls per second on that mount
A file that is missing (no PSI, no NFS mount) just gives no row."""
from __future__ import annotations

import csv
import io
import os
import re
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


def _cpu_times(proc="/proc"):
    with open(f"{proc}/stat") as f:
        v = [int(x) for x in f.readline().split()[1:9]]
    return sum(v), v[3] + v[4], v[4]    # total, idle + iowait, iowait


DISK_RE = re.compile(r"(sd[a-z]+|vd[a-z]+|xvd[a-z]+|nvme\d+n\d+)")   # whole disks, not partitions


def _io_counters(proc="/proc"):
    """Cumulative I/O counters: {"io.some"/"io.full": stall µs, "disk.<dev>": busy ms,
    "nfs.<mount>": (calls, ms)}. Sources that do not exist are left out."""
    out = {}
    try:
        with open(f"{proc}/pressure/io") as f:
            for line in f:
                kind, *fields = line.split()
                out[f"io.{kind}"] = int(dict(x.split("=") for x in fields)["total"])
    except (OSError, KeyError, ValueError):
        pass
    try:
        with open(f"{proc}/diskstats") as f:
            for line in f:
                p = line.split()
                if len(p) > 12 and DISK_RE.fullmatch(p[2]):
                    out[f"disk.{p[2]}"] = int(p[12])
    except (OSError, ValueError):
        pass
    try:
        with open(f"{proc}/self/mountstats") as f:
            mount, calls, ms = None, 0, 0
            for line in f:
                if line.startswith("device "):
                    if mount:
                        out[mount] = (calls, ms)
                    p = line.split()
                    nfs = len(p) > 7 and p[7].startswith("nfs")
                    name = p[4].strip("/").replace("/", ".") or "root"
                    mount, calls, ms = (f"nfs.{name}" if nfs else None), 0, 0
                elif mount and ":" in line:
                    op, _, rest = line.strip().partition(":")
                    v = rest.split()
                    if op.isupper() and len(v) >= 8:    # ops trans timeouts sent recv queue rtt execute
                        calls, ms = calls + int(v[0]), ms + int(v[7])
            if mount:
                out[mount] = (calls, ms)
    except (OSError, ValueError, IndexError):
        pass
    return out


def _io_rates(before, after, seconds):
    """Rows for one sample interval from two _io_counters readings."""
    rows = {}
    for key, b in after.items():
        a = before.get(key)
        if a is None or seconds <= 0:
            continue
        if key.startswith("io."):
            rows[key] = {"util": min(100.0, max(0.0, (b - a) / 1e4 / seconds))}
        elif key.startswith("disk."):
            rows[key] = {"util": min(100.0, max(0.0, (b - a) / 10 / seconds))}
        else:
            calls, ms = b[0] - a[0], b[1] - a[1]
            rows[f"{key}.ops"] = {"util": max(0.0, calls / seconds)}
            if calls > 0:
                rows[f"{key}.ms"] = {"util": max(0.0, ms / calls)}
    return rows


def _avg(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def _max(v):
    return max((x for x in v if x is not None), default=None)


class UsageLog:
    def __init__(self, path, gpus=None, host=None, proc="/proc"):
        self.gpus, self.host, self.proc = gpus, host, proc
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("pragma journal_mode=wal")
        self.db.executescript(SCHEMA)
        self.minute, self.buf, self.cpu = None, {}, _cpu_times(proc)
        self.io, self.io_at = _io_counters(proc), time.monotonic()

    # -- recording
    def sample(self):
        """{resource: {util, mem, total, temp, hotspot, vram_temp, power}} right now."""
        out = {}
        for g in self.gpus():
            if "error" not in g:
                out[f"gpu{g['index']}"] = {
                    "util": g["util"], "mem": g["mem_used"] / 1024, "total": g["mem_total"] / 1024, "temp": g.get("temp"),
                    "hotspot": g.get("junction_temp"), "vram_temp": g.get("mem_temp"), "power": g.get("power")}
        total, idle, wait = _cpu_times(self.proc)
        dt, di, dw = total - self.cpu[0], idle - self.cpu[1], wait - self.cpu[2]
        self.cpu = (total, idle, wait)
        if dt > 0:
            out["cpu"] = {"util": min(100.0, max(0.0, 100 * (1 - di / dt)))}
            out["iowait"] = {"util": min(100.0, max(0.0, 100 * dw / dt))}
        io_now, at = _io_counters(self.proc), time.monotonic()
        out.update(_io_rates(self.io, io_now, at - self.io_at))
        self.io, self.io_at = io_now, at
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
