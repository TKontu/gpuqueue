import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuqueue.usage import UsageLog, to_csv

def log():
    return UsageLog(os.path.join(tempfile.mkdtemp(), "u.db"),
                    lambda: [{"index": 0, "util": 100, "mem_used": 1024, "mem_total": 2048, "temp": 70, "power": None}, {"error": "x"}],
                    lambda: {"ram_total_gb": 200, "ram_avail_gb": 150})

def test_minute_rows_and_full_load():
    u = log()
    for i, x in enumerate([100, 95, 50, 0]):
        u.add(600 + i * 10, {"gpu0": {"util": x, "mem": i, "total": 12, "temp": 60 + i}})
    u.add(660, {"gpu0": {"util": 100}})
    u.flush()
    a, b = u.series(0, 1000)
    assert (a["t"], a["n"], a["util_avg"], a["util_max"], a["full_pct"], a["mem_max_gb"], a["temp_max"]) == (600, 4, 61.25, 100, 50, 3, 63)
    assert b["temp_max"] is None and b["full_pct"] == 100
    c, = u.series(0, 1200, step=600)                    # weighted by samples
    assert c["util_avg"] == 69 and c["full_pct"] == 60 and c["minutes"] == 2

def test_gap_has_no_rows():
    u = log()
    u.add(600, {"cpu": {"util": 5}}); u.add(1200, {"cpu": {"util": 5}}); u.flush()
    assert [r["t"] for r in u.series(0, 2000)] == [600, 1200]

def test_restart_in_same_minute():
    u = log()
    u.add(600, {"cpu": {"util": 5}}); u.flush()
    u.add(630, {"cpu": {"util": 9}}); u.flush()
    assert len(u.series(0, 2000)) == 1

def test_sample_and_csv():
    u = log()
    s = u.sample()
    assert s["gpu0"]["util"] == 100 and s["ram"]["util"] == 25 and "gpu1" not in s
    u.add(600, s); u.flush()
    assert to_csv(u.series(0, 1000, resource="gpu0")).decode().splitlines()[1].startswith("1970-01-01T00:10:00Z,600,gpu0,1,100")

def fake_proc(stat, psi_some, psi_full, sdb_ticks, nfs_calls, nfs_ms):
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "pressure")); os.makedirs(os.path.join(d, "self"))
    open(os.path.join(d, "stat"), "w").write("cpu  " + " ".join(map(str, stat)) + " 0 0\n")
    open(os.path.join(d, "pressure", "io"), "w").write(
        f"some avg10=0.00 avg60=0.00 avg300=0.00 total={psi_some}\nfull avg10=0.00 avg60=0.00 avg300=0.00 total={psi_full}\n")
    open(os.path.join(d, "diskstats"), "w").write(
        f"   8      16 sdb 1 0 0 0 0 0 0 0 0 {sdb_ticks} 0 0 0 0 0 0 0\n"
        f"   8      17 sdb1 1 0 0 0 0 0 0 0 0 {sdb_ticks} 0 0 0 0 0 0 0\n"
        f"   7       0 loop0 1 0 0 0 0 0 0 0 0 5 0 0 0 0 0 0 0\n")
    open(os.path.join(d, "self", "mountstats"), "w").write(
        "device overlay mounted on / with fstype overlay\n"
        "device srv:/data mounted on /work with fstype nfs4 statvers=1.1\n"
        "\tRPC iostats version: 1.1  p/v: 100003/4 (nfs)\n"
        f"\t        READ: {nfs_calls} {nfs_calls} 0 0 0 0 0 {nfs_ms} 0\n"
        "\t        NULL: 0 0 0 0 0 0 0 0 0\n")
    return d

def test_io_waits_disks_and_nfs_are_sampled():
    import gpuqueue.usage as U
    d = fake_proc([100, 0, 0, 900, 0, 0, 0, 0], 0, 0, 0, 0, 0)
    u = UsageLog(os.path.join(tempfile.mkdtemp(), "u.db"), lambda: [], lambda: {"ram_total_gb": 2, "ram_avail_gb": 1}, proc=d)
    u.io_at -= 10                                      # ten seconds later:
    fake = fake_proc([200, 0, 0, 1000, 600, 0, 0, 0], 4_000_000, 1_000_000, 5000, 200, 2000)   # psi µs, busy ms
    for name in ("stat", "diskstats"):
        os.replace(os.path.join(fake, name), os.path.join(d, name))
    os.replace(os.path.join(fake, "pressure", "io"), os.path.join(d, "pressure", "io"))
    os.replace(os.path.join(fake, "self", "mountstats"), os.path.join(d, "self", "mountstats"))
    s = u.sample()
    assert s["cpu"]["util"] == 12.5 and s["iowait"]["util"] == 75    # 100 busy, 600 iowait of 800
    assert round(s["io.some"]["util"]) == 40 and round(s["io.full"]["util"]) == 10
    assert round(s["disk.sdb"]["util"]) == 50 and "disk.sdb1" not in s and "disk.loop0" not in s
    assert round(s["nfs.work.ops"]["util"]) == 20 and s["nfs.work.ms"]["util"] == 10
    assert not any(k.startswith("nfs.root") for k in s)

def test_missing_io_sources_give_no_rows():
    d = tempfile.mkdtemp()
    open(os.path.join(d, "stat"), "w").write("cpu  1 0 0 1 0 0 0 0 0 0\n")
    u = UsageLog(os.path.join(tempfile.mkdtemp(), "u.db"), lambda: [], lambda: {"ram_total_gb": 2, "ram_avail_gb": 1}, proc=d)
    assert set(u.sample()) <= {"cpu", "iowait", "ram"}

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
