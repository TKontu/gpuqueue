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

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
