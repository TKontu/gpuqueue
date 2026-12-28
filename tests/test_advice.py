import importlib.machinery, importlib.util, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from gpuqueue import advice
from test_core import store, ROOT
_l = importlib.machinery.SourceFileLoader("gqc", os.path.join(ROOT, "bin", "gq"))
gq = importlib.util.module_from_spec(importlib.util.spec_from_loader("gqc", _l)); _l.exec_module(gq)
H = {"repo": "beta", "job": "x.fit"}

def ran(s, claims, est=3600, took=600, util=30, ok=True, **u):
    l = s.create(H, claims, est)
    s.db.execute("update leases set granted_at=granted_at-? where id=?", (took, l["id"]))
    row = advice.record(s, s.get(l["id"]), {"job": "x.fit", "ok": ok, **u}, util)
    s.end(l["id"]); return row

def test_suggests_after_three_runs():
    s = store(); U = dict(cpu_avg=1.0, cpu_peak=1.2, gpu_gb=4.3)
    for _ in range(2): r = ran(s, ["gpu.3090:1", "cpu:4"], **U)
    assert "next time" not in " ".join(advice.report(s, r))
    r = ran(s, ["gpu.3090:1", "cpu:4"], **U)
    a = advice.advice(s, "beta", "x.fit", "gpu.3090")
    assert a["claims"] == ["gpu.3090:6GB", "gpu.a2000:6GB", "cpu:2"] and 700 < a["est_s"] < 740, a
    assert "-c gpu.3090:6GB or -c gpu.a2000:6GB with -c cpu:2 -e 13m" in advice.report(s, r)[-1], advice.report(s, r)

def test_no_sharing_of_a_busy_card_and_failed_runs_ignored():
    s = store()
    for _ in range(3): ran(s, ["gpu.3090:1"], util=95, took=3000, gpu_gb=15, cpu_avg=1, cpu_peak=1)
    assert advice.advice(s, "beta", "x.fit", "gpu.3090")["text"] == ""
    s = store()
    for _ in range(5): ran(s, ["gpu.3090:1"], ok=False, took=60, gpu_gb=1, cpu_avg=1, cpu_peak=1)
    assert advice.advice(s, "beta", "x.fit", "gpu.3090")["claims"] == []

def test_long_failed_runs_count_for_memory_not_time():
    s = store()
    for _ in range(3): ran(s, ["gpu.a2000:1"], took=7200, ok=False, util=1, gpu_gb=2.7)
    a = advice.advice(s, "beta", "x.fit", "gpu.a2000")
    assert a["claims"] == ["gpu.a2000:4GB"] and a["est_s"] is None, a

def test_hint_when_waiting():
    s = store()
    for _ in range(3): ran(s, ["gpu.3090:1", "cpu:4"], cpu_avg=1, cpu_peak=1.2, gpu_gb=4.3)
    s.create({"repo": "y"}, ["gpu.3090:2"], 7200)
    q = s.create(H, ["gpu.3090:1", "cpu:4"], 3600)
    h = s.hint(s.get(q["id"]))
    assert q["state"] == "queued" and h["claims"] == ["gpu.a2000:6GB", "cpu:2"] and h["start"] - time.time() < 5

def test_overview_and_bad_numbers():
    s = store(); ran(s, ["cpu:8"], cpu_avg="x", cpu_peak=-1, ram_peak_gb=1e9, gpu_gb=None, util=None)
    o = advice.overview(s); assert len(o) == 1 and o[0]["cpu_peak"] is None and o[0]["repo"] == "beta"

def test_job_name():
    n = gq.job_name
    assert n(["env", "A=1", "bash", "-c", 'echo "x $GQ" >&2; exec "$@"', "_", "/v/bin/python", "-m", "exp.move", "MV-50", "fit"]) == "exp.move"
    assert n(["env", "PYTHONPATH=.", "/v/bin/python", "/w/extra_seeds.py", "36014"]) == "extra_seeds.py"
    assert n(["bash", "-c", "cd x && python -m pytest -q --token=SECRET"]) == "pytest"
    assert n(["cargo", "test"]) == "cargo test" and n(["true"]) == "true"

def test_meter():
    import subprocess, threading
    p = subprocess.Popen([sys.executable, "-c", "import subprocess,sys;[q.wait() for q in [subprocess.Popen([sys.executable,'-c','import time;t=time.time()\\nwhile time.time()-t<12: pass']) for _ in range(2)]]"])
    m = gq.Meter(p.pid, []); stop = threading.Event(); threading.Thread(target=m.run, args=(stop,), daemon=True).start()
    p.wait(); stop.set(); r = m.result()
    assert 0.8 < r["cpu_peak"] < 2.6 and r["ram_peak_gb"] > 0.005, r

def test_tighten_after_three_good_runs():
    s = store(); U = dict(cpu_avg=1.0, cpu_peak=1.2, gpu_gb=4.3)
    for _ in range(2): ran(s, ["gpu.3090:1", "cpu:8"], **U)
    assert advice.tighten(s, H, ["gpu.3090:1", "cpu:8"], 3600, lambda: False) == (["gpu.3090:1", "cpu:8"], 3600, [])
    ran(s, ["gpu.3090:1", "cpu:8"], **U)
    c, e, notes = advice.tighten(s, H, ["gpu.3090:1", "cpu:8"], 3600, lambda: False)
    assert c == ["gpu.3090:6GB", "cpu:2"] and 700 < e < 740 and len(notes) == 3, (c, e, notes)
    assert advice.tighten(s, {"repo": "beta"}, ["gpu.3090:1"], 3600, lambda: False)[2] == []   # no job: unchanged

def test_tighten_routes_small_jobs_off_a_busy_3090():
    s = store()
    for _ in range(3): ran(s, ["gpu.3090:1"], util=95, gpu_gb=3.0, cpu_avg=1, cpu_peak=1)
    assert advice.tighten(s, H, ["gpu.3090:1"], 600, lambda: False)[0] == ["gpu.3090:1"]   # busy card, no model loaded
    assert advice.tighten(s, H, ["gpu.3090:1"], 600, lambda: True)[0] == ["gpu.a2000:5GB"]
    s = store()
    for _ in range(3): ran(s, ["gpu.3090:1"], util=95, gpu_gb=11.0, cpu_avg=1, cpu_peak=1)
    assert advice.tighten(s, H, ["gpu.3090:1"], 600, lambda: True)[0] == ["gpu.3090:1"]    # needs more than 10 GB

def test_tighten_never_breaks_a_lease():
    s = store()
    assert advice.tighten(s, H, ["nonsense:::"], 600, lambda: 1 / 0) == (["nonsense:::"], 600, [])

def test_job_names_tell_subcommands_apart_and_shell_is_never_tightened():
    n = gq.job_name
    assert n(["cargo", "test", "--release"]) == "cargo test" and n(["cargo", "+nightly", "run"]) == "cargo run"
    assert n(["make", "-j8", "all"]) == "make all"
    s = store(); h = {"repo": "beta", "job": "shell"}
    for _ in range(3):
        l = s.create(h, ["cpu:8"], 3600); s.db.execute("update leases set granted_at=granted_at-600 where id=?", (l["id"],))
        advice.record(s, s.get(l["id"]), {"job": "shell", "ok": True, "cpu_avg": 1, "cpu_peak": 1}, None); s.end(l["id"])
    assert advice.tighten(s, h, ["cpu:8"], 3600, lambda: False) == (["cpu:8"], 3600, [])

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
