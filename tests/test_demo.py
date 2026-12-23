"""The demo builds quickly and serves a believable state; the export writes a static site with nothing private."""
import json, os, subprocess, sys, tempfile, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from gpuqueue import demo


def test_build():
    t = time.time()
    store, swap, usage, sim = demo.build()
    assert time.time() - t < 20
    v = store.state()["leases"]
    states = {l["state"] for l in v}
    assert {"granted", "queued"} <= states and "live" in {l["level"] for l in v}
    for _ in range(5):
        sim.step()
    assert usage.summary(time.time() - 7 * 86400, time.time())


def test_export():
    out = tempfile.mkdtemp()
    env = {**os.environ, "GQ_HOME": tempfile.mkdtemp(), "PATH": "/nonexistent"}    # no nvidia-smi, no history
    r = subprocess.run([sys.executable, "-m", "gpuqueue.export", "--out", out], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    files = set(os.listdir(out))
    assert {"index.html", "state.json", "history.json", "advice.json", "usage-7d.json", "summary-24h.json"} <= files
    page = open(os.path.join(out, "index.html")).read()
    assert "window.GQ_STATIC" in page
    assert json.load(open(os.path.join(out, "state.json")))["leases"]


if __name__ == "__main__":
    test_build(); print("ok test_build")
    test_export(); print("ok test_export")
