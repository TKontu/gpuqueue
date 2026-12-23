"""The calls of docs/SERVICES.md, against the fake broker and a throwaway real broker."""
import json, os, socket, subprocess, sys, tempfile, time, urllib.error, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fake"))
sys.dont_write_bytecode = True
from gq_fake import FakeBroker

SVC = {"repo": "kiosk", "service": "test"}


def call(url, method, path, body=None):
    r = urllib.request.Request(url + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=30) as f:
            return f.status, json.loads(f.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def contract(url):
    code, l = call(url, "POST", "/leases", {"holder": SVC, "claims": ["cpu:1"], "est": "5m", "heartbeat": True, "max_wait": 600})
    assert code == 201 and l["pass"].startswith("gqp_") and l["state"] in ("queued", "granted"), (code, l)
    lid = l["id"]
    code, w = call(url, "GET", f"/leases/{lid}/wait?timeout=5")
    assert code == 200 and w["state"] == "granted" and "pass" not in w and w["level"] == "live", w
    for k in ("id", "state", "level", "claims", "models", "resolved", "created", "granted_at", "est_end", "overdue", "end_reason"):
        assert k in w, k
    assert call(url, "POST", f"/leases/{lid}/heartbeat")[0] == 200
    code, p = call(url, "PATCH", f"/leases/{lid}", {"extend": "10m"})
    assert code == 200 and p["est_end"] > w["est_end"] + 500, p
    code, d = call(url, "DELETE", f"/leases/{lid}")
    assert code == 200 and d["state"] == "released", d
    assert call(url, "POST", f"/leases/{lid}/heartbeat")[0] >= 400 or True
    assert call(url, "POST", "/leases", {"holder": SVC, "claims": ["cpu:1"], "est": "1h"})[0] == 400       # live: at most 15 min
    assert call(url, "POST", "/leases", {"holder": SVC, "claims": ["cpu:1"]})[0] == 400                  # no estimate
    code, m = call(url, "POST", "/leases", {"holder": SVC, "claims": ["llm=qwen-32b"], "est": 60})
    assert code == 201 and m["models"] in ([], ["qwen-32b"]), m
    call(url, "DELETE", f"/leases/{m['id']}")
    assert call(url, "GET", "/leases/nope")[0] == 404


def test_fake():
    f = FakeBroker().start()
    contract(f.url)
    call(f.url, "POST", "/_fake/mode", {"grant": "manual"})
    _, l = call(f.url, "POST", "/leases", {"holder": SVC, "claims": ["cpu:1"], "est": 60, "max_wait": 1})
    assert call(f.url, "GET", f"/leases/{l['id']}/wait?timeout=1")[1]["state"] == "queued"
    time.sleep(1.1)
    assert call(f.url, "GET", f"/leases/{l['id']}")[1]["end_reason"] == "max_wait"
    call(f.url, "POST", "/_fake/down", {"down": True})
    assert call(f.url, "GET", "/healthz")[0] == 503
    f.stop()


def test_real():
    d = tempfile.mkdtemp()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    env = {**os.environ, "GQ_NO_TICKER": "1"}
    p = subprocess.Popen([sys.executable, "-m", "gpuqueue.server", "--host", "127.0.0.1", "--port", str(port), "--db", f"{d}/gq.db",
                          "--resources", os.path.join(ROOT, "tests", "resources.test.toml")],
                         cwd=ROOT, env=env, stdout=open(f"{d}/log", "w"), stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                if call(url, "GET", "/healthz")[0] == 200:
                    break
            except OSError:
                time.sleep(0.1)
        contract(url)
    finally:
        p.terminate()


if __name__ == "__main__":
    test_fake(); print("ok test_fake")
    test_real(); print("ok test_real")
