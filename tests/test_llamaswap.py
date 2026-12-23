import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuqueue.llamaswap import Watcher, claim_model

T = [10000.0]
def w(*running):
    x = Watcher("http://x", "k", now=lambda: T[0])
    x.on_running([{"model": m, "state": "ready", "cmd": "SECRET"} for m in running])
    x.on_inflight({"operation": "snapshot"})
    return x
def lease(claim, ago=0):
    return {"id": "L", "state": "granted", "granted_at": T[0] - ago, "claims": [claim], "holder": {"project": "p"}}
def view(x, *ls): return x.view(list(ls), lambda m: [0])
def req(x, m, i="1"): x.on_inflight({"operation": "upsert", "request": {"id": i, "model": m, "elapsed_ms": 2000}})

def test_counts_and_unleased():
    x = w("c2.a"); req(x, "c2.a")
    v = view(x)
    assert v["models"][0]["requests"] == 1 and v["models"][0]["oldest_s"] == 2
    assert "without a lease" in v["warnings"][0] and "SECRET" not in str(v)
    assert not view(x, lease("llm=c2.a"))["warnings"]
    x.on_inflight({"operation": "remove", "id": "1"}); T[0] += 30; 
    assert view(x)["models"][0]["requests"] == 0
def test_mineru_lease():
    x = w("a2.mineru"); req(x, "a2.mineru")
    assert "without a lease" in view(x)["warnings"][0]
    assert not view(x, lease("mineru"))["warnings"]
def test_load_times():
    got = []; x = Watcher("http://x", "k", now=lambda: T[0], on_load=lambda m, s: got.append((m, s)))
    st = lambda **k: x.on_status([{"id": m, "state": s} for m, s in k.items()])
    st(a="stopped", b="starting", c="stopped")          # b was already starting: not timed
    st(a="starting", c="starting"); T[0] += 40
    st(a="starting"); st(a="ready", b="ready", c="stopped")     # c failed
    assert got == [("a", 40)] and x.model_ids() == {"a", "b", "c"} and x.is_ready("a")
    st(a="stopped"); st(a="starting"); T[0] += 5; st(a="ready")
    assert got[-1] == ("a", 5)
def test_placeholder_ignored():
    x = w("not-loaded"); req(x, "not-loaded")
    x.on_status([{"id": "not-loaded", "state": "stopped"}])
    x.on_inflight({"operation": "snapshot", "requests": [{"id": "9", "model": "not-loaded"}]})
    v = view(x)
    assert not v["models"] and not v["warnings"] and not x.model_ids()
def test_claim_model():
    assert [claim_model(c) for c in ("llm=c2.x", "mineru", "cpu:8", "tei:1")] == ["c2.x", "a2.mineru", None, None]
def test_not_loaded():
    x = w("c2.a")
    assert not view(x, lease("llm=c2.b", 60))["warnings"]
    assert "not loaded" in view(x, lease("llm=c2.b", 400))["warnings"][0]
def test_idle_needs_full_observation():
    x = w("c2.a")
    assert not view(x, lease("llm=c2.a", 9000))["warnings"]      # just started watching
    T[0] += 1300; x.on_running([{"model": "c2.a", "state": "ready"}])
    assert "no requests" in view(x, lease("llm=c2.a", 9000))["warnings"][0]
def test_long_request_is_not_idle():
    x = w("c2.a"); req(x, "c2.a"); T[0] += 4000; x.on_running([{"model": "c2.a"}])
    assert not view(x, lease("llm=c2.a", 9000))["warnings"]
def test_plain_covers_and_placed_id():
    x = w("c2.gemma"); req(x, "c2.gemma")
    assert not view(x, lease("llm=gemma"))["warnings"]
    assert "without a lease" in view(x, lease("llm=c0.gemma"))["warnings"][0]
    assert x.placed_id("gemma", ["c0.gemma", "c2.gemma"]) == "c2.gemma"
    assert x.placed_id("qwen", ["c0.qwen", "c2.qwen"]) is None
    x.on_status([{"id": "c0.qwen", "state": "starting"}])
    assert x.placed_id("qwen", ["c0.qwen", "c2.qwen"]) == "c0.qwen"

def test_unreachable():
    x = w("c2.a"); T[0] += 100
    assert view(x)["ok"] is False

for k, f in list(globals().items()):
    if k.startswith("test_"): f(); print("ok", k)
