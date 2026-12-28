import os, sys, time, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuqueue.core import Resources, Store, ClaimError
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def store(paused=None):
    res = Resources.load(os.path.join(ROOT, "tests", "resources.test.toml"))
    for p in res.pools.values():
        p.pop("paused", None)          # tests don't depend on what is paused right now
    res.pools["gpu.a2000"]["paused"] = paused or {}
    return Store(os.path.join(tempfile.mkdtemp(), "t.db"), res)

H = {"project": "t"}

def test_exclusive_and_queue():
    s = store()
    a = s.create(H, ["gpu.3090:2"], 3600)
    assert a["state"] == "granted"
    b = s.create(H, ["gpu.3090#0"], 600)
    assert b["state"] == "queued"
    s.end(a["id"])
    assert s.get(b["id"])["state"] == "granted"

def test_same_model_shares_different_model_queues():
    s = store()
    assert s.create(H, ["llm=qwen"], 600)["state"] == "granted"
    assert s.create(H, ["llm=qwen"], 600)["state"] == "granted"
    assert s.create(H, ["llm=gemma"], 600)["state"] == "queued"
    assert s.create(H, ["gpu.3090#1"], 600)["state"] == "queued"   # llm uses both 3090s

def test_vram_packing():
    s = store()
    assert s.create(H, ["gpu.a2000#4:6GB"], 600)["state"] == "granted"
    assert s.create(H, ["gpu.a2000#4:6GB"], 600)["state"] == "granted"
    assert s.create(H, ["gpu.a2000#4:1GB"], 600)["state"] == "queued"

def test_no_jumping_unless_backfill():
    s = store()
    a = s.create(H, ["cpu:16"], 3600)                     # until +1h
    b = s.create(H, ["cpu:20"], 600)                      # waits for a
    assert b["state"] == "queued"
    c = s.create(H, ["cpu:4"], 7200)                      # fits now but would delay b
    assert c["state"] == "queued"
    d = s.create(H, ["cpu:4"], 1800)                      # done before b can start: backfill
    assert d["state"] == "granted"
    e = s.create(H, ["tei"], 7200)                         # unrelated: granted
    assert e["state"] == "granted"

def test_revise_earlier_frees_backfill():
    s = store()
    a = s.create(H, ["cpu:16"], 600)
    s.create(H, ["cpu:20"], 600)
    c = s.create(H, ["cpu:4"], 1800)
    assert c["state"] == "queued"
    s.revise(a["id"], time.time() + 3 * 3600)              # a will take longer
    assert s.get(c["id"])["state"] == "granted"

def test_priority_orders_own_project_only():
    s = store()
    a = s.create(H, ["mineru"], 600)
    lo = s.create(H, ["mineru"], 600)
    hi = s.create(H, ["mineru"], 600, priority=5)
    s.end(a["id"])
    assert s.get(hi["id"])["state"] == "granted" and s.get(lo["id"])["state"] == "queued"

def test_project_levels():
    s = store()
    run = s.create(H, ["mineru"], 600)
    q = {}
    q["low"] = s.create({"repo": "x"}, ["mineru"], 600, priority=99)
    q["medium"] = s.create({"repo": "gamma"}, ["mineru"], 600)
    q["filler"] = s.create({"repo": "beta"}, ["mineru"], 600, priority=-10)
    q["high"] = s.create({"project": "r1", "cwd": "/srv/alpha-review/x"}, ["mineru"], 600)      # older client, alias
    q["own"] = s.create({"repo": "beta"}, ["mineru"], 600)
    p = starts(s); order = sorted(q, key=lambda k: p[q[k]["id"]])
    assert order.index("own") < order.index("filler") and order[-2:] == ["medium", "low"], order
    assert {l["id"]: l for l in s.state()["leases"]}[q["high"]["id"]]["level"] == "high"

def test_leases_survive_broker_downtime():
    s = store()
    a = s.create(H, ["gpu.a2000#2"], 600, heartbeat=True); m = s.create(H, ["cpu:2"], 600)
    s.db.execute("update leases set last_hb=last_hb-9000, est_end=est_end-9000")      # broker was down for hours
    assert len(s.bookings()["bookings"]) == 2
    s.started -= 400
    s.schedule(force=True)
    assert s.bookings()["bookings"] == []

def test_expiry():
    s = store(); s.started = 0
    a = s.create(H, ["gpu.a2000#2"], 600, heartbeat=True)
    s.db.execute("update leases set last_hb=last_hb-1000 where id=?", (a["id"],))
    s.schedule()
    assert s.get(a["id"])["state"] == "expired"

def test_single_card_models():
    s = store()
    assert s.create(H, ["gpu.3090#1"], 3600)["state"] == "granted"
    a = s.create(H, ["llm=c2.gemma-26b"], 600)                              # GPU 0 only
    assert a["state"] == "granted"
    assert s.create(H, ["llm=c2.gemma-26b"], 600)["state"] == "granted"     # same model shares
    assert s.create(H, ["llm=c2.gemma-e4b"], 600)["state"] == "queued"      # same card, other model
    assert s.create(H, ["llm=c0.gemma-26b"], 600)["state"] == "queued"      # GPU 1 is taken

def test_cards_independent_wholebox_needs_both():
    s = store()
    assert s.create(H, ["llm=c0.gemma-26b"], 600)["state"] == "granted"
    assert s.create(H, ["llm=c2.gemma-e4b"], 600)["state"] == "granted"
    assert s.create(H, ["llm=gpt-oss-120b"], 600)["state"] == "queued"

def test_llm_respects_vram_lease():
    s = store()
    assert s.create(H, ["gpu.3090#0:10GB"], 600)["state"] == "granted"
    assert s.create(H, ["llm=c2.gemma-26b"], 600)["state"] == "queued"

def test_tei_coexists_with_vram_share():
    for order in (["tei", "gpu.a2000#3:2GB"], ["gpu.a2000#3:2GB", "tei"]):
        s = store()
        assert all(s.create(H, [c], 600)["state"] == "granted" for c in order)
        assert s.create(H, ["gpu.a2000#3"], 600)["state"] == "queued"

def plain(paused=None, ids=("c0.a", "c2.a", "c0.b", "c2.b", "c0.only", "big")):
    s = store(paused); s.res.live_ids = lambda: set(ids)
    s.res.services["llm"].pop("placement", None)     # tests gq-picked card mode
    return s

def models(s, l):
    return s.view(s.get(l["id"]))["models"]

def test_plain_model_takes_free_card():
    s = plain()
    s.create(H, ["llm=c0.b"], 3600)
    a = s.create(H, ["llm=a"], 600)
    assert models(s, a) == ["c2.a"]
    assert s.view(s.get(a["id"]))["resolved"] == ["llm=c2.a"]
    q = s.create(H, ["llm=only"], 600)                     # exists on c0 only
    assert q["state"] == "queued"
    assert models(s, s.create(H, ["llm=a"], 600)) == ["c2.a"]     # joins the same model

def test_plain_model_waits_for_first_card():
    s = plain()
    s.create(H, ["llm=c0.b"], 3600); y = s.create(H, ["gpu.3090#0"], 600)
    q = s.create(H, ["llm=a"], 600)
    assert q["state"] == "queued"
    p = [l for l in s.state()["leases"] if l["id"] == q["id"]][0]["predicted_start"]
    assert 590 < p - time.time() < 610
    s.end(y["id"])
    assert models(s, q) == ["c2.a"]

def test_plain_model_rank():
    s = plain(); s.rank = lambda m, d: {1: 3, 0: 2}[d]
    assert models(s, s.create(H, ["llm=a"], 600)) == ["c2.a"]
    s = plain(); s.rank = lambda m, d: {1: 0, 0: 1}[d]
    assert models(s, s.create(H, ["llm=a"], 600)) == ["c0.a"]

def test_selector_name_is_not_whole_box():
    s = plain(ids=("a", "c0.a", "c2.a", "big"))       # llama-swap lists the plain name as a selector
    assert models(s, s.create(H, ["llm=a"], 600)) == ["c0.a"]
    assert s.create(H, ["gpu.3090#0"], 600)["state"] == "granted"
    s = plain(ids=("a", "c0.a", "c2.a", "big"))
    assert models(s, s.create(H, ["llm=big"], 600)) == ["big"]
    assert s.create(H, ["gpu.3090#0"], 600)["state"] == "queued"

def test_two_plain_models_get_two_cards():
    s = plain()
    l = s.create(H, ["llm=a", "cpu:2", "llm=b"], 600)
    assert sorted(m[:2] for m in models(s, l)) == ["c0", "c2"] and [m[3:] for m in models(s, l)] == ["a", "b"]
    s = plain()
    assert models(s, s.create(H, ["llm=b", "llm=only"], 600)) == ["c2.b", "c0.only"]
    s = plain(ids=("c0.a", "c2.a", "c0.b", "c2.b", "c0.c", "c2.c"))
    try:
        s.create(H, ["llm=a", "llm=b", "llm=c"], 60); assert False
    except ClaimError:
        pass

def test_plain_model_does_not_delay_two_gpu_job():
    s = plain()
    s.create(H, ["llm=c0.b"], 3600)
    assert s.create(H, ["gpu.3090:2"], 600)["state"] == "queued"
    assert s.create(H, ["llm=a"], 7200)["state"] == "queued"
    assert models(s, s.create(H, ["llm=a"], 600)) == ["c2.a"]

def test_plain_model_skips_paused_card():
    s = plain(); s.res.pools["gpu.3090"]["paused"] = {"0": "hot"}
    assert models(s, s.create(H, ["llm=a"], 600)) == ["c0.a"]

def test_comfyui_only_blocks_c2():
    s = store()
    assert s.create(H, ["comfyui"], 600)["state"] == "granted"
    assert s.create(H, ["llm=c0.gemma-26b"], 600)["state"] == "granted"
    assert s.create(H, ["llm=c2.gemma-26b"], 600)["state"] == "queued"

def test_comfyui_excludes_llm():
    s = store()
    assert s.create(H, ["llm=qwen"], 600)["state"] == "granted"
    assert s.create(H, ["comfyui"], 600)["state"] == "queued"

def test_paused_card():
    s = store({"3": "hot"})
    for c in ["gpu.a2000#3", "gpu.a2000#3:2GB", "gpu.a2000:3"]:
        try:
            s.create(H, [c], 60); assert False, c
        except ClaimError:
            pass
    assert s.create(H, ["tei"], 60)["state"] == "granted"
    a = s.create(H, ["gpu.a2000:2"], 60)
    assert a["state"] == "granted" and '"dev": 3' not in a["granted_claims"]

def test_load_times():
    s = store()
    s.res.load_times = {"seed": {"a": 40, "b": 9}, "override": {"m": 35}}
    for m, x in [("a", 20), ("a", 90), ("a", 30), ("m", 2)]:
        s.add_load(m, x)
    t = s.load_times()
    assert (t["a"]["typical_s"], t["a"]["slowest_s"], t["a"]["n"]) == (30, 90, 3)
    assert t["b"]["typical_s"] == 9 and t["m"]["typical_s"] == 35

def test_any_card_leaves_the_one_others_wait_for():
    s = store()
    a = s.create(H, ["gpu.3090#0", "cpu:20"], 60)
    b = s.create(H, ["gpu.3090#0", "cpu:20"], 3600)      # waits for GPU 0
    s.create(H, ["cpu:20"], 7200, priority=5); s.end(a["id"])          # cpu now busy, GPU 0 free but awaited
    assert s.get(b["id"])["state"] == "queued"
    c = s.create(H, ["gpu.3090:1"], 99999)
    assert '"dev": 1' in c["granted_claims"]

def starts(s):
    return {l["id"]: l.get("predicted_start") for l in s.state()["leases"]}

def test_small_jobs_cannot_starve_a_wide_one():
    s = store()
    a = s.create(H, ["cpu:8"], 3600); b = s.create(H, ["cpu:16"], 600)
    small = [s.create(H, ["cpu:4"], 36000)["state"] for _ in range(3)]
    assert small == ["granted", "queued", "queued"]        # one fits beside the cpu:16, more would block it
    s.end(a["id"]); assert s.get(b["id"])["state"] == "granted"

def test_overdue_holder_leaves_a_gap():
    s = store()
    a = s.create(H, ["llm=c0.x"], 3600)
    s.db.execute("update leases set granted_at=granted_at-7200, est_end=est_end-3660")
    b = s.create(H, ["gpu.3090:2"], 3600)
    assert s.create(H, ["llm=c2.x"], 600)["state"] == "granted"      # assumed to need 30 more min
    assert s.create(H, ["llm=c2.x"], 7200)["state"] == "queued"
    v = {l["id"]: l for l in s.state()["leases"]}
    assert v[a["id"]]["late"] and v[a["id"]]["blocking"] == []       # two cards are held, so no single culprit

def test_finish_by_and_late():
    s = store()
    a = s.create(H, ["llm=c0.x"], 3600)
    b = s.create({"project": "wide"}, ["gpu.3090:2"], 3600)
    c = s.create(H, ["llm=c2.x"], 1200)
    assert abs(c["finish_by"] - time.time() - 3600) < 5 and a["finish_by"] is None
    assert not s.late_view(c["id"])["late"]
    s.revise(c["id"], time.time() + 9000)
    assert s.late_view(c["id"])["late"]
    s.end(a["id"])
    assert s.late_view(c["id"])["blocking"] == ["wide"]

def test_waiting_jobs_get_successive_slots():
    s = store()
    s.create(H, ["gpu.a2000#4"], 3600)
    q = [s.create(H, ["gpu.a2000#4"], 3600) for _ in range(2)]
    p = starts(s); now = time.time()
    assert [round((p[x["id"]] - now) / 60) for x in q] == [60, 120]

def test_projects_take_turns():
    s = store()
    two = ["gpu.3090:2"]
    run = s.create({"repo": "A"}, two, 600)
    flood = [s.create({"repo": "A"}, two, 600) for _ in range(3)]
    b = [s.create({"repo": "B"}, two, 600) for _ in range(2)]
    name = {x["id"]: n for x, n in zip(flood + b, ["a1", "a2", "a3", "b1", "b2"])}
    got = []
    s.end(run["id"])
    while len(got) < 5:
        cur = [l["id"] for l in s.state()["leases"] if l["state"] == "granted"][0]
        got.append(name[cur])
        s.db.execute("update leases set created=created-600, granted_at=granted_at-600, est_end=est_end-600, ended_at=ended_at-600")
        s.end(cur)                    # ran for 10 min
    assert got in (["a1", "b1", "a2", "b2", "a3"], ["b1", "a1", "b2", "a2", "a3"]), got

def test_long_wait_beats_turns():
    s = store()
    two = ["gpu.3090:2"]
    run = s.create({"repo": "A"}, two, 600)
    a = [s.create({"repo": "A"}, two, 600) for _ in range(3)]
    s.db.execute("update leases set created=created-40000 where id=?", (a[0]["id"],))
    s.create({"repo": "C"}, two, 600)
    s.end(run["id"])
    assert s.get(a[0]["id"])["state"] == "granted"

def test_small_user_goes_before_big_user():
    s = store()
    run = s.create({"repo": "big"}, ["cpu:20"], 3600)
    s.create({"repo": "big"}, ["cpu:20"], 3600)
    b = s.create({"repo": "big"}, ["cpu:20"], 3600); c = s.create({"repo": "small"}, ["cpu:20"], 60)
    p = starts(s)
    assert p[c["id"]] < p[b["id"]]

def test_any_vram_share():
    s = store({"3": "hot"})
    l = [s.create(H, ["gpu.a2000:6GB"], 600) for _ in range(5)]
    assert [x["state"] for x in l] == ["granted"] * 4 + ["queued"]
    import json
    assert sorted(json.loads(x["granted_claims"])[0]["dev"] for x in l[:4]) == [2, 2, 4, 4]
    assert [json.loads(x["granted_claims"])[0]["dev"] for x in l[:2]] == [4, 4]   # MinerU's card 2 only once 4 is full

def test_estimate_record():
    s = store()
    for _ in range(6):
        s.end(s.create(H, ["cpu:1"], 600)["id"])
    r = s.estimate_record(H, [{"t": "count", "name": "cpu", "n": 1}])
    assert r["n"] == 6 and r["median"] < 0.1 and s.estimate_record({"project": "z"}, [{"t": "count", "name": "cpu", "n": 1}]) is None

def test_pass_and_bookings():
    import hashlib, json
    s = store({"3": "hot"})
    a = s.create({"repo": "alpha-review"}, ["llm=c0.x", "tei"], 600); g = s.create(H, ["gpu.3090#0"], 600)
    v = s.create(H, ["gpu.a2000#4:6GB"], 600); q = s.create(H, ["llm=c2.y"], 600)
    b = s.bookings(); one = [x for x in b["bookings"] if x["id"] == a["id"]][0]
    assert one["pass_sha256"] == hashlib.sha256(a["pass"].encode()).hexdigest()
    assert (one["project"], one["level"], one["models"], one["services"]) == ("alpha", "high", ["c0.x"], ["tei"])
    assert {"gpu": 0, "id": g["id"], "exclusive": True} in b["direct"] and {"gpu": 4, "id": v["id"], "exclusive": False, "gb": 6.0} in b["direct"]
    assert b["next_models"] == ["c2.y"] and b["paused_gpus"] == [3] and q["id"] not in str(b)
    text = json.dumps([b, s.state(), s.history(), s.events()], default=str)
    assert a["pass"] not in text and "pass_sha256" not in json.dumps(s.state(), default=str)
    s.heartbeat(a["id"]); assert s.bookings()["version"] == b["version"]
    s.end(g["id"]); assert s.bookings()["version"] != b["version"]

def test_maintenance():
    s = store()
    a = s.create(H, ["llm=c0.x"], 600)
    s.set_maintenance(True, "redeploy")
    b = s.create(H, ["llm=c2.x"], 600); m = s.create(H, ["mineru"], 600)
    assert b["state"] == m["state"] == "queued" and s.create(H, ["gpu.3090#0"], 60)["state"] == "granted"
    v = s.state()["maintenance"]; assert v["running"] == [a["id"]] and v["held"] == 2 and v["reason"] == "redeploy"
    s.end(a["id"]); assert s.state()["maintenance"]["running"] == []
    s.set_maintenance(False)
    assert s.get(m["id"])["state"] == "granted" and s.state()["maintenance"] is None

def test_promotion():
    for hours, first in ((None, "hi"), (4, "lo")):
        s = store(); s.res.priority = {"high": ["beta"], "promote_after_h": hours}
        run = s.create(H, ["mineru"], 600)
        lo = s.create({"repo": "x"}, ["mineru"], 600); hi = s.create({"repo": "beta"}, ["mineru"], 600)
        s.db.execute("update leases set created=created-9*3600 where id=?", (lo["id"],))
        s.end(run["id"])
        assert s.get({"lo": lo, "hi": hi}[first]["id"])["state"] == "granted"

def test_external_placement_and_readback():
    import json
    s = store()
    s.res.services["llm"]["placement"] = "llamaswap"
    s.res.live_ids = lambda: {"c0.gemma", "c2.gemma", "c0.qwen", "c2.qwen"}
    live = {}
    s.placed = lambda m, opts: next((o for o in opts if o in live), None)

    # Pinned claim still returns its exact pinned id
    pin = s.create(H, ["llm=c0.qwen"], 600)
    vpin = s.view(s.get(pin["id"]))
    assert pin["state"] == "granted" and vpin["models"] == ["c0.qwen"] and vpin["resolved"] == ["llm=c0.qwen"]
    s.end(pin["id"])

    a = s.create(H, ["llm=gemma"], 600)
    va = s.view(s.get(a["id"]))
    assert a["state"] == "granted"
    assert va["models"] == ["gemma"] and va["resolved"] == ["llm=gemma"]

    # Suppose gq tentatively placed gemma on c0 (GPU 1), but llama-swap actually loads c2.gemma (GPU 0).
    live["c2.gemma"] = "ready"
    d = s.create(H, ["gpu.3090:1"], 600)
    assert d["state"] == "granted"
    # Direct job MUST get GPU 1, NOT GPU 0 where llama-swap loaded c2.gemma!
    assert json.loads(d["granted_claims"])[0]["dev"] == 1
    va = s.view(s.get(a["id"]))
    assert va["models"] == ["gemma"] and va["resolved"] == ["llm=c2.gemma"]
    # A pinned direct job for GPU 0 must queue.
    d0 = s.create(H, ["gpu.3090#0"], 600)
    assert d0["state"] == "queued"
    s.end(d["id"]); s.end(d0["id"])

    # Two different plain models: B granted while A is confirmed on c2 (GPU 0) -> B tentatively on c0 (GPU 1).
    # Now reset and test unconfirmed collision re-homing:
    s.end(a["id"]); live.clear()
    a2 = s.create(H, ["llm=gemma"], 600)
    b2 = s.create(H, ["llm=qwen"], 600)
    assert a2["state"] == b2["state"] == "granted"
    # Force llama-swap to place gemma on whichever card b2 tentatively picked!
    b2_key = json.loads(s.get(b2["id"])["granted_claims"])[0]["key"]
    live[b2_key.replace("qwen", "gemma")] = "ready"
    c3 = s.create(H, ["gpu.3090:1"], 600)
    # Both 3090s are still booked (a2 confirmed, b2 re-homed to the other card), so c3 must queue!
    assert c3["state"] == "queued"

def test_bad_claims():
    s = store()
    for c in ["gpu.3090#7", "nope:1", "llm", "cpu", "gpu.a2000:40GB", "cpu:999"]:
        try:
            s.create(H, [c], 60); assert False, c
        except ClaimError:
            pass

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)


def test_reclaim():
    import json as J
    s = store()
    held = [s.create({"repo": "p"}, ["gpu.a2000"], 36000) for _ in range(3)]
    q = s.create({"repo": "i"}, ["gpu.a2000:1"], 3600)
    assert q["state"] == "queued"
    for bad in (["gpu.3090:1"], ["cpu:1"]):
        try:
            s.reclaim(held[0]["id"], bad); assert False, bad
        except ClaimError:
            pass
    d = J.loads(s.get(held[0]["id"])["granted_claims"])[0]["dev"]
    s.reclaim(held[0]["id"], [f"gpu.a2000#{d}:4GB"])
    assert s.get(q["id"])["state"] == "queued"           # whole card still wanted
    s.reclaim(q["id"], ["gpu.a2000:4GB"])
    assert s.get(q["id"])["state"] == "granted" and J.loads(s.get(q["id"])["granted_claims"])[0]["dev"] == d


if __name__ == "__main__" and "test_reclaim" not in globals().get("_ran", ()):
    test_reclaim(); print("ok test_reclaim")


def test_mineru_card_is_used_last():
    import json
    s = store({"3": "hot"})
    a = s.create({"repo": "alpha"}, ["gpu.a2000:3GB"], 600)
    b = s.create({"repo": "beta"}, ["gpu.a2000:1"], 600)
    devs = [json.loads(s.get(l["id"])["granted_claims"])[0]["dev"] for l in (a, b)]
    assert devs == [4, 2], devs        # GPU 3 is paused; GPU 2 (MinerU's) only when 4 is taken


def test_mineru_takes_any_free_card():
    import json
    s = store({"3": "hot"})
    s.placed = None
    hog = s.create({"repo": "alpha"}, ["gpu.a2000#2:3GB"], 600)        # a job holds memory on GPU 2
    m = s.create({"repo": "beta"}, ["mineru"], 600)
    c = json.loads(s.get(m["id"])["granted_claims"])[0]
    assert s.get(m["id"])["state"] == "granted" and c["key"] == "a4.mineru", c
    q1 = s.create({"repo": "gamma"}, ["mineru"], 600)
    q2 = s.create({"repo": "gamma"}, ["comfyui.a2000"], 600)
    assert q1["state"] == "queued" and q2["state"] == "queued"     # one copy at a time; no ComfyUI beside MinerU on GPU 4
    for l in (q1, q2, hog, m):
        s.end(l["id"])
    m2 = s.create({"repo": "beta"}, ["mineru"], 600)
    assert json.loads(s.get(m2["id"])["granted_claims"])[0]["key"] == "a2.mineru"    # GPU 2 first when free
