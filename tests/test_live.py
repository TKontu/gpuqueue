import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from gpuqueue.core import ClaimError
from test_core import store

SVC = {"repo": "kiosk", "service": "kiosk-worker"}


def busy(s):
    """Both 3090s taken for an hour, then a high-level job waiting for one."""
    for _ in range(2):
        s.create({"repo": "x"}, ["gpu.3090:1"], 3600)
    return s.create({"repo": "alpha"}, ["gpu.3090:1"], 3600)


def first(s):
    s.schedule(force=True)
    q = [l for l in s.state()["leases"] if l["state"] == "queued"]
    return min(q, key=lambda l: l["queue_pos"])


def test_live_goes_first_and_only_for_listed_services():
    s = store(); busy(s)
    agent = s.create({"repo": "kiosk"}, ["gpu.3090:1"], 600)          # no "service": an agent's job
    other = s.create({"repo": "kiosk_2", "service": "x"}, ["gpu.3090:1"], 600)
    assert first(s)["holder"]["repo"] == "alpha"
    live = s.create(SVC, ["gpu.3090:1"], 600)
    f = first(s)
    assert f["id"] == live["id"] and f["level"] == "live", f
    assert {l["id"]: l["level"] for l in s.state()["leases"]}[agent["id"]] == "low"
    assert {l["id"]: l["level"] for l in s.state()["leases"]}[other["id"]] == "low"


def test_live_never_interrupts_and_estimate_is_capped():
    s = store(); busy(s)
    l = s.create(SVC, ["gpu.3090:1"], 600)
    assert l["state"] == "queued"
    try:
        s.create(SVC, ["gpu.3090:1"], 3600); assert False
    except ClaimError as e:
        assert "at most 15 min" in str(e)


def test_limits_drop_a_busy_service_to_its_normal_level():
    s = store()
    a = s.create(SVC, ["gpu.a2000:1"], 600)
    assert a["state"] == "granted"                       # one card in use by the service now
    busy(s)
    b = s.create(SVC, ["gpu.3090:1"], 600)
    lv = {l["id"]: l["level"] for l in s.state()["leases"]}
    assert first(s)["holder"]["repo"] == "alpha" and lv[b["id"]] == "live"   # shown as its class; ordered as low
    s.end(a["id"])
    assert first(s)["id"] == b["id"]
    # card time: 31 card-minutes in the last hour is over the 30 allowed
    c = s.create(SVC, ["gpu.a2000:1"], 600)
    s.db.execute("update leases set granted_at=granted_at-1860 where id=?", (c["id"],)); s.end(c["id"])
    s.db.execute("update leases set ended_at=? where id=?", (time.time(), c["id"]))
    assert first(s)["holder"]["repo"] == "alpha"


def test_max_wait():
    s = store(); busy(s)
    l = s.create({**SVC, "max_wait": 30}, ["gpu.3090:1"], 600)
    s.db.execute("update leases set created=created-31 where id=?", (l["id"],))
    s.schedule(force=True)
    g = s.get(l["id"]); assert g["state"] == "cancelled" and g["end_reason"] == "max_wait"
    try:
        s.create({**SVC, "max_wait": "soon"}, ["gpu.3090:1"], 600); assert False
    except ClaimError:
        pass


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
