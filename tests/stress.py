"""Hammer a broker from many threads; every request must get a valid answer. Usage: stress.py URL"""
import json, sys, threading, urllib.request
U = sys.argv[1]; bad = []; n = [0]
def call(m, p, b=None):
    r = urllib.request.Request(U + p, method=m, data=json.dumps(b).encode() if b is not None else None)
    n[0] += 1
    return json.load(urllib.request.urlopen(r, timeout=30))
def work(k):
    for _ in range(40):
        try:
            i = call("POST", "/leases", {"holder": {"project": "stress"}, "claims": ["cpu:1"], "est": "5m", "heartbeat": True})["id"]
            for _ in range(3):
                assert call("POST", f"/leases/{i}/heartbeat")["id"] == i
                assert call("GET", f"/leases/{i}")["id"] == i
            call("GET", "/history?limit=15"); call("GET", "/usage/cloud"); call("DELETE", f"/leases/{i}")
        except Exception as e: bad.append(repr(e)[:90])
ts = [threading.Thread(target=work, args=(k,)) for k in range(16)]
[t.start() for t in ts]; [t.join() for t in ts]
print(f"{n[0]} requests, {len(bad)} failed", set(bad)); sys.exit(bool(bad))
