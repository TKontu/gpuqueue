#!/usr/bin/env python3
"""A fake gpuqueue broker for a service's own tests. Standard library only: copy this one file.

It serves the lease endpoints of docs/SERVICES.md with the same field names, but nothing real behind them.
Tests steer it through /_fake/* (never present on the real broker):

  POST /_fake/mode      {"grant": "now" | "never" | "manual"}   default "now"
  POST /_fake/grant/ID  grant a queued lease          POST /_fake/expire/ID   end it as expired
  POST /_fake/down      {"down": true}: every lease call answers 503, as when the broker is unreachable
  GET  /_fake/leases    every lease, with its heartbeats and the pass it was given

Run: python3 gq_fake.py --port 8899     (or start FakeBroker(port).start() inside a test)
"""
import argparse
import json
import secrets
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

MAX_EST_LIVE = 900


def duration(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    s, total, num = str(v).strip().lower(), 0.0, ""
    for ch in s:
        if ch.isdigit() or ch == ".":
            num += ch
        elif ch in "smh" and num:
            total, num = total + float(num) * {"s": 1, "m": 60, "h": 3600}[ch], ""
        else:
            raise ValueError(f"bad duration {v!r}")
    return total + (float(num) * 60 if num else 0)


class FakeBroker:
    def __init__(self, port=0, host="127.0.0.1"):
        self.leases, self.mode, self.down, self.cond = {}, "now", False, threading.Condition()
        broker = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def body(self):
                n = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(n) or b"{}") if n else {}

            def route(self, method):
                u = urlparse(self.path)
                parts, q = [p for p in u.path.split("/") if p], {k: v[0] for k, v in parse_qs(u.query).items()}
                try:
                    code, out = broker.handle(method, parts, q, self.body() if method in ("POST", "PATCH") else {})
                except (ValueError, TypeError, KeyError) as e:
                    code, out = 400, {"error": str(e)}
                self.send(code, out)

            def do_GET(self):
                self.route("GET")

            def do_POST(self):
                self.route("POST")

            def do_PATCH(self):
                self.route("PATCH")

            def do_DELETE(self):
                self.route("DELETE")

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.url = f"http://{host}:{self.server.server_address[1]}"

    def start(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def stop(self):
        self.server.shutdown()

    def view(self, l):
        v = {k: x for k, x in l.items() if not k.startswith("_")}
        v["overdue"] = l["state"] == "granted" and time.time() > l["est_end"]
        return v

    def grant(self, l):
        now = time.time()
        l.update(state="granted", granted_at=now, est_end=now + l["duration"],
                 models=[c.split("=", 1)[1] for c in l["claims"] if c.startswith("llm=")], resolved=list(l["claims"]))
        self.cond.notify_all()

    def handle(self, method, parts, q, b):
        with self.cond:
            if parts[:1] == ["_fake"]:
                if parts[1:2] == ["leases"]:
                    return 200, list(self.leases.values())
                if parts[1:2] == ["mode"]:
                    self.mode = b["grant"]
                elif parts[1:2] == ["down"]:
                    self.down = bool(b.get("down", True))
                elif parts[1:2] in (["grant"], ["expire"]):
                    l = self.leases[parts[2]]
                    self.grant(l) if parts[1] == "grant" else l.update(state="expired", end_reason="no heartbeat")
                    self.cond.notify_all()
                return 200, {"ok": True}
            if self.down:
                return 503, {"error": "fake broker is down"}
            if parts == ["healthz"]:
                return 200, {"ok": True}
            if parts[:1] != ["leases"]:
                return 404, {"error": "not in the fake"}
            if method == "POST" and len(parts) == 1:
                est, claims, holder = duration(b.get("est", 0)), b.get("claims") or [], b.get("holder") or {}
                if est <= 0 or not claims or not all(isinstance(c, str) for c in claims):
                    return 400, {"error": "give claims (list of strings) and a positive est"}
                if holder.get("service") and est > MAX_EST_LIVE:
                    return 400, {"error": "a live lease is estimated at most 15 min; book a smaller batch, or extend while it runs"}
                now, secret = time.time(), "gqp_" + secrets.token_urlsafe(32)
                l = {"id": uuid.uuid4().hex[:10], "state": "queued", "holder": holder, "claims": claims, "duration": est,
                     "created": now, "granted_at": None, "est_end": None, "models": [], "level": "live" if holder.get("service") else "low",
                     "max_wait": b.get("max_wait"), "end_reason": None, "resolved": list(claims), "_heartbeats": 0, "_pass": secret}
                self.leases[l["id"]] = l
                if self.mode == "now":
                    self.grant(l)
                return 201, {**self.view(l), "pass": secret}
            l = self.leases.get(parts[1]) if len(parts) > 1 else None
            if not l:
                return 404, {"error": "no such lease"}
            if l["state"] == "queued" and l["max_wait"] and time.time() - l["created"] > l["max_wait"]:
                l.update(state="cancelled", end_reason="max_wait")
            if method == "GET" and parts[2:] == ["wait"]:
                end = time.time() + min(float(q.get("timeout", 30)), 120)
                l["_heartbeats"] += 1
                while l["state"] == "queued" and time.time() < end:
                    self.cond.wait(end - time.time())
                return 200, self.view(l)
            if method == "GET":
                return 200, self.view(l)
            if method == "POST" and parts[2:] == ["heartbeat"]:
                if l["state"] not in ("queued", "granted"):
                    return 400, {"error": "lease is not active"}
                l["_heartbeats"] += 1
                return 200, self.view(l)
            if method == "PATCH":
                if l["state"] not in ("queued", "granted"):
                    return 400, {"error": "lease is not active"}
                base = l["est_end"] or time.time() + l["duration"]
                if "extend" in b:
                    base += duration(b["extend"])
                elif "est_remaining" in b:
                    base = time.time() + duration(b["est_remaining"])
                else:
                    return 400, {"error": "give est_remaining or extend"}
                l.update(est_end=base) if l["state"] == "granted" else l.update(duration=base - time.time())
                return 200, self.view(l)
            if method == "DELETE":
                if l["state"] in ("queued", "granted"):
                    l.update(state="cancelled" if l["state"] == "queued" else "released", end_reason=q.get("reason", ""))
                return 200, self.view(l)
            return 404, {"error": "not in the fake"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    f = FakeBroker(a.port, a.host)
    print("gq fake broker on", f.url, flush=True)
    f.server.serve_forever()
