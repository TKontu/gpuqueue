#!/usr/bin/env python3
"""Send hotspot and VRAM temperatures (gputemps, needs root) to the gpuqueue dashboard."""
import json
import os
import subprocess
import sys
import urllib.request

URL = os.environ.get("GQ_URL", "http://127.0.0.1:8800").rstrip("/") + "/gputemps"
CMD = [os.environ.get("GPUTEMPS", "/usr/local/bin/gputemps"), "--json", "--refresh-ms", "5000"]

p = subprocess.Popen(CMD, stdout=subprocess.PIPE, text=True)
down = None
for line in p.stdout:
    try:
        gpus = json.loads(line)["gpus"]
        req = urllib.request.Request(URL, data=json.dumps({"gpus": gpus}).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=4).read()
        err = None
    except Exception as e:  # noqa: BLE001  dashboard down: keep reading, log only changes
        err = str(e)
    if err != down or down is None and err is None and not globals().get("said"):
        print(f"cannot send: {err}" if err else f"sending to {URL}", flush=True)
        said, down = True, err
sys.exit(f"gputemps stopped (exit {p.wait()})")     # systemd restarts us
