#!/usr/bin/env bash
# Hotspot + VRAM temperatures for the gpuqueue dashboard. Run on the inference host as a user with sudo.
# Needs ~/gputemps built first (see README). Safe to re-run. Set GQ_URL to the broker's address first,
# e.g. GQ_URL=http://my-devbox:8800 bash install-gputemps.sh (default: a broker on the same machine). Undo: sudo systemctl disable --now gputemps-push
set -euo pipefail
GQ_URL="${GQ_URL:-http://127.0.0.1:8800}"
sudo install -m 0755 "$HOME/gputemps/gputemps" /usr/local/bin/gputemps
sudo install -d /opt/gputemps
sudo tee /opt/gputemps/push.py >/dev/null <<'EOF'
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
EOF
sudo tee /etc/systemd/system/gputemps-push.service >/dev/null <<'EOF'
[Unit]
Description=Send GPU hotspot and VRAM temperatures to gpuqueue
After=network-online.target nvidia-persistenced.service
Wants=network-online.target

[Service]
Environment=GQ_URL=__GQ_URL__
ExecStart=/usr/bin/python3 /opt/gputemps/push.py
Restart=always
RestartSec=15

[Install]
WantedBy=multi-user.target
EOF
sudo sed -i "s|__GQ_URL__|$GQ_URL|" /etc/systemd/system/gputemps-push.service
sudo systemctl daemon-reload
sudo systemctl enable gputemps-push.service
sudo systemctl restart gputemps-push.service
sleep 8
journalctl -u gputemps-push -n 5 --no-pager
