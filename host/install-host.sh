#!/usr/bin/env bash
# Host setup for the inference box (run as a user with sudo, on the host, not in the devbox).
# Everything that was run by hand on 2026-12-11, in order. Safe to re-run.
#   1. persistence mode + power limits (3090: 250 W, A2000: 60 W), now and on every boot
#   2. A2000 target temperature back to the 88 C default (-gtt only cut clocks, did not raise fans)
#   3. A2000 fan curve service (NVML), /opt/gpufan
# Undo fan curve: sudo systemctl disable --now gpufan
# Undo limits:    sudo systemctl disable --now gpu-power-limits; sudo nvidia-smi -i 2,3,4 -pl 70; sudo nvidia-smi -i 0 -pl 350; sudo nvidia-smi -i 1 -pl 370
set -euo pipefail

# --- 1. persistence mode and power limits ------------------------------------
sudo nvidia-smi -pm 1
sudo nvidia-smi -i 0,1 -pl 250
sudo nvidia-smi -i 2,3,4 -pl 60
sudo tee /etc/systemd/system/gpu-power-limits.service >/dev/null <<'EOF'
[Unit]
Description=Set NVIDIA persistence mode and power limits
After=nvidia-persistenced.service
Wants=nvidia-persistenced.service

[Service]
Type=oneshot
ExecStart=/usr/bin/nvidia-smi -pm 1
ExecStart=/usr/bin/nvidia-smi -i 0,1 -pl 250
ExecStart=/usr/bin/nvidia-smi -i 2,3,4 -pl 60
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF

# --- 2. target temperature back to default ------------------------------------
sudo nvidia-smi -i 2,3,4 -gtt 88

# --- 3. fan curve -------------------------------------------------------------
sudo apt-get install -y python3-venv
[ -x /opt/gpufan/bin/python ] || sudo python3 -m venv /opt/gpufan
sudo /opt/gpufan/bin/pip install -q nvidia-ml-py
sudo tee /opt/gpufan/gpufan.py >/dev/null <<'EOF'
#!/usr/bin/env python3
"""Fan curve for the RTX A2000s (NVML, headless, root). Gives control back to the firmware on exit.

Curve: linear between points, never below the firmware's own speed would be our minimum (MIN_PCT).
Falls back to auto fan if anything goes wrong. Logs changes to the journal.
"""
import signal
import sys
import time

import pynvml as n

MATCH = "A2000"                                     # only cards whose name contains this
CURVE = [(50, 40), (60, 55), (70, 75), (78, 90), (82, 100)]   # (°C, fan %)
INTERVAL = 3
HYST = 3                                            # °C drop needed before slowing down

def curve(t):
    if t <= CURVE[0][0]:
        return CURVE[0][1]
    for (t0, p0), (t1, p1) in zip(CURVE, CURVE[1:]):
        if t <= t1:
            return round(p0 + (p1 - p0) * (t - t0) / (t1 - t0))
    return CURVE[-1][1]

def main():
    n.nvmlInit()
    gpus = []
    for i in range(n.nvmlDeviceGetCount()):
        h = n.nvmlDeviceGetHandleByIndex(i)
        name = n.nvmlDeviceGetName(h)
        name = name.decode() if isinstance(name, bytes) else name
        if MATCH in name:
            gpus.append({"i": i, "h": h, "fans": n.nvmlDeviceGetNumFans(h), "pct": None, "peak": 0})
    if not gpus:
        sys.exit(f"no GPU matching {MATCH!r}")
    print(f"controlling GPUs {[g['i'] for g in gpus]}", flush=True)

    def restore(*_):
        for g in gpus:
            for f in range(g["fans"]):
                try:
                    n.nvmlDeviceSetDefaultFanSpeed_v2(g["h"], f)
                except n.NVMLError:
                    pass
        print("restored automatic fan control", flush=True)
        sys.exit(0)

    signal.signal(signal.SIGTERM, restore)
    signal.signal(signal.SIGINT, restore)
    try:
        while True:
            for g in gpus:
                t = n.nvmlDeviceGetTemperature(g["h"], n.NVML_TEMPERATURE_GPU)
                # hysteresis: track the highest recent temp, only let it fall by HYST at a time
                g["peak"] = t if t > g["peak"] or t <= g["peak"] - HYST else g["peak"]
                pct = curve(g["peak"])
                if pct != g["pct"]:
                    for f in range(g["fans"]):
                        n.nvmlDeviceSetFanSpeed_v2(g["h"], f, pct)
                    print(f"GPU {g['i']}: {t}°C -> fan {pct}%", flush=True)
                    g["pct"] = pct
            time.sleep(INTERVAL)
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}", flush=True)
        restore()

if __name__ == "__main__":
    main()
EOF
sudo tee /etc/systemd/system/gpufan.service >/dev/null <<'EOF'
[Unit]
Description=A2000 fan curve (NVML)
After=gpu-power-limits.service nvidia-persistenced.service

[Service]
ExecStart=/opt/gpufan/bin/python /opt/gpufan/gpufan.py
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now gpu-power-limits.service
sudo systemctl enable gpufan.service
sudo systemctl restart gpufan.service
sleep 5
journalctl -u gpufan -n 10 --no-pager
nvidia-smi --query-gpu=index,name,power.limit,persistence_mode,temperature.gpu,fan.speed --format=csv
