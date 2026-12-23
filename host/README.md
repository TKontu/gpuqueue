# Host setup (optional)

Not needed for the broker. These are the extras one GPU box uses: fixed power limits, a fan curve for
cards whose firmware runs them hot, and hotspot / VRAM temperatures on the dashboard. Read each script
before running it: the limits and the curve are for that box's cards. Undo commands are at the top.

`install-host.sh`: persistence mode, power limits
(3090 250 W, A2000 60 W) as a boot-time systemd unit, A2000 target temp back to 88 C, and the A2000
fan curve service (`gpufan.py` → `/opt/gpufan`, `gpufan.service`). Re-runnable.

These scripts run on the machine that has the GPUs, not where the broker runs (if those differ). Copy the
folder there, then:

    bash install-host.sh

Fan curve: edit `CURVE` in `/opt/gpufan/gpufan.py` (keep `gpufan.py` here in sync), then
`sudo systemctl restart gpufan`. Undo commands are at the top of the script.

## Hotspot and VRAM temperatures
`install-gputemps.sh` installs `gputemps` (github.com/ThomasBaruzier/gddr6-core-junction-vram-temps, pinned at 58d5baa)
and a service that sends its readings to the dashboard every 5 s. Build it first; nvml.h is unpacked locally because
the NVIDIA packages are held (keep the hold):

    git clone https://github.com/ThomasBaruzier/gddr6-core-junction-vram-temps ~/gputemps && cd ~/gputemps
    git checkout 58d5baa4d97f3c7ef7b2440c1c230ac5eaa39d3b
    apt-get download libnvidia-ml-dev && dpkg -x libnvidia-ml-dev_*.deb nvml
    ln -sf "$(ldconfig -p | awk '/libnvidia-ml.so.1 .*x86-64/{print $NF; exit}')" nvml/libnvidia-ml.so
    make NVML_HEADER="$PWD/nvml/usr/include/nvml.h" LDFLAGS="-L$PWD/nvml"
