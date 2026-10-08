#!/usr/bin/env bash
# One-time Jetson Orin NX setup for SkyVision (JetPack 6.x / Ubuntu 22.04).
# Review before running; it changes kernel boot parameters.
set -euo pipefail

echo "== System packages"
sudo apt-get update
sudo apt-get install -y python3-pip python3-venv git htop \
  ros-humble-ros-base ros-humble-mavros ros-humble-mavros-extras || \
  echo "Install ROS 2 Humble first: https://docs.ros.org/en/humble/Installation.html"

echo "== Python environment (system site packages give access to JetPack's TensorRT)"
python3 -m venv --system-site-packages ~/skyvision-venv
source ~/skyvision-venv/bin/activate
pip install --upgrade pip
pip install -e ".[runtime]"
echo "Install the JetPack PyTorch wheel matching your JetPack version from NVIDIA's Jetson index."

echo "== Real-time isolation: reserve CPU cores 4,5 for MPC + safety monitor"
if ! grep -q "isolcpus" /boot/extlinux/extlinux.conf; then
  sudo sed -i 's/\(APPEND .*\)$/\1 isolcpus=4,5 nohz_full=4,5 rcu_nocbs=4,5/' /boot/extlinux/extlinux.conf
  echo "  kernel args updated; reboot required"
fi

echo "== Isaac ROS (cuVSLAM, nvblox, ESS) runs in NVIDIA's dev container; see"
echo "   https://nvidia-isaac-ros.github.io/getting_started/ for the matching release."

echo "== udev: stable names for cameras"
sudo tee /etc/udev/rules.d/99-skyvision.rules >/dev/null <<'EOF'
# FLIR Boson (USB): /dev/boson
SUBSYSTEM=="video4linux", ATTRS{idVendor}=="09cb", ATTRS{idProduct}=="4007", SYMLINK+="boson", MODE="0666"
EOF
sudo udevadm control --reload-rules

echo "Done. Next: ./deploy/build_engines.sh models engines"
