#!/usr/bin/env bash
# Build TensorRT engines ON the Jetson Orin NX (JetPack 6.x, TensorRT 10).
# Engines are tied to the exact TensorRT version: rebuild after every JetPack update.
#
#   ./deploy/build_engines.sh models/ engines/
#
# Inputs expected in models/:
#   fusion.onnx            multi-spectral net   (exported by deploy/export_models.py)
#   thermal_det.onnx       YOLOv8n thermal      (exported by tools/train_thermal_detector.py)
#   thermal_det.calib      INT8 calibration cache built from a stratified calibration set
set -euo pipefail

SRC=${1:-models}
DST=${2:-engines}
TRTEXEC=/usr/src/tensorrt/bin/trtexec
mkdir -p "$DST"

echo "[1/3] Power mode: 25 W (MODE_25W on Orin NX 16GB), clocks locked for stable latency"
sudo nvpmodel -m 3 || echo "  set the 25 W mode id for your board (see /etc/nvpmodel.conf)"
sudo jetson_clocks || true

echo "[2/3] Fusion network: FP16 on GPU (attention/LayerNorm stay FP16)"
$TRTEXEC --onnx="$SRC/fusion.onnx" --saveEngine="$DST/fusion_fp16.engine" \
  --fp16 --memPoolSize=workspace:2048M --useCudaGraph \
  --profilingVerbosity=detailed --dumpLayerInfo --exportLayerInfo="$DST/fusion_layers.json" \
  --exportTimes="$DST/fusion_times.json"

echo "[3/3] Thermal detector: INT8 on DLA core 0 (GPU fallback allowed, then CHECK the layer report)"
CALIB_ARG=""
if [[ -f "$SRC/thermal_det.calib" ]]; then CALIB_ARG="--calib=$SRC/thermal_det.calib"; fi
$TRTEXEC --onnx="$SRC/thermal_det.onnx" --saveEngine="$DST/thermal_det_dla0_int8.engine" \
  --int8 --fp16 $CALIB_ARG --useDLACore=0 --allowGPUFallback \
  --memPoolSize=workspace:1024M --profilingVerbosity=detailed --dumpLayerInfo \
  --exportLayerInfo="$DST/thermal_layers.json"

if grep -q '"GPU"' "$DST/thermal_layers.json" 2>/dev/null; then
  echo "WARNING: some thermal-detector layers fell back to GPU; review $DST/thermal_layers.json"
fi
echo "Engines written to $DST"
