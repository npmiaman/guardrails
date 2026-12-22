#!/bin/sh
# Download the model files into weights/ (about 500 MB) and check they are the ones we tested.
set -e
cd "$(dirname "$0")"
mkdir -p weights/plate_det weights/plate_ocr
# macOS has shasum, most Linux images only sha256sum, Git Bash has both
if command -v sha256sum >/dev/null; then check() { sha256sum -c -; }; else check() { shasum -a 256 -c -; }; fi
get() {
  if ! echo "$2  weights/$1" | check >/dev/null 2>&1; then
    curl -fL --retry 3 -o "weights/$1" "$3"
    echo "$2  weights/$1" | check
  fi
}
get osnet_ain_msmt17.pth \
  8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f \
  https://huggingface.co/kaiyangzhou/osnet/resolve/main/osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth
get vehicle_reid.onnx \
  1e8b7ec49712559f6fb9496fd09aaede0607f83936db2c781a98e5f6e6dd630c \
  https://huggingface.co/occurra/vehicle_reid_siglip2_naflex_512d/resolve/main/vehicle_reid_siglip2_naflex_512d.onnx
get yolo11s.pt \
  85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5 \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt
get plate_det/yolo-v9-t-640-license-plates-end2end.onnx \
  c3c1026ca7d0585dd88084d68182dd897113712fa734ae1557ca70174440c076 \
  https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-640-license-plates-end2end.onnx
get plate_ocr/cct_s_v2_global.onnx \
  384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b \
  https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_s_v2_global.onnx
get plate_ocr/cct_s_v2_global_plate_config.yaml \
  0335c74a305173bb6f393efed0fde03cadeaa0b649ed8e19f431016d8232d0a6 \
  https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_s_v2_global_plate_config.yaml
# Names Indian vehicle types, for cameras with "vehicle_types" (AIM@IISc, UVH-26, Apache-2.0)
get uvh26_yolo11s.pt \
  12dbeb8f6fa207d19446fa652fc4313359fbec267027c8c01641004dcf1d0150 \
  https://huggingface.co/iisc-aim/UVH-26/resolve/main/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt
# The person and vehicle type models are published as Python pickles. Keep only their tensors.
py=.venv/bin/python; [ -x "$py" ] || py=.venv/Scripts/python.exe    # Windows
[ -f weights/osnet_ain_msmt17_safe.pt ] || "$py" eval/convert_osnet.py
[ -f weights/uvh26_yolo11s_safe.pt ] || "$py" eval/convert_uvh26.py
