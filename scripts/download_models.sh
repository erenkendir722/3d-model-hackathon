#!/usr/bin/env bash
# MediaPipe model dosyalarını indirir (Apache-2.0). make models
# FLAME kayıt gerektirdiği için elle indirilir: assets/flame/README.md
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p assets/mediapipe

download() {
  local url=$1 out=$2
  if [ -s "$out" ]; then
    echo "✓ $out zaten var"
    return
  fi
  echo "⬇️  $out"
  curl -fL --retry 3 -o "$out.part" "$url"
  mv "$out.part" "$out"
}

download "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task" \
  assets/mediapipe/face_landmarker.task
download "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite" \
  assets/mediapipe/selfie_multiclass_256x256.tflite

echo "✅ MediaPipe modelleri hazır. FLAME için: assets/flame/README.md"
