# syntax=docker/dockerfile:1
# Burun 3D: tek imaj, tek port. Kurum içi (on-premise) kurulum, internetsiz çalışır. Ayrıntı: docs/docker.md
#
#   docker compose up -d --build                  # CPU (varsayılan) → http://localhost:8000
#   make docker-build [TORCH=cu128] [YOLO=1]      # yalnız imaj
#   make docker-save                              # yeni makineye taşımak için dist/burun3d-<mimari>.tar.gz
#
# Derleme argümanları:
#   TORCH_VARIANT  cpu (varsayılan) | cu126 | cu128 | ... (download.pytorch.org/whl/<değer>) | lock (uv.lock'taki PyPI torch'u)
#   WITH_YOLO      0 (varsayılan) | 1: Ultralytics + assets/weights/{best_seg,best_pose}.pt. AGPL-3.0, ✖ ticari değil.
#   REQUIRE_FLAME  0 (varsayılan) | 1: assets/flame/ altında FLAME yoksa derleme durur.
#
# FLAME 2023 Open derlemede assets/flame/ altındaysa imaja girer ve önbellekleri derlemede üretilir.
# Böyle bir imaj herkese açık bir registry'ye konmaz (docs/docker.md, "Lisans").

ARG PYTHON_VERSION=3.11
ARG NODE_VERSION=24

# ---------- 1) Arayüz: statik dosyalar. Mimariden bağımsız olduğu için derleyen makinenin mimarisinde koşar. ----------
FROM --platform=$BUILDPLATFORM node:${NODE_VERSION}-bookworm-slim AS frontend
WORKDIR /src/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY shared/ /src/shared/
COPY frontend/ ./
# VITE_API_BASE boş: API aynı kökenden (/api) sunulur
RUN npm run build

# ---------- 2) MediaPipe modelleri (Apache-2.0). Bağlamda varsa yeniden indirilmez. ----------
FROM --platform=$BUILDPLATFORM debian:bookworm-slim AS models
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY scripts/download_models.sh scripts/
COPY assets/mediapipe/ assets/mediapipe/
RUN bash scripts/download_models.sh

# ---------- 3) Çalışma imajı: FastAPI + 3D akış + derlenmiş arayüz ----------
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

ARG TORCH_VARIANT=cpu
ARG WITH_YOLO=0
ARG REQUIRE_FLAME=0

LABEL org.opencontainers.image.title="Burun 3D" \
      org.opencontainers.image.description="Fotoğraftan kişiye özgü 3D burun simülasyonu (kurum içi kurulum)" \
      org.opencontainers.image.source="https://github.com/erenkendir722/3d-model-hackathon"

# OpenCV, Open3D ve MediaPipe'ın sistem kütüphaneleri: libGL, glib, OpenMP; libEGL (Open3D, MediaPipe),
# libGLESv2 (MediaPipe görev kütüphanesi, model yüklenirken açılır), libgfortran (Open3D).
# Biri eksikse derleme sonundaki denetim (scripts/docker_smoke.py) derlemeyi durdurur.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 libegl1 libgles2 libgfortran5 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 burun

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Python bağımlılıkları uv.lock'tan, sürümler kilitli. Yalnız torch derleme argümanına göre seçilir:
# PyPI'deki Linux torch'u CUDA kütüphanelerini de çeker (birkaç GB). CPU imajı bu yüzden CPU dizininden kurulur.
WORKDIR /app/backend
COPY backend/pyproject.toml backend/uv.lock ./
RUN --mount=from=ghcr.io/astral-sh/uv:0.13.1,source=/uv,target=/usr/local/bin/uv <<'EOF'
set -eux
extras="--extra pipeline"
if [ "$WITH_YOLO" = 1 ]; then extras="$extras --extra ml"; fi
uv export --frozen --no-dev $extras --no-hashes --no-annotate --no-emit-project -o /tmp/req-all.txt
torch_ver=$(sed -nE 's/^torch==([^ ;]+).*/\1/p' /tmp/req-all.txt | head -n1)
# ml ekstrasının opencv-python'u opencv-contrib-python'la aynı cv2'yi ezer: tek cv2 kalsın
grep -vE '^opencv-python==' /tmp/req-all.txt > /tmp/req.txt
if [ "$TORCH_VARIANT" != lock ]; then
  grep -vE '^(torch|triton|nvidia-[a-z0-9-]+|cuda-[a-z-]+)==' /tmp/req.txt > /tmp/req-notorch.txt
  mv /tmp/req-notorch.txt /tmp/req.txt
fi
uv venv "$VIRTUAL_ENV" --python /usr/local/bin/python3
# xatlas'ın linux/arm64 wheel'i yok, kaynaktan derlenir. Derleyici aynı katmanda kurulup silinir.
apt-get update
apt-get install -y --no-install-recommends build-essential cmake
uv pip install --no-deps -r /tmp/req.txt
case "$TORCH_VARIANT" in
  lock) ;;
  cpu) uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==${torch_ver}" ;;
  *)   uv pip install --index-url "https://download.pytorch.org/whl/${TORCH_VARIANT}" "torch==${torch_ver}" ;;
esac
apt-get purge -y --auto-remove build-essential cmake
rm -rf /var/lib/apt/lists/* /tmp/req*.txt
EOF

WORKDIR /app
COPY --chown=burun:burun assets/flame/ assets/flame/
COPY --chown=burun:burun assets/precomputed/ assets/precomputed/
COPY --chown=burun:burun assets/weights/README.md assets/weights/
COPY --from=models --chown=burun:burun /src/assets/mediapipe/ assets/mediapipe/
# YOLO ağırlıkları yalnız WITH_YOLO=1 ise imaja girer (AGPL-3.0 türevi)
RUN --mount=type=bind,source=assets/weights,target=/ctx/weights <<'EOF'
set -eu
if [ "$WITH_YOLO" = 1 ]; then
  for f in /ctx/weights/best_seg.pt /ctx/weights/best_pose.pt; do
    if [ -f "$f" ]; then install -o burun -g burun -m 0644 "$f" assets/weights/; fi
  done
fi
EOF
COPY THIRD_PARTY_LICENSES.md ./
COPY shared/ shared/
COPY scripts/docker_smoke.py scripts/
COPY backend/app/ backend/app/
COPY --from=frontend /src/frontend/dist/ frontend/dist/

RUN install -d -o burun -g burun /data
USER burun

# Öz denetim + ısınma: paketler içe aktarılıyor mu, modeller yükleniyor mu? FLAME varsa önbellekleri üretilir.
# Bir şey eksikse derleme durur: akış sessizce yer tutucu kafaya düşmesin.
RUN python scripts/docker_smoke.py --build $( [ "$REQUIRE_FLAME" = 1 ] && echo --require-flame )

ENV BURUN_SERVE_FRONTEND=true \
    BURUN_DATA_DIR=/data \
    BURUN_DEVICE=auto \
    MPLCONFIGDIR=/tmp/matplotlib \
    YOLO_CONFIG_DIR=/tmp/ultralytics

WORKDIR /app/backend
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
