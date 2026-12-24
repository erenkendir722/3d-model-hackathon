# Burun 3D: ortak komutlar.  Kullanım: make <hedef>   (liste: make help)
SHELL := /bin/bash
.DEFAULT_GOAL := help
.PHONY: help setup hooks dirs setup-backend setup-pipeline setup-ml setup-frontend models
.PHONY: dev backend frontend check test-backend test-frontend build demo timing doctor eval scan sync purge
.PHONY: docker-build docker-up docker-logs docker-down docker-purge docker-save

IMAGE ?= burun3d:latest
# Python komutları backend/.venv'de koşar. Dışarıdan gelen PYTHONPATH (ör. 3090'daki ROS Humble, Python 3.10)
# venv paketlerinin önüne geçer ve pytest yabancı eklentileri (launch_testing, ament_*) yükleyip çöker.
unexport PYTHONPATH

help: ## Hedefleri listele
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

setup: hooks dirs setup-backend setup-frontend ## İlk kurulum: git kancaları + klasörler + backend + frontend
	@echo "✅ Kurulum tamam. 3D akış bağımlılıkları için: make setup-pipeline"

hooks: ## Git pre-commit kancasını etkinleştir (kişisel veri koruması)
	git config core.hooksPath scripts/hooks
	chmod +x scripts/*.sh scripts/hooks/*

dirs: ## Yerel (gitignored) veri klasörlerini oluştur
	mkdir -p data/dev data/test data/team data/runtime data/capture data/eval submission

setup-backend: ## Backend temel bağımlılıkları (uv)
	cd backend && uv sync --inexact

setup-pipeline: ## + 3D akış: torch, mediapipe, open3d, opencv...
	cd backend && uv sync --inexact --extra pipeline

setup-ml: ## + Ultralytics (sınıflandırıcı eğitimi / çıkarımı)
	cd backend && uv sync --inexact --extra pipeline --extra ml

setup-frontend: ## Frontend bağımlılıkları (package-lock.json'dan)
	cd frontend && npm ci

models: ## MediaPipe model dosyalarını indir (FLAME elle: assets/flame/README.md)
	bash scripts/download_models.sh

dev: ## Geliştirme: backend :8000 + frontend :5173 birlikte
	$(MAKE) -j2 backend frontend

backend: ## Yalnız backend (otomatik yeniden yükleme)
	cd backend && uv run uvicorn app.main:app --reload --port 8000

frontend: ## Yalnız frontend (Vite)
	cd frontend && npm run dev

check: test-backend test-frontend ## Tüm testler + tip kontrolü (PR öncesi zorunlu)

test-backend: ## Backend testleri
	cd backend && uv run pytest -q

test-frontend: ## Frontend tip kontrolü + testler
	cd frontend && npm run typecheck && npm test

build: ## Frontend üretim derlemesi
	cd frontend && npm run build

demo: build ## Tek port demo: http://localhost:8000
	cd backend && BURUN_SERVE_FRONTEND=true uv run uvicorn app.main:app --port 8000

timing: ## Süre ölçümü, yalnız sayı: make timing GIRDI=data/dev/<kisi> [TUR=3] [SUNUCU=http://127.0.0.1:8000]
	@test -n "$(GIRDI)" || { echo "Kullanım: make timing GIRDI=data/dev/<kisi>"; exit 2; }
	cd backend && uv run python ../scripts/demo_timing.py "$(abspath $(GIRDI))" --runs $(or $(TUR),3) $(if $(SUNUCU),--server $(SUNUCU))

# --- Docker: kurum içi kurulum (docs/docker.md) ---
docker-build: ## Docker imajı: make docker-build [TORCH=cpu|cu128] [YOLO=1] [PLATFORM=linux/amd64]
	docker build $(if $(PLATFORM),--platform $(PLATFORM)) \
	  --build-arg TORCH_VARIANT=$(or $(TORCH),cpu) --build-arg WITH_YOLO=$(or $(YOLO),0) -t $(IMAGE) .

docker-up: ## Docker ile başlat (imaj yoksa derler): http://localhost:8000
	docker compose up -d
	@echo "Açılıyor: http://localhost:8000  (durum: docker compose ps · günlük: make docker-logs)"

docker-logs: ## Docker günlüğü
	docker compose logs -f --tail=100

docker-down: ## Docker'ı durdur (iş verileri volume'da kalır)
	docker compose down

docker-purge: ## Docker'ı durdur ve tüm iş verilerini sil (yüklenen fotoğraflar, üretilen modeller)
	docker compose down -v

docker-save: ## Taşınabilir kurulum dosyası: dist/burun3d-<mimari>.tar.gz (FLAME içerebilir, paylaşmayın)
	@mkdir -p dist
	docker save $(IMAGE) | gzip -1 > dist/burun3d-$$(docker image inspect -f '{{.Architecture}}' $(IMAGE)).tar.gz
	@ls -lh dist/burun3d-*.tar.gz
	@echo "Yeni makinede: docker load -i <dosya> && docker compose up -d   (docs/docker.md)"

doctor: ## Kurulum denetimi: FLAME, MediaPipe, YOLO, paketler, cihaz, ayarlar; eksik varsa kırmızı, çıkış 1 [HAFIF=1]
	cd backend && uv run python ../scripts/doctor.py $(if $(HAFIF),--hafif)

eval: ## Benzerlik ölçümü, yalnız sayı: make eval KISI=<kisi> [MODEL=<iş çıktısı>] [KAYDET=1 → docs/sonuclar/]
	@test -n "$(KISI)" || { echo "Kullanım: make eval KISI=<kisi> [MODEL=<iş çıktısı klasörü>] [KAYDET=1]"; exit 2; }
	cd backend && uv run python ../scripts/eval_likeness.py "$(KISI)" $(if $(MODEL),--model "$(abspath $(MODEL))") $(if $(KAYDET),--docs)

scan: ## Videodan baş taraması (saç ve kulak için; GPU + Docker, 1–1,5 saat): make scan KISI=<kisi> [BASTAN=1]
	@test -n "$(KISI)" || { echo "Kullanım: make scan KISI=<kisi> [BASTAN=1]"; exit 2; }
	cd backend && uv run python ../scripts/scan_head.py "$(KISI)" $(if $(BASTAN),--bastan)

sync: ## Güvenli senkron (main: pull --rebase · dal: origin/main üzerine rebase)
	bash scripts/git_sync.sh

purge: ## Etkinlik sonu: tüm kişisel verileri sil
	bash scripts/purge_data.sh
