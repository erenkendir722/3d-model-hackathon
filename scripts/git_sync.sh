#!/usr/bin/env bash
# Güvenli senkron (make sync): main'de pull --rebase, dalda origin/main üzerine rebase.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

if [ -n "$(git status --porcelain)" ]; then
  echo "❌ Commit edilmemiş değişiklikler var. Önce commit et (ya da: git stash), sonra tekrar: make sync"
  git status -sb
  exit 1
fi

branch=$(git symbolic-ref --short HEAD)
echo "⬇️  origin getiriliyor..."
git fetch origin

if [ "$branch" = "main" ]; then
  git pull --rebase origin main
else
  if ! git rebase origin/main; then
    cat <<'EOF'

⚠️  Rebase çakışması. Şöyle çöz:
  1) git status                     → çakışan dosyaları gör
  2) Dosyada <<<<<<< ======= >>>>>>> işaretlerini temizle (iki tarafı da koru, gerekirse sahibine sor)
  3) git add <dosya> && git rebase --continue
  Vazgeçmek için: git rebase --abort
  Dosya başkasınınsa (CLAUDE.md §2) önce sahibine yaz.
EOF
    exit 1
  fi
  if git rev-parse --abbrev-ref --symbolic-full-name '@{u}' >/dev/null 2>&1; then
    echo "ℹ️  Dal origin/main üzerine taşındı. Push için: git push --force-with-lease"
  fi
fi

echo "✅ Senkron tamam:"
git status -sb | head -1
