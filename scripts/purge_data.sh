#!/usr/bin/env bash
# Etkinlik sonunda kişisel verileri siler (PDF §10.4: "etkinlik sonunda silinir"). make purge
set -euo pipefail
cd "$(dirname "$0")/.."

echo "Bu komut şunları KALICI olarak siler: data/dev data/test data/team data/runtime submission/"
printf "Onaylamak için SIL yazın: "
read -r answer
if [ "$answer" != "SIL" ]; then
  echo "İptal edildi."
  exit 1
fi

rm -rf data/dev data/test data/team data/runtime submission
mkdir -p data/dev data/test data/team data/runtime submission
echo "✅ Yerel kişisel veriler silindi."
echo "Unutmayın: Colab/Drive, İndirilenler klasörü, telefon galerisi ve sohbet uygulamalarındaki kopyaları da elle silin."
