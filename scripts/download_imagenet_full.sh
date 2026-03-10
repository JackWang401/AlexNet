#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <target_dir>"
  exit 1
fi

TARGET_DIR="$1"
mkdir -p "$TARGET_DIR"

TRAIN_URL="https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_train.tar"
VAL_URL="https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_val.tar"
DEVKIT_URL="https://image-net.org/data/ILSVRC/2012/ILSVRC2012_devkit_t12.tar.gz"

TRAIN_FILE="${TARGET_DIR}/ILSVRC2012_img_train.tar"
VAL_FILE="${TARGET_DIR}/ILSVRC2012_img_val.tar"
DEVKIT_FILE="${TARGET_DIR}/ILSVRC2012_devkit_t12.tar.gz"

# Expected payload sizes from official ImageNet 2012 archives:
# train: 147,897,477,120 bytes
# val:     6,744,924,160 bytes
# plus a safety buffer for filesystem overhead/retries.
EXPECTED_BYTES=$((147897477120 + 6744924160))
SAFETY_BUFFER_BYTES=$((5 * 1024 * 1024 * 1024))
REQUIRED_BYTES=$((EXPECTED_BYTES + SAFETY_BUFFER_BYTES))
AVAILABLE_KB=$(df -Pk "$TARGET_DIR" | awk 'NR==2 {print $4}')
AVAILABLE_BYTES=$((AVAILABLE_KB * 1024))

if (( AVAILABLE_BYTES < REQUIRED_BYTES )); then
  echo "Not enough free space in $TARGET_DIR."
  echo "Required: ~$(($REQUIRED_BYTES / 1024 / 1024 / 1024)) GiB, available: $((AVAILABLE_BYTES / 1024 / 1024 / 1024)) GiB"
  echo "Please choose a larger target directory (external SSD recommended)."
  exit 2
fi

echo "Downloading ImageNet 2012 files into $TARGET_DIR"
echo "This can take many hours. Downloads are resumable."

curl -L -C - -o "$TRAIN_FILE" "$TRAIN_URL"
curl -L -C - -o "$VAL_FILE" "$VAL_URL"
curl -L -C - -o "$DEVKIT_FILE" "$DEVKIT_URL"

echo "Download complete:"
ls -lh "$TRAIN_FILE" "$VAL_FILE" "$DEVKIT_FILE"
