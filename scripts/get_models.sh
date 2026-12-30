#!/bin/sh
# Download the model files from the GitHub release and check them. Does nothing if this version's files are already here.
set -e
cd "$(dirname "$0")/.."
check() { (cd weights/app 2>/dev/null && if command -v sha256sum >/dev/null; then sha256sum -c ../../scripts/models.sha256; else shasum -a 256 -c ../../scripts/models.sha256; fi); }
check >/dev/null 2>&1 && exit 0
mkdir -p weights/app
awk '{print $2}' scripts/models.sha256 | while read -r f; do
  curl -fL --retry 3 -o "weights/app/$f" "https://github.com/KingPhuripol/SmartLiva-handover/releases/download/v3.12.0/$f"
done
check
