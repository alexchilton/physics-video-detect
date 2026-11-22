#!/bin/bash
# Restore part of data/ from Drive (docs/data_manifest.md). Needs the rclone remote "gdrive".
#   scripts/fetch_data.sh <name> [<name> ...]     names: the data/ folders in the manifest, or "derived", "untracked", "all"
# Archives (.zip, .tar, .tar.bz2) are unpacked next to themselves; the archive is kept (delete it by hand once the notebook runs).
set -euo pipefail
cd "$(dirname "$0")/.."; R=gdrive:datasets/deepfake
DATASETS="asvspoof audioseal celebdf dfdc dfdc_winner ffpp ffpp_benchmark genimage in_the_wild lavdf ljspeech raw synthbuster wavefake"
unpack() { for f in $(find "$1" -maxdepth 3 -type f \( -name "*.zip" -o -name "*.tar" -o -name "*.tar.bz2" \)); do
  echo "unpack $f"; case "$f" in *.zip) unzip -nq "$f" -d "$(dirname "$f")";; *.tar) tar -xf "$f" -C "$(dirname "$f")";; *.tar.bz2) tar -xjf "$f" -C "$(dirname "$f")";; esac; done; }
derived() {
  rclone copy $R/_derived/clips data/clips; rclone copy $R/_derived/asvspoof_features data/asvspoof/features
  rclone copy $R/_derived/cache data/cache; rclone copy $R/_derived/dfdc_crops data/dfdc/crops; rclone copy $R/_derived/dfdc_models data/dfdc/models
  for p in cifar10 weights c2pa_testfiles; do rclone copy $R/_derived/public/$p data/$p; done; }
for n in "$@"; do
  case "$n" in
    all) "$0" $DATASETS derived untracked;;
    derived) derived;;
    untracked) for p in outputs scratch logs; do rclone copy $R/_untracked/$p $p; done;;
    dfdc_winner) rclone copy $R/dfdc_winner data/dfdc/models;;   # also in _derived/dfdc_models with final_111_b7 and the YuNet face model
    *) [[ " $DATASETS " == *" $n "* ]] || { echo "unknown name: $n"; exit 1; }; rclone copy $R/$n data/$n; unpack data/$n;;
  esac
done
