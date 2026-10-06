#!/bin/bash
# Download the Microsoft VCD (Video Conferencing Dataset) - 160 talking-head mp4
# clips, 1080p/30fps/10s, video-only (no audio). Role here: a FRESH real source
# for the held-out OPTICAL-ENF / ensemble test (strong indoor mains flicker; never
# seen in training). ~1.6 GB. Resumable (skips files already present).
#
# Run in Git Bash:  bash scripts/download_vcd.sh
set -e
DEST="/c/Dissertation_Datasets/Datasets/VCD"
BASE="https://vcdpublic.blob.core.windows.net/vcd1"
REPO="/c/Dissertation_Datasets/Datasets/VCD_repo"
LIST="$REPO/download/mp4_list.txt"

[ -f "$LIST" ] || git clone --depth 1 https://github.com/microsoft/VCD.git "$REPO"
mkdir -p "$DEST"
n=$(grep -c . "$LIST"); i=0
while read -r p; do
  p=$(printf '%s' "$p" | tr -d '\r')          # strip CRLF (the list ships with Windows line endings)
  [ -z "$p" ] && continue
  i=$((i+1)); sub=$(dirname "$p")
  mkdir -p "$DEST/$sub"
  if [ -f "$DEST/$p" ]; then echo "[$i/$n] skip $(basename "$p")"; continue; fi
  echo "[$i/$n] $(basename "$p")"
  curl -sf -o "$DEST/$p" "$BASE/$p" || echo "  !! failed $p"
done < "$LIST"
echo "VCD download complete -> $DEST  (scenarios: th, th-ob, th-bb, th-m)"
