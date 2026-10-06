#!/bin/bash
# Download the Indoor Action Dataset (Deniz et al.) - indoor daily-life activity
# clips, 720p/25fps, 3-5s, recorded in Spain (50 Hz grid -> 100 Hz flicker).
# Role here: a candidate for the "BOTH pathways" test - home/consumer recordings
# are more likely than studio captures to carry extractable audio mains hum, so
# once it's down I run the audio-ENF + optical-ENF extractors to check whether it
# gives us optical flicker AND audio hum in the same clip. Splits into train/val/test.
#
# Run in Git Bash:  bash scripts/download_indooraction.sh
set -e
DEST="/c/Dissertation_Datasets/Datasets/IndoorAction"
URL="https://atcdatos.ugr.es/index.php/s/zqPA9ajR78Bn6qB/download"
mkdir -p "$DEST"; cd "$DEST"
echo "Downloading IndoorActionDataset (single zip; size unknown - watch your free space)..."
curl -L -o IndoorActionDataset-video.zip "$URL"
echo "Unzipping into train/ validation/ test/ ..."
unzip -o IndoorActionDataset-video.zip
rm -f IndoorActionDataset-video.zip
echo "IndoorAction done -> $DEST"
