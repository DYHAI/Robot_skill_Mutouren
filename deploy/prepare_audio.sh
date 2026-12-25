#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT="$ROOT/deploy/rpk_audio_24k"
FFMPEG=${FFMPEG:-/home/ding/.local/bin/ffmpeg}
if [ ! -x "$FFMPEG" ]; then
  FFMPEG=$(command -v ffmpeg)
fi

mkdir -p "$OUT"
for item in "count_1:count_1_trim.wav" \
            "count_2:count_2_trim.wav" \
            "count_3:count_3_trim.wav" \
            "mudren:mudren_trim.wav"; do
  output_name=${item%%:*}
  input_name=${item#*:}
  "$FFMPEG" -y -hide_banner -loglevel error \
    -i "$ROOT/assets/audio/$input_name" \
    -ar 24000 -ac 1 -sample_fmt s16 \
    "$OUT/$output_name.wav"
done

echo "Prepared 24 kHz mono 16-bit WAV files in $OUT"
