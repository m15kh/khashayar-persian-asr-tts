#!/bin/bash
# transcribe one mp3 -> asr_tinyasr/<name>.words.jsonl ; skipped if done, written atomically
set -o pipefail
b=$(basename "$1" .mp3); o=asr_tinyasr/$b.words.jsonl; [ -s "$o" ] && exit 0
M=/home/m15kh/TinyASR; T=/home/m15kh/m15kh/Own_Projects/evaluation_telegram_asr/transcribe
if ffmpeg -v error -nostdin -i "$1" -ac 1 -ar 16000 -f f32le - | $T $M/models/en-fa.tzf $M/runtime/models/silero_vad.onnx fa 4 2 > "$o.part" 2>"$o.err" && [ -s "$o.part" ]; then mv "$o.part" "$o"; rm -f "$o.err"; else echo "FAILED $b"; cat "$o.err"; fi
