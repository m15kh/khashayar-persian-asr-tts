# KhashayarTalks Persian Speech: dataset builder

🙏 Thanks to [Khashayar Talks](https://t.me/KhashayarTalk) for the audio.

This code downloads long Persian videos and turns them into a clean speech dataset: short audio clips with matching text, for speech recognition (ASR) and text to speech (TTS).

🤗 **Dataset on Hugging Face:** [m15kh/KhashayarTalks-Persian-Speech](https://huggingface.co/datasets/m15kh/KhashayarTalks-Persian-Speech) (private for now)

**This repository has only the code and the download log.** The audio and transcripts are not included.

## Result

| | Videos | Clips | Hours |
|---|---|---|---|
| Downloaded | 158 | | 71.1 |
| Clean dataset | 158 | 8,071 | 47.4 |

Clips are 1.5 to 30 seconds long, 24 kHz mono FLAC.

## How it works

| Step | Script | What it does |
|---|---|---|
| 1. Download | `main.py` | Saves each video as MP3 with its subtitles, and checks length, damage and silence |
| 2. Transcribe | `_build/scripts/one.sh` | Transcribes one MP3 with [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) |
| 3. Cut | `_build/scripts/build.py` | Cuts at silences between sentences, and keeps clips where TinyASR and the subtitles agree |
| 4. Verify | `_build/scripts/final.py` | Transcribes every clip again, removes cut-off words and duplicates, and makes the train, validation and test sets |
| 5. Pack | `_build/scripts/pack.py` | Packs the clips into Parquet files |
| 6. Upload | `upload_to_hf.py` | Uploads to Hugging Face as a private dataset |

`_build/scripts/cmp.py` compares the subtitles with TinyASR for each video. `_build/scripts/batch.c` is a faster way to transcribe many clips.

## Requirements

- Python 3.10 or newer, `ffmpeg`, and `deno` or `node`
- `pip install -U "yt-dlp[default]" numpy pyarrow huggingface_hub`
- TinyASR with its `en-fa` model, and a small command-line program that calls its C library

The TinyASR program is not included. Its paths in `one.sh` and `final.py` are set for the author's computer, so change them for yours.

## Usage

```bash
# 1. Download: test one video first, then get the rest
python main.py
python main.py --all

# 2. Transcribe
cd tts_data && mkdir -p asr_tinyasr
ls audio/*.mp3 | xargs -P 12 -n 1 ../_build/scripts/one.sh
cd ..

# 3. Cut into clips
python _build/scripts/build.py tts_data _build/records --write _build/clips --max-cer 0.05 -j 12

# 4. Verify and assemble (4 validation videos, 4 test videos)
python _build/scripts/final.py _build/records _build/clips _build/recheck hf_dataset 4 4

# 5. Write hf_dataset/README.md (the dataset card), then pack
python _build/scripts/pack.py

# 6. Upload
python upload_to_hf.py
```

## Getting new videos

```bash
python main.py --all
```

This compares the channel with the log, shows how many videos are left, and downloads only those. Failed videos are tried again.

| Log file | Contents |
|---|---|
| `tts_data/metadata.csv` | Downloaded videos: title, date, length, link |
| `tts_data/failed.csv` | Failed videos and the reason |
| `tts_data/state.json` | The same information, used by `main.py` |

A video counts as downloaded only if its audio file is also on the computer. A fresh copy of this repository will therefore download everything again.

## Known limits

- Steps 3 to 6 build the whole dataset at once. They do not add new videos to an existing one yet.
- Rebuilding with new videos can change which videos are in the validation and test sets.
- `upload_to_hf.py` expects the current number of clips. Update `CLIPS` after a rebuild.
- Transcripts are made by software and have not been checked by a person.

## Audio rights

The recordings belong to their creator. Get permission before you publish audio or transcripts, or train a voice model on them.
