#!/usr/bin/env python3
"""
Download a YouTube channel as MP3 + SRT, ready for TTS work.

  python yt_tts_download.py              warm test: downloads ONE video, checks it, stops
  python yt_tts_download.py --all        downloads everything (only after a passed test)

Run --all again at any time: finished videos are skipped, failed ones are retried.
"""
import argparse
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_CHANNEL = "https://www.youtube.com/@KhashayarTalks"
MAX_FAILS_IN_A_ROW = 5      # then stop: YouTube is probably blocking us
SILENCE_DB = -55.0          # average volume below this = silent file

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Persian titles on Windows
except Exception:
    pass


class Rejected(Exception):
    """The download is wrong or broken and must not enter the dataset."""


# ---------------------------------------------------------------- helpers

def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def clock(seconds):
    s = int(seconds or 0)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def check_tools():
    missing = []
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        missing.append('yt-dlp        ->  pip install -U "yt-dlp[default]"')
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            missing.append(f"{tool:<13} ->  https://ffmpeg.org/download.html")
    if not (shutil.which("deno") or shutil.which("node")):
        missing.append("deno          ->  https://deno.com  (yt-dlp needs it for YouTube)")
    if missing:
        sys.exit("Please install these first:\n  " + "\n  ".join(missing))


# ---------------------------------------------------------------- YouTube

def ydl_options(args, tmp=None):
    opts = {
        "quiet": True,
        "noprogress": True,
        "noplaylist": True,
        "format": "bestaudio/best",
        "retries": 10,
        "fragment_retries": 10,
        "skip_unavailable_fragments": False,   # never accept audio with holes
        "socket_timeout": 30,
        "sleep_interval_requests": 1,
        "js_runtimes": {n: {} for n in ("deno", "node") if shutil.which(n)},
    }
    if tmp:
        opts["outtmpl"] = str(tmp / "%(id)s.%(ext)s")
    if args.proxy:
        opts["proxy"] = args.proxy
    if args.cookies_from_browser:
        opts["cookiesfrombrowser"] = (args.cookies_from_browser,)
    return opts


def list_channel(args):
    """Return (channel_id, channel_name, videos) and confirm it is the right channel."""
    import yt_dlp
    base = re.sub(r"/(videos|shorts|streams|featured)?/?$", "", args.channel)
    opts = ydl_options(args) | {"extract_flat": "in_playlist"}
    opts.pop("noplaylist")
    with yt_dlp.YoutubeDL(opts) as ydl:
        data = ydl.extract_info(base + "/videos", download=False)
    channel_id = data.get("channel_id")
    if not channel_id:
        sys.exit("Could not read the channel ID, so nothing can be verified. Stopping.")
    wanted = re.search(r"/(@[^/?]+)", base)
    found = data.get("uploader_id") or ""
    if wanted and found.startswith("@") and found.lower() != wanted[1].lower():
        sys.exit(f"Wrong channel: asked for {wanted[1]}, YouTube returned {found}. Stopping.")
    videos, seen = [], set()
    for e in data.get("entries") or []:
        if e and e.get("id") and e["id"] not in seen:
            seen.add(e["id"])
            videos.append(e)
    return channel_id, data.get("channel") or found, videos


def check_info(info, video_id, channel_id):
    """Checks made BEFORE downloading."""
    if info.get("id") != video_id:
        raise Rejected(f"got video {info.get('id')} instead of {video_id}")
    if info.get("channel_id") != channel_id:
        raise Rejected(f"belongs to another channel ({info.get('channel')})")
    if info.get("live_status") in ("is_live", "is_upcoming", "post_live"):
        raise Rejected(f"live stream not finished ({info['live_status']})")
    if not info.get("duration"):
        raise Rejected("no duration reported")
    chosen = (info.get("requested_formats") or [info])[-1]
    if "dubbed" in (chosen.get("format_note") or "").lower():
        raise Rejected("only a dubbed audio track was offered")


# ---------------------------------------------------------------- audio

def convert(source, target):
    codec = (["-c:a", "libmp3lame", "-b:a", "192k"] if target.suffix == ".mp3"
             else ["-c:a", "pcm_s16le", "-ac", "1"])
    r = run(["ffmpeg", "-y", "-v", "error", "-i", str(source), "-vn",
             "-map_metadata", "-1", *codec, str(target)])
    if r.returncode or not target.exists():
        raise Rejected("conversion failed: " + r.stderr.strip()[-200:])


def check_audio(path, expected):
    """Decode the whole finished file: length, damage, silence."""
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)])
    try:
        duration = float(r.stdout.strip())
    except ValueError:
        raise Rejected("file is not readable audio")
    if abs(duration - expected) > max(3.0, expected * 0.005):
        raise Rejected(f"length is {duration:.0f}s but YouTube says {expected:.0f}s")
    r = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
             "-af", "volumedetect", "-f", "null", "-"])
    if r.returncode or "Error while decoding" in r.stderr:
        raise Rejected("audio is damaged")
    m = re.search(r"mean_volume: (-?[\d.]+|-inf) dB", r.stderr)
    volume = float(m[1]) if m else float("-inf")
    if volume < SILENCE_DB:
        raise Rejected(f"audio is silent ({volume} dB)")
    return duration, volume


# ---------------------------------------------------------------- subtitles

def pick_subtitle(info, lang):
    """Human subtitles first, then YouTube's own speech recognition.
    Machine TRANSLATIONS (tlang= in the address) never match the audio: skipped."""
    for kind, tracks in (("manual", info.get("subtitles")),
                         ("auto", info.get("automatic_captions"))):
        keys = [k for k in (tracks or {}) if k == lang or k.startswith(lang + "-")]
        for key in sorted(keys, key=lambda k: (k != lang, k)):
            for t in tracks[key]:
                url = t.get("url") or ""
                if t.get("ext") == "json3" and url and "tlang=" not in url:
                    return kind, url
    return None, None


def json3_to_srt(raw):
    """Clean SRT without the repeated 'rolling' lines of automatic captions."""
    cues = []
    for ev in json.loads(raw).get("events", []):
        if ev.get("aAppend") or not ev.get("segs"):
            continue
        text = "".join(s.get("utf8", "") for s in ev["segs"])
        text = "\n".join(" ".join(x.split()) for x in text.splitlines() if x.strip())
        if text:
            start = ev.get("tStartMs", 0)
            cues.append([start, start + ev.get("dDurationMs", 0), text])
    cues.sort(key=lambda c: c[0])
    for a, b in zip(cues, cues[1:]):
        a[1] = min(a[1], b[0])

    def stamp(ms):
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    cues = [c for c in cues if c[1] > c[0]]
    return "\n".join(f"{i}\n{stamp(a)} --> {stamp(b)}\n{t}\n"
                     for i, (a, b, t) in enumerate(cues, 1))


def save_subtitle(ydl, info, lang, out, name):
    kind, url = pick_subtitle(info, lang)
    if not kind:
        return "none"
    try:
        srt = json3_to_srt(ydl.urlopen(url).read())
    except Exception as e:
        print(f"      subtitle failed, will retry next run: {e}")
        return "error"
    if not srt:
        return "none"
    folder = out / ("srt" if kind == "manual" else "srt_auto")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.srt").write_text(srt, encoding="utf-8")
    return kind


# ---------------------------------------------------------------- state

class State:
    def __init__(self, out):
        self.out = out
        self.file = out / "state.json"
        self.data = {"tested": None, "done": {}, "failed": {}}
        if self.file.exists():
            self.data |= json.loads(self.file.read_text(encoding="utf-8"))

    def save(self):
        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.file)
        self.write_csv("metadata.csv", self.data["done"],
                       ["file", "id", "title", "date", "seconds", "mean_db", "subtitle", "url"])
        self.write_csv("failed.csv", self.data["failed"], ["id", "title", "reason"])

    def write_csv(self, name, rows, fields):
        try:
            with open(self.out / name, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fields, extrasaction="ignore")
                w.writeheader()
                w.writerows({"id": k, **v} for k, v in rows.items())
        except PermissionError:
            print(f"      ({name} is open in another program, not updated)")

    def is_done(self, vid, ext):
        d = self.data["done"].get(vid)
        if not d or not d["file"].endswith(ext):
            return False
        p = self.out / "audio" / d["file"]
        return p.exists() and p.stat().st_size > 0


# ---------------------------------------------------------------- one video

def process(vid, channel_id, args, out, state):
    import yt_dlp
    url = f"https://www.youtube.com/watch?v={vid}"
    ext = "." + args.format
    tmp = out / "_tmp" / vid
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        with yt_dlp.YoutubeDL(ydl_options(args, tmp)) as ydl:
            info = ydl.extract_info(url, download=False)
            check_info(info, vid, channel_id)
            name = f"{info.get('upload_date') or 'nodate'}_{vid}"

            if state.is_done(vid, ext):         # only the subtitle was missing
                row = state.data["done"][vid]
                row["subtitle"] = save_subtitle(ydl, info, args.lang, out, name)
                return row

            result = ydl.process_ie_result(info, download=True)
            source = Path(result["requested_downloads"][0]["filepath"])
            ready = tmp / ("ready" + ext)
            convert(source, ready)
            seconds, volume = check_audio(ready, info["duration"])
            subtitle = save_subtitle(ydl, info, args.lang, out, name)

        final = out / "audio" / (name + ext)
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(ready, final)                # only verified files get here
        return {"file": final.name, "title": info.get("title"),
                "date": info.get("upload_date"), "seconds": round(seconds, 1),
                "mean_db": volume, "subtitle": subtitle, "url": url}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- modes

def warm_test(args, out, state, channel_id, videos):
    if args.video:
        match = [v for v in videos if v["id"] == args.video]
        if not match:
            sys.exit(f"{args.video} is not in this channel's video list.")
        video = match[0]
    else:
        usable = [v for v in videos if (v.get("duration") or 0) >= 60] or videos
        video = min(usable, key=lambda v: v.get("duration") or 10**9)
    print(f"\nWARM TEST: {video.get('title')}  ({video['id']})")
    state.data["done"].pop(video["id"], None)   # always really download in a test
    try:
        row = process(video["id"], channel_id, args, out, state)
    except Exception as e:
        state.data["tested"] = None
        state.save()
        sys.exit(f"\nTEST FAILED: {e}\nNothing else was downloaded.")
    state.data["done"][video["id"]] = row
    state.data["failed"].pop(video["id"], None)
    state.data["tested"] = {"channel": channel_id, "format": args.format}
    state.save()
    folder = {"manual": "srt", "auto": "srt_auto"}.get(row["subtitle"])
    print(f"""
TEST PASSED
  audio     {out / 'audio' / row['file']}
  length    {clock(row['seconds'])}   average volume {row['mean_db']} dB
  subtitle  {out / folder / (Path(row['file']).stem + '.srt') if folder else row['subtitle']}

Listen to it and open the subtitle. If both are good, run the same command with --all""")


def download_all(args, out, state, channel_id, videos):
    tested = state.data["tested"]
    if tested != {"channel": channel_id, "format": args.format}:
        sys.exit("\nRun the warm test first (same command without --all).")
    ext = "." + args.format
    todo = [v for v in videos if not state.is_done(v["id"], ext)
            or state.data["done"][v["id"]]["subtitle"] == "error"]
    if args.limit:
        todo = todo[:args.limit]
    hours = sum(v.get("duration") or 0 for v in todo) / 3600
    size = hours * (0.0864 if args.format == "mp3" else 0.3456)
    print(f"\nTo download: {len(todo)} videos, {hours:.1f} hours, about {size:.1f} GB")
    if not todo:
        return
    if not args.yes and input("Start? type yes: ").strip().lower() not in ("y", "yes"):
        sys.exit("Cancelled.")
    in_a_row = good = 0
    for i, v in enumerate(todo, 1):
        vid = v["id"]
        print(f"[{i}/{len(todo)}] {v.get('title')}")
        try:
            row = process(vid, channel_id, args, out, state)
            state.data["done"][vid] = row
            state.data["failed"].pop(vid, None)
            in_a_row, good = 0, good + 1
            print(f"      OK  {clock(row['seconds'])}  subtitle: {row['subtitle']}")
        except Exception as e:
            state.data["failed"][vid] = {"title": v.get("title"), "reason": str(e)[:300]}
            in_a_row += 0 if isinstance(e, Rejected) else 1
            print(f"      REJECTED  {e}")
        state.save()
        if in_a_row >= MAX_FAILS_IN_A_ROW:
            sys.exit(f"\n{in_a_row} errors in a row, so YouTube is probably limiting you. "
                     "Wait a few hours, then run --all again; it continues from here.")
        if i < len(todo):
            time.sleep(random.uniform(args.sleep, args.sleep * 2))
    print(f"\nFinished: {good} good, {len(todo) - good} rejected (reasons in failed.csv)")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("channel", nargs="?", default=DEFAULT_CHANNEL)
    p.add_argument("--all", action="store_true", help="download everything")
    p.add_argument("--video", help="use this video ID for the warm test")
    p.add_argument("--out", default="tts_data", help="output folder")
    p.add_argument("--format", choices=("mp3", "wav"), default="mp3")
    p.add_argument("--lang", default="fa", help="subtitle language (default fa)")
    p.add_argument("--limit", type=int, help="with --all: only this many videos")
    p.add_argument("--sleep", type=float, default=5, help="minimum pause between videos")
    p.add_argument("--proxy", help="for example socks5://127.0.0.1:1080")
    p.add_argument("--cookies-from-browser", help="chrome, firefox, edge ...")
    p.add_argument("--yes", action="store_true", help="do not ask before starting")
    args = p.parse_args()

    check_tools()
    out = Path(args.out).resolve()
    state = State(out)
    print("Reading channel ...")
    channel_id, name, videos = list_channel(args)
    print(f"Channel: {name}  ({channel_id})\nVideos:  {len(videos)}")
    if not videos:
        sys.exit("No videos found.")
    (download_all if args.all else warm_test)(args, out, state, channel_id, videos)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run --all again to continue.")