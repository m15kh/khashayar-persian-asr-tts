#!/usr/bin/env python3
"""
Upload hf_parquet/ to Hugging Face as a PRIVATE dataset.

  HF_ENDPOINT=https://huggingface.co hf auth login     once, to sign in
  python upload_to_hf.py --check         check the files only, upload nothing
  python upload_to_hf.py                 upload

If Hugging Face says "Too Many Requests", the script waits and tries again.
"""
import argparse
import os
import sys
import time
from pathlib import Path

# Always use the real site, so the token is never sent to a mirror.
# This must be set before huggingface_hub is imported.
os.environ["HF_ENDPOINT"] = "https://huggingface.co"

import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402
from huggingface_hub.errors import HfHubHTTPError  # noqa: E402

FOLDER = Path(__file__).resolve().parent / "hf_parquet"
NAME = "KhashayarTalks-Persian-Speech"
CLIPS = {"train": 7681, "validation": 188, "test": 202}


def patient(call, *args, **kwargs):
    """Run a Hugging Face call; on 429 (Too Many Requests) wait and try again."""
    for minutes in (5, 5, 10, 10, 15, 15, None):
        try:
            return call(*args, **kwargs)
        except HfHubHTTPError as e:
            if e.response is None or e.response.status_code != 429 or minutes is None:
                raise
            print(f"{time.strftime('%H:%M')} Too Many Requests. Waiting {minutes} minutes, "
                  "then trying again. Leave this window open.", flush=True)
            time.sleep(minutes * 60)


def check_files():
    if not (FOLDER / "README.md").exists():
        sys.exit(f"README.md is missing in {FOLDER}")
    for split, expected in CLIPS.items():
        files = sorted((FOLDER / "data").glob(f"{split}-*.parquet"))
        clips = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
        if clips != expected:
            sys.exit(f"{split}: found {clips} clips, expected {expected}")
        print(f"{split:<11} {clips:>5} clips in {len(files)} files  OK")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default=NAME, help="dataset name on Hugging Face")
    p.add_argument("--check", action="store_true", help="check the files, upload nothing")
    args = p.parse_args()

    check_files()
    if args.check:
        return

    api = HfApi()
    try:
        user = patient(api.whoami)["name"]
    except Exception as e:
        sys.exit(f"Could not sign in to Hugging Face.\n({e})")

    repo = f"{user}/{args.name}"
    patient(api.create_repo, repo, repo_type="dataset", private=True, exist_ok=True)
    if not patient(api.repo_info, repo, repo_type="dataset").private:
        sys.exit(f"{repo} already exists and is public. Stopping, nothing uploaded.")

    print(f"Uploading to {repo} (private)", flush=True)
    patient(
        api.upload_folder,
        repo_id=repo, repo_type="dataset", folder_path=FOLDER,
        commit_message="Upload dataset as Parquet",
        # remove the single clips left on the site by the first upload attempt
        delete_patterns=["*/clips/*.flac", "*/metadata.csv"],
    )
    print(f"Done: https://huggingface.co/datasets/{repo}")


if __name__ == "__main__":
    main()
