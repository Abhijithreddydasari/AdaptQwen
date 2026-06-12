#!/usr/bin/env python3
"""
upload_multipart.py - resumable multipart upload of image.tar.gz to the AdaptFM S3
presigned URLs (used when the tarball is > 5 GB, i.e. upload_type == "multipart").

Adapted from the official competition snippet. Resumes automatically: if interrupted,
re-run and it skips parts already uploaded (tracked in <etags_file>).

Usage (normally invoked by build_and_submit.sh):
    python3 submit/upload_multipart.py \
        --resp /tmp/upload_resp.json \
        --image image.tar.gz \
        --etags /tmp/upload_etags.json \
        --api-base https://79x0as8g44.execute-api.us-east-1.amazonaws.com/prod \
        --api-key  qoXdZQNYbX1s4wnhmcBJG2APABlqjNVSao8CdM3j
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resp", default="/tmp/upload_resp.json")
    ap.add_argument("--image", default="image.tar.gz")
    ap.add_argument("--etags", default="/tmp/upload_etags.json")
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--api-key", required=True)
    args = ap.parse_args()

    resp = json.load(open(args.resp))
    team_id = resp["s3_key"].split("/")[1]

    if os.path.exists(args.etags):
        etags = json.load(open(args.etags))
        done = {e["part_number"] for e in etags}
        print(f"Resuming - {len(done)} parts already done: {sorted(done)}")
    else:
        etags, done = [], set()

    part_size = resp["part_size"]
    print(f"Uploading {resp['num_parts']} parts ({part_size // 1024 // 1024} MB each)...")

    with open(args.image, "rb") as f:
        for part in resp["part_urls"]:
            n = part["part_number"]
            if n in done:
                f.seek(part_size, 1)
                continue
            chunk = f.read(part_size)
            if not chunk:
                break
            tmp = f"/tmp/part_{n}.bin"
            with open(tmp, "wb") as pf:
                pf.write(chunk)
            result = subprocess.run(
                ["curl", "-s", "-X", "PUT", part["upload_url"],
                 "--upload-file", tmp, "-D", "-", "-o", os.devnull],
                capture_output=True, text=True,
            )
            os.remove(tmp)
            etag = ""
            for line in result.stdout.splitlines():
                if line.lower().startswith("etag:"):
                    etag = line.split(":", 1)[1].strip().strip("\r").strip('"')
                    break
            if not etag:
                print(f"  ERROR: no ETag for part {n}. Re-run to resume.")
                return 1
            etags.append({"part_number": n, "etag": etag})
            done.add(n)
            json.dump(etags, open(args.etags, "w"))
            print(f"  Part {n}/{resp['num_parts']} done")

    print("\nAll parts uploaded. Completing multipart upload...")
    body = json.dumps({
        "team_id": team_id,
        "s3_key": resp["s3_key"],
        "upload_id": resp["upload_id"],
        "parts": etags,
    })
    result = subprocess.run(
        ["curl", "-s", "-X", "POST", f"{args.api_base}/complete-upload",
         "-H", "Content-Type: application/json",
         "-H", f"x-api-key: {args.api_key}",
         "-d", body],
        capture_output=True, text=True,
    )
    print(result.stdout)
    if os.path.exists(args.etags):
        os.remove(args.etags)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
