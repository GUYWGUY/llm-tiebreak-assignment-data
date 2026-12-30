"""
Download PrefLib dataset 00037 (AAMAS bidding data), AAMAS 2021 files, into a local cache
that is NOT committed to the repository (see data_public/README.md for the licence reasoning).

Files are fetched from the PrefLib-Data GitHub repository at a pinned commit and checked
against SHA-256 digests recorded on 2026-09-28. A mismatch aborts.

Usage: python code/fetch_preflib_00037.py
Output: data_public/preflib_00037_cache/00037-00000003.cat and 00037-00000003.csv (git-ignored)
"""
import hashlib, sys, urllib.request
from pathlib import Path

COMMIT = "1a8e9a9d0ad02a2a2d7473e813d1ac3057264f80"  # PrefLib-Data main HEAD on 2026-09-28
BASE = f"https://raw.githubusercontent.com/PrefLib/PrefLib-Data/{COMMIT}/datasets/00037%20-%20aamas/"
FILES = {
    "00037-00000003.cat": "8549b841b2505ae8ee72a32d5563eb612c80e24185bc536d9a7ef83fb81672d7",
    "00037-00000003.csv": "338c02d78fb29be992eb28e5577c05a24bc6ac2ff43cb648e8fe2c47f21817ae",
}
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data_public" / "preflib_00037_cache"


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, sha in FILES.items():
        dst = CACHE / name
        if not (dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest() == sha):
            with urllib.request.urlopen(BASE + name, timeout=60) as r:
                data = r.read()
            got = hashlib.sha256(data).hexdigest()
            if got != sha:
                sys.exit(f"SHA-256 mismatch for {name}: got {got}, expected {sha}")
            dst.write_bytes(data)
        print(f"ok {name} {sha}")


if __name__ == "__main__":
    main()
