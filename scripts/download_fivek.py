"""Download a random subset of MIT-Adobe FiveK: RAW (DNG) + Expert C (16-bit TIFF).

Per-image URLs come from the metadata JSON of
https://github.com/yuukicammy/mit-adobe-fivek-dataset (cloned into third_party/).

Usage:
    python scripts/download_fivek.py --n 200 --out data/fivek
"""
import argparse
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "third_party/mit-adobe-fivek-dataset/data/training.json"


def fetch(url: str, dst: Path, retries: int = 3) -> None:
    if dst.exists() and dst.stat().st_size > 1_000_000:
        return  # already downloaded
    url = url.replace("http://", "https://")  # http answers with a 301 page
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(retries):
        try:
            urllib.request.urlretrieve(url, tmp)
            with open(tmp, "rb") as f:
                if f.read(2) not in (b"II", b"MM"):  # DNG and TIFF both start like this
                    raise IOError(f"not a TIFF/DNG: {url}")
            tmp.rename(dst)
            return
        except Exception:
            if attempt == retries - 1:
                raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", type=Path, default=ROOT / "data/fivek")
    ap.add_argument("--expert", default="c")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    meta = json.loads(META.read_text())
    names = random.Random(args.seed).sample(sorted(meta), args.n)

    (args.out / "dng").mkdir(parents=True, exist_ok=True)
    (args.out / f"expert_{args.expert}").mkdir(parents=True, exist_ok=True)
    (args.out / "names.txt").write_text("\n".join(names) + "\n")

    jobs = []
    for name in names:
        urls = meta[name]["urls"]
        jobs.append((urls["dng"], args.out / "dng" / f"{name}.dng"))
        jobs.append((urls["tiff16"][args.expert], args.out / f"expert_{args.expert}" / f"{name}.tif"))

    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, url, dst): dst for url, dst in jobs}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="files"):
            if fut.exception() is not None:
                failed.append((futures[fut].name, str(fut.exception())))

    print(f"done: {len(jobs) - len(failed)}/{len(jobs)} files")
    for name, err in failed:
        print("FAILED", name, err)


if __name__ == "__main__":
    main()
