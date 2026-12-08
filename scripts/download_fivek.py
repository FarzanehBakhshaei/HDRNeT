"""Download a random subset of MIT-Adobe FiveK: RAW (DNG) + Expert C (16-bit TIFF).

Per-image URLs come from the metadata JSON of
https://github.com/yuukicammy/mit-adobe-fivek-dataset (cloned into third_party/).

Usage:
    python scripts/download_fivek.py --n 200 --out data/fivek
    python scripts/download_fivek.py --n 200 --replace   # swap out RAWs that are not 2x2 Bayer
                                                         # or whose crop/orientation differs from the expert's

The chosen photos are listed in <out>/names.txt; files rejected by --replace
are listed in <out>/rejected.txt (and left on disk).
"""
import argparse
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import rawpy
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


def download(names, meta, out: Path, expert: str, workers: int) -> list:
    jobs = []
    for name in names:
        urls = meta[name]["urls"]
        jobs.append((urls["dng"], out / "dng" / f"{name}.dng"))
        jobs.append((urls["tiff16"][expert], out / f"expert_{expert}" / f"{name}.tif"))

    failed = []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fetch, url, dst): dst for url, dst in jobs}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="files"):
            if fut.exception() is not None:
                failed.append((futures[fut].name, str(fut.exception())))

    print(f"done: {len(jobs) - len(failed)}/{len(jobs)} files")
    for name, err in failed:
        print("FAILED", name, err)
    return failed


def is_bayer_2x2(dng: Path) -> bool:
    """True if the RAW is a plain mosaic with a 2x2 R/G/B/G tile."""
    try:
        with rawpy.imread(str(dng)) as raw:
            pattern = raw.raw_pattern
            return pattern is not None and pattern.shape == (2, 2) and raw.color_desc == b"RGBG"
    except Exception:
        return False


def dng_crop_size(dng: Path):
    """(width, height) of the DNG's DefaultCropSize tag, or None if missing."""
    import tifffile
    with tifffile.TiffFile(str(dng)) as tif:
        for page in list(tif.pages[0].pages or []) + [tif.pages[0]]:
            tags = {t.name: t.value for t in page.tags.values()}
            if tags.get("NewSubfileType", 1) == 0 and "DefaultCropSize" in tags:
                v = tags["DefaultCropSize"]
                if len(v) == 4:  # rationals: (num, den, num, den)
                    return round(v[0] / v[1]), round(v[2] / v[3])
                return round(v[0]), round(v[1])
    return None


def crop_matches_expert(dng: Path, tif: Path) -> bool:
    """True if the DNG crop (after rotation) has exactly the expert image's size."""
    import tifffile
    try:
        size = dng_crop_size(dng)
        with rawpy.imread(str(dng)) as raw:
            flip = raw.sizes.flip
        with tifffile.TiffFile(str(tif)) as t:
            eh, ew = t.pages[0].shape[:2]
    except Exception:
        return False
    if size is None:
        return False
    w, h = size
    if flip in (5, 6):
        w, h = h, w
    return (w, h) == (ew, eh)


def is_valid(name: str, out: Path, expert: str) -> bool:
    dng = out / "dng" / f"{name}.dng"
    tif = out / f"expert_{expert}" / f"{name}.tif"
    return is_bayer_2x2(dng) and crop_matches_expert(dng, tif)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", type=Path, default=ROOT / "data/fivek")
    ap.add_argument("--expert", default="c")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--replace", action="store_true",
                    help="replace photos that are not 2x2 Bayer with new random ones")
    args = ap.parse_args()

    meta = json.loads(META.read_text())
    names_file = args.out / "names.txt"
    rejected_file = args.out / "rejected.txt"
    (args.out / "dng").mkdir(parents=True, exist_ok=True)
    (args.out / f"expert_{args.expert}").mkdir(parents=True, exist_ok=True)

    # keep an existing selection so reruns never change the dataset
    if names_file.exists():
        names = names_file.read_text().split()
    else:
        names = random.Random(args.seed).sample(sorted(meta), args.n)
        names_file.write_text("\n".join(names) + "\n")

    download(names, meta, args.out, args.expert, args.workers)
    if not args.replace:
        return

    rejected = rejected_file.read_text().split() if rejected_file.exists() else []
    pool = [m for m in sorted(meta) if m not in names and m not in rejected]
    random.Random(args.seed + 1).shuffle(pool)

    while True:
        bad = [n for n in names if not is_valid(n, args.out, args.expert)]
        if not bad:
            break
        print("not 2x2 Bayer or crop/orientation differs from expert, replacing:", bad)
        rejected += bad
        names = [n for n in names if n not in bad]
        new = [pool.pop() for _ in bad]
        names += new
        download(new, meta, args.out, args.expert, args.workers)

    names_file.write_text("\n".join(names) + "\n")
    rejected_file.write_text("\n".join(rejected) + "\n")
    print(f"{len(names)} photos in {names_file}, {len(rejected)} rejected in {rejected_file}")


if __name__ == "__main__":
    main()
