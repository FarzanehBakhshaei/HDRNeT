"""runs make_pair on all photos, caches every pair as .npy and writes the train/test split.
run from the project folder: python scripts/build_dataset.py"""
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so prepare_images can be imported

NAMES = ROOT / "data/fivek/names.txt"
CACHE = ROOT / "data/cache"  # <name>_input.npy (linear, ISP output) and <name>_target.npy (Expert C, sRGB)
SPLITS = ROOT / "splits"     # train.txt and test.txt, small text files that can go into git
N_TEST = 20
SEED = 0


def build_one(name: str) -> str:
    """makes one pair and saves it; skips photos that are already cached."""
    import os
    os.chdir(ROOT)  # make_pair uses paths relative to the project folder
    from prepare_images import make_pair

    input_path, target_path = CACHE / f"{name}_input.npy", CACHE / f"{name}_target.npy"
    if not (input_path.exists() and target_path.exists()):
        mine, target = make_pair(name)
        np.save(input_path, mine.astype(np.float32))
        np.save(target_path, target.astype(np.float32))
    return name


def main():
    names = NAMES.read_text().split()
    CACHE.mkdir(parents=True, exist_ok=True)

    failed = []
    with ProcessPoolExecutor(max_workers=6) as pool:  # several photos at once
        jobs = {pool.submit(build_one, n): n for n in names}
        for job in tqdm(as_completed(jobs), total=len(jobs), desc="pairs"):
            if job.exception() is not None:
                failed.append((jobs[job], repr(job.exception())))

    # split by photo, fixed seed so it is the same every time
    shuffled = sorted(names)
    random.Random(SEED).shuffle(shuffled)
    test, train = sorted(shuffled[:N_TEST]), sorted(shuffled[N_TEST:])
    SPLITS.mkdir(exist_ok=True)
    (SPLITS / "train.txt").write_text("\n".join(train) + "\n")
    (SPLITS / "test.txt").write_text("\n".join(test) + "\n")

    print(f"cached {len(names) - len(failed)}/{len(names)} pairs in {CACHE.relative_to(ROOT)}")
    print(f"split: {len(train)} train, {len(test)} test in {SPLITS.relative_to(ROOT)}/")
    for name, error in failed:
        print("FAILED", name, error)


if __name__ == "__main__":
    main()
