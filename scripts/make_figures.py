"""makes the README figures for data cleaning. run from the project folder: python scripts/make_figures.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
import rawpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so the project files below can be imported

import isp
from dng_tags import read_dng_crop
from prepare_images import load_expert

# output names: change them here
ORIENTATION_FIGURE = ROOT / "assets/data_cleaning_orientation_mismatch.jpg"
CROP_FIGURE = ROOT / "assets/dng_crop_area.jpg"


def isp_image(raw):
    """runs the mini ISP (without crop and orientation). linear sRGB, (H, W, 3)."""
    rgb = isp.demosaic(isp.normalize_raw(raw), raw.raw_pattern)
    rgb = isp.white_balance(rgb, raw.camera_whitebalance)
    return isp.camera_to_srgb(rgb, raw.color_matrix)


def to_bgr8(rgb, brighten=1.0):
    """linear float RGB -> 8-bit BGR with a quick gamma, only for viewing."""
    rgb = np.clip(rgb * brighten, 0, 1) ** (1 / 2.2)
    return (rgb * 255).astype(np.uint8)[:, :, ::-1].copy()


def resize_to_height(img, height):
    return cv2.resize(img, (int(height * img.shape[1] / img.shape[0]), height))


def orientation_figure(name="a2165-LS051026_day_3_arrive46"):
    """our ISP output (rotated by the RAW flag) next to Expert C: the flag says upright, Expert C rotated it by hand."""
    raw = rawpy.imread(str(ROOT / f"data/fivek/dng/{name}.dng"))
    ours = to_bgr8(isp.orient(isp_image(raw), raw.sizes.flip))
    expert = (load_expert(str(ROOT / f"data/fivek/expert_c/{name}.tif")) * 255).astype(np.uint8)[:, :, ::-1]

    height = 500
    gap = np.full((height, 20, 3), 255, np.uint8)
    figure = cv2.hconcat([resize_to_height(ours, height), gap, resize_to_height(expert, height)])
    cv2.imwrite(str(ORIENTATION_FIGURE), figure)


def crop_figure(name="a0357-NKIM_030"):
    """the DNG crop area as a red rectangle, plus the bottom-right corner zoomed in."""
    dng = str(ROOT / f"data/fivek/dng/{name}.dng")
    raw = rawpy.imread(dng)
    (x, y), (w, h) = read_dng_crop(dng)
    img = to_bgr8(isp_image(raw), brighten=1.5)
    left, top, right, bottom = x // 2, y // 2, (x + w) // 2, (y + h) // 2  # half size because of binning
    H, W = img.shape[:2]

    # whole image at half size, crop area in red
    full = cv2.resize(img, (W // 2, H // 2))
    cv2.rectangle(full, (left // 2, top // 2), (right // 2, bottom // 2), (0, 0, 255), 2)

    # bottom-right corner, every pixel shown as a 12x12 square
    zoom, zoom_h, zoom_w = 12, 30, 50
    corner = cv2.resize(img[H - zoom_h:, W - zoom_w:], (zoom_w * zoom, zoom_h * zoom), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(corner, (0, 0), ((right - (W - zoom_w)) * zoom, (bottom - (H - zoom_h)) * zoom), (0, 0, 255), 3)
    cv2.putText(corner, "bottom-right corner, 12x", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    below = np.zeros((full.shape[0] - corner.shape[0], corner.shape[1], 3), np.uint8)
    cv2.imwrite(str(CROP_FIGURE), cv2.hconcat([full, cv2.vconcat([corner, below])]))


if __name__ == "__main__":
    orientation_figure()
    crop_figure()
    print("saved:", ORIENTATION_FIGURE.name, CROP_FIGURE.name)
