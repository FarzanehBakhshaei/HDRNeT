import numpy as np
import cv2
import tifffile
from change_color_space import PROPHOTO_TO_SRGB_MATRIX
from dng_tags import read_dng_crop
import rawpy
import isp

def load_expert(image_path: str) -> np.ndarray:
    """reads Expert C's ProPhoto TIFF and converts it into the sRGB colour space and gamma the same form as our pipeline's final output, so later the two can be compared pixel by pixel."""
    #img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED) # keep 6 bit
    #img = img[:, :, ::-1] # BGR to RGB
    img = tifffile.imread(image_path)
    img = np.float32(img) / 65535   # 16 bit per channel ProPhoto RGB color space, 2^16 - 1 = 65535
    img = img ** 1.8    # ^1.8 is for decoding ProPhotoGamma -> linearProphoto by darkening it
    img = img @ PROPHOTO_TO_SRGB_MATRIX.T # linearProPhoto to srgb using xyzs & bradford
    img = np.clip(img, 0, 1) # ProPhoto can hold high saturated colours that sRGB can't show
    img = img ** (1/2.2) # Encodes sRGB gamma. linear to Gamma for displays
    return img


def crop_to_expert(rgb: np.ndarray, origin, size) -> np.ndarray:
    """cuts the demosaiced image down to the same area of the scene that Expert C's photo shows. 
    The DNG file stores that area as a crop tag. Our image has a few extra pixels at the edges. 
    The reolution missmatch of our image and expert C's image will be fixed in another func. """
    x, y = origin
    w, h = size
    rgb = rgb[y//2:(y+h)//2, x//2:(x+w)//2] # halved because of the binning
    return rgb


if __name__ == "__main__":
    expert = load_expert("data/fivek/expert_c/a0357-NKIM_030.tif")
    print(expert.shape, expert.dtype, expert.min(), expert.max())
    out = (expert * 255).astype(np.uint8)
    cv2.imwrite("assets/expert_c.png", out[:, :, ::-1])

    raw = rawpy.imread("data/fivek/dng/a0357-NKIM_030.dng")
    rgb = isp.demosaic(isp.normalize_raw(raw), raw.raw_pattern)
    origin, size = read_dng_crop("data/fivek/dng/a0357-NKIM_030.dng")
    print("cropped:", crop_to_expert(rgb, origin, size).shape) # should be halved because of binning