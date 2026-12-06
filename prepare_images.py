import numpy as np
import cv2
import tifffile
from change_color_space import PROPHOTO_TO_SRGB_MATRIX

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

if __name__ == "__main__":
    expert = load_expert("data/fivek/expert_c/a0357-NKIM_030.tif")
    print(expert.shape, expert.dtype, expert.min(), expert.max())
    out = (expert * 255).astype(np.uint8)
    cv2.imwrite("assets/expert_c.png", out[:, :, ::-1])