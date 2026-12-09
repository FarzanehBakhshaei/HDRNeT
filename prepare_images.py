import numpy as np
import cv2
import tifffile
from change_color_space import PROPHOTO_TO_SRGB_MATRIX
from dng_tags import read_dng_crop
import rawpy
import isp

def load_expert(image_path: str) -> np.ndarray:
    """reads Expert C's ProPhoto TIFF and converts it into the sRGB colour space and gamma the same form as my pipeline's final output, so later the two can be compared pixel by pixel."""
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
    The DNG file stores that area as a crop tag. My image has a few extra pixels at the edges. 
    The resolution mismatch of my image and expert C's image will be fixed in another func. """
    x, y = origin
    w, h = size
    rgb = rgb[y//2:(y+h)//2, x//2:(x+w)//2] # halved because of the binning
    return rgb

def resize_pairs(myImage: np.ndarray, expertImg: np.ndarray, length: int=512):
    """shrinks both my isp output image and expert C's image by interpolating using cv2.INTER_AREA which averages all the pixels into one pixel."""
    h, w = expertImg.shape[:2]
    scale = length / max(h, w) # 512/3888 = 0.13
    size = (round(w*scale), round(h*scale))
    myImage_small = cv2.resize(myImage, size, interpolation=cv2.INTER_AREA)
    expertImg_small = cv2.resize(expertImg, size, interpolation=cv2.INTER_AREA)
    return myImage_small, expertImg_small

def make_pair(name: str):
    """runs my ISP on the DNG and loads Expert C, both resized; then returns them"""
    expert = load_expert(f"data/fivek/expert_c/{name}.tif")
    
    raw = rawpy.imread(f"data/fivek/dng/{name}.dng")
    # crop, orient, resize
    img = isp.demosaic(isp.normalize_raw(raw), raw.raw_pattern)
    origin, size = read_dng_crop(f"data/fivek/dng/{name}.dng")
    cropped = crop_to_expert(img, origin, size)    
    img = isp.white_balance(cropped, raw.camera_whitebalance)
    img = isp.camera_to_srgb(img, raw.color_matrix)
    img = isp.orient(img, raw.sizes.flip)
    img_small, expert_small = resize_pairs(img, expert)
    
    return img_small, expert_small

if __name__ == "__main__":
    expert = load_expert("data/fivek/expert_c/a0357-NKIM_030.tif")
    print(expert.shape, expert.dtype, expert.min(), expert.max())
    expert_to_png = (expert * 255).astype(np.uint8)
    expert_to_png = cv2.resize(expert_to_png, (1301, 1954))
    cv2.imwrite("assets/expert_c.png", expert_to_png[:, :, ::-1])

    raw = rawpy.imread("data/fivek/dng/a0357-NKIM_030.dng")
    rgb = isp.demosaic(isp.normalize_raw(raw), raw.raw_pattern)
    origin, size = read_dng_crop("data/fivek/dng/a0357-NKIM_030.dng")
    cropped = crop_to_expert(rgb, origin, size)
    print("cropped:", cropped.shape) # should be halved because of binning

    rgb = isp.white_balance(cropped, raw.camera_whitebalance)
    rgb = isp.camera_to_srgb(rgb, raw.color_matrix)
    rgb = isp.orient(rgb, raw.sizes.flip)
    img_small, expert_small = resize_pairs(rgb, expert)
    print("resized:", img_small.shape, expert_small.shape)

    img_s, expert_s = make_pair("a0357-NKIM_030")
    print("make_pair: ", img_s.shape, expert_s.shape)