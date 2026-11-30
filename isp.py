import numpy as np
import rawpy
import cv2 #OpenCV

def normalize_raw(raw) -> np.ndarray:
    """ sensors numbers -> [0, 1]"""
    x = raw.raw_image_visible
    x = x.astype(np.float32) # uint16 to float32
    black = float(np.mean(raw.black_level_per_channel)) # float because MPS doesn't support float64 
    white = float(np.mean(raw.camera_white_level_per_channel))
    x = (x - black) / (white - black) # normalize: Every camera has different black and white levels, but we want all images on the same scale: 0 = no light, 1 = full
    x = np.clip(x, 0, 1) # in case it goes negative
    return x

def demosaic(x: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    """"""
    height, width = x.shape
    even_h = (height // 2) * 2 # to round down to an even number
    even_w = (width // 2) * 2
    x = x[:even_h, :even_w] # drop the last row/column if odd dimension, so no half-blocks are left
    greens = []
    for i in range(2):
        for j in range(2):
            pixels_in_this_mosaics_corner = x[i::2, j::2] # every pixel at corner position similar to x[i,j]
            color = pattern[i, j]
            if color == 0:
                reds = pixels_in_this_mosaics_corner
            elif color == 2:
                blues = pixels_in_this_mosaics_corner
            else:
                greens.append(pixels_in_this_mosaics_corner) # 1 and 3 for green   

    green = (greens[0] + greens[1])/2.0
    rgb = np.stack([reds, green, blues], axis=-1) # put the new dimension last, which gives (1301, 1954, 3)     
    return rgb


if __name__=="__main__": # test. so run this only when I start this file directly
    raw = rawpy.imread("data/fivek/dng/a0357-NKIM_030.dng")
    print("black: ", raw.black_level_per_channel,
          "\nwhite: ", raw.camera_white_level_per_channel)
    x = normalize_raw(raw)
    rgb = demosaic(x, raw.raw_pattern)
    #print("reds:", reds.shape, "greens:", greens[0].shape, "blues:", blues.shape)    
    print("rgb: ", rgb.shape, rgb.dtype)
    output = (rgb*255).astype(np.uint8) # unit8 because 16 bits is too large for our scale
    cv2.imwrite("assets/phase2_demosaic.png", output[:, :, ::-1]) # flip RGB to BGR with ::-1
    print(x.shape, x.dtype, x.min(), x.max())

