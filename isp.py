import numpy as np
import rawpy

def normalize_raw(raw) -> np.ndarray:
    """ sensors numbers -> [0, 1]"""
    x = raw.raw_image_visible
    x = x.astype(np.float32) # uint16 to float32
    black = float(np.mean(raw.black_level_per_channel)) # float because MPS doesn't support float64 
    white = float(np.mean(raw.camera_white_level_per_channel))
    x = (x - black) / (white - black) # normalize: Every camera has different black and white levels, but we want all images on the same scale: 0 = no light, 1 = full
    x = np.clip(x, 0, 1) # in case it goes negative
    return x


if __name__=="__main__": # test. so run this only when I start this file directly
    raw = rawpy.imread("data/fivek/dng/a0357-NKIM_030.dng")
    print("black: ", raw.black_level_per_channel,
          "\nwhite: ", raw.camera_white_level_per_channel)
    x = normalize_raw(raw)
    print(x.shape, x.dtype, x.min(), x.max())

