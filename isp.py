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
    """turns the one-colour-per-pixel Bayer mosaic into a full RGB image by collapsing every 2×2 block (R, G, G, B) into one pixel, 
    with the two greens averaged. The image becomes half the size."""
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

def white_balance(rgb: np.ndarray, wb) -> np.ndarray:
    """multiplies the red, green and blue channel of every pixel by the gains the camera stored in the RAW file, 
    so that grey things come out with R = G = B and the color tint disappears."""
    gains = np.array(wb[:3], dtype=np.float32) #For R, G, B
    rgb = rgb * gains # broadcasting
    rgb = np.clip(rgb, 0, 1)
    return rgb

def camera_to_srgb(rgb: np.ndarray, color_matrix) -> np.ndarray:
    """ multiplies every pixel by the camera's 3×3 colour matrix, 
    removing the colour that leaked between the overlapping filters 
    and translating the camera's own RGB into standard sRGB, 
    so colours look correct and vivid on a normal screen."""
    color_matrix = color_matrix[:, :3]
    rgb = rgb @ color_matrix.T # rgb is a row vector, color matrix has each channel in a column. alternatively: color_matrix @ rgb.T
    rgb = np.clip(rgb, 0, 1)
    return rgb

def orient(rgb: np.ndarray, flip: int) -> np.ndarray:
    """Rotate the image upright if the flip is 6, 5, or 3 (0 is for already upright)"""
    dic = {0:0, 6:-1, 5:1, 3:2} # to map image flip number to np rotate k times
    k = dic[flip]
    return np.rot90(rgb, k)

if __name__=="__main__": # test. so run this only when I start this file directly
    raw = rawpy.imread("data/fivek/dng/a0357-NKIM_030.dng")
    #raw = rawpy.imread("data/fivek/dng/a0432-IMG_4895.dng")
    #raw = rawpy.imread("data/fivek/dng/a1839-jmac_DSC1608.dng")
    #raw = rawpy.imread("data/fivek/dng/a0151-JI2E3955.dng")

    print("black: ", raw.black_level_per_channel,
          "\nwhite: ", raw.camera_white_level_per_channel)
    x = normalize_raw(raw)
    rgb = demosaic(x, raw.raw_pattern)
    wb_rgb = white_balance(rgb, raw.camera_whitebalance)
    srgb = camera_to_srgb(wb_rgb, raw.color_matrix)
    upright = orient(srgb, raw.sizes.flip)

    print("gains: ", raw.camera_whitebalance)
    print("white balanced rgb: ", wb_rgb.dtype, wb_rgb.mean(axis=(0, 1))) # avg per channel
    #print("reds:", reds.shape, "greens:", greens[0].shape, "blues:", blues.shape)    
    print("rgb: ", rgb.shape, rgb.dtype, srgb.mean(axis=(0, 1)))
    print("flip: ", raw.sizes.flip, " before: ", srgb.shape, " after: ", upright.shape)
    
    output = (rgb*255).astype(np.uint8) # unit8 because 16 bits is too large for our scale
    wb_output = (wb_rgb*255).astype(np.uint8)
    srgb_output = (srgb*255).astype(np.uint8)
    upright_output = (upright*255).astype(np.uint8)
    
    #cv2.imwrite("assets/phase2_demosaic.png", output[:, :, ::-1]) # flip RGB to BGR with ::-1
    #cv2.imwrite("assets/wb.png", wb_output[:, :, ::-1]) # flip RGB to BGR with ::-1
    #cv2.imwrite("assets/srgb_color_space.png", srgb_output[:, :, ::-1])
    cv2.imwrite("assets/upright.png", upright_output[:, :, ::-1])

    #cv2.imwrite("assets/phase2_demosaic_image2.png", output[:, :, ::-1]) # flip RGB to BGR with ::-1
    #cv2.imwrite("assets/wb_image2.png", wb_output[:, :, ::-1]) # flip RGB to BGR with ::-1
    #cv2.imwrite("assets/srgb_color_space_image2.png", srgb_output[:, :, ::-1])

    #cv2.imwrite("assets/phase2_demosaic_image3.png", output[:, :, ::-1]) # flip RGB to BGR with ::-1
    #cv2.imwrite("assets/wb_image3.png", wb_output[:, :, ::-1]) # flip RGB to BGR with ::-1
    #cv2.imwrite("assets/srgb_color_space_image3.png", srgb_output[:, :, ::-1])

    #cv2.imwrite("assets/phase2_demosaic_image4.png", output[:, :, ::-1]) # flip RGB to BGR with ::-1
    #cv2.imwrite("assets/wb_image4.png", wb_output[:, :, ::-1]) # flip RGB to BGR with ::-1
    #cv2.imwrite("assets/srgb_color_space_image4.png", srgb_output[:, :, ::-1])
                
    print(x.shape, x.dtype, x.min(), x.max())