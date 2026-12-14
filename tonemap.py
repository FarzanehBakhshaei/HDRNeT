import numpy as np

def exposure(img: np.ndarray) -> np.ndarray:
    """scale the pixels color so their log_average brightness is midgrey (0.18)"""
    log_average = np.exp(np.mean(np.log(img + 1e-6))) # geometry mean, so a few big numbers dont increase the whole mean too much
            # 1e-6: equal to 0.000001. Added because np.log(0) is minus infinity, and a single black pixel would turn the whole average into 0. Adding such a tiny number avoids that without changing any real pixel much
    out_img = img * (0.18/log_average) # we want to change the typical color to 0.18 which is mid grey
    return out_img

# two baselines: clip and Reinhard:
def clip_tonemap(img: np.ndarray) -> np.ndarray:
    """1st baseline: clip after exposure to [0,1], then gamma"""
    out_img = exposure(img)
    out_img = np.clip(out_img, 0, 1)
    out_img = out_img ** (1/2.2) # linear to gamma (for display)
    return out_img

def reinhard_tonemap(img: np.ndarray) -> np.ndarray:
    """2nd baseline: reinhard. exposure, then x/(1+x) to smooth the too brights below 1 and almost dont touch the darks, then gamma"""
    out_img = exposure(img)
    out_img = out_img / (out_img + 1)
    out_img = out_img ** (1/2.2)
    return out_img

if __name__=="__main__":
    import cv2
    my_isp_img = np.load("data/cache/a0357-NKIM_030_input.npy")
    expert_img = np.load("data/cache/a0357-NKIM_030_target.npy")
    clipped = clip_tonemap(my_isp_img)
    reinhard = reinhard_tonemap(my_isp_img)
    print(clipped.shape)
    clipped = (clipped * 255).astype(np.uint8)[:,:, ::-1] # flip RGB to BGR with ::-1
    reinhard = (reinhard * 255).astype(np.uint8)[:,:, ::-1]
    cv2.imwrite("assets/clip_tonemap.png", clipped)
    cv2.imwrite("assets/reinhard_tonemap.png", reinhard)

