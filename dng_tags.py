import tifffile


def read_dng_crop(dng_path: str):
    """reads the DNG crop tags: the image area Expert C's TIFF shows. returns (x, y), (w, h). runs before orientation."""
    with tifffile.TiffFile(dng_path) as tif:
        raw_image = tif.pages[0].pages[0]  # a DNG holds a small preview image and, inside it, the raw image
        origin = raw_image.tags["DefaultCropOrigin"].value  # e.g. (10, 1, 5, 1) means x = 10/1, y = 5/1
        size = raw_image.tags["DefaultCropSize"].value  # e.g. (3888, 1, 2592, 1) means w = 3888/1, h = 2592/1

    x = int(origin[0] / origin[1])  # pixels from the left
    y = int(origin[2] / origin[3])  # pixels from the top
    width = int(size[0] / size[1])
    height = int(size[2] / size[3])
    return (x, y), (width, height)
