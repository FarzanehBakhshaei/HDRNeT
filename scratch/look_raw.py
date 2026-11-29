import rawpy
import numpy as np

raw_file = rawpy.imread("data/fivek/dng/a0357-NKIM_030.dng")
print("shape:", raw_file.raw_image_visible.shape)
print("color description: ", raw_file.color_desc)
print("raw pattern: ", raw_file.raw_pattern)
desc = raw_file.color_desc.decode() # color desc as normal string
print("raw pattern in rgb: ")
for row in raw_file.raw_pattern:
    line = ""
    for i in row:
        line = line + desc[i] + " "
    print([line])