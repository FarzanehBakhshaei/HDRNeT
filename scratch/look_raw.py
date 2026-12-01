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

# print tags for several photos
names = open("data/fivek/names.txt").read().split()
for i in range(5):
    path = "data/fivek/dng/" + names[i] + ".dng"
    raw_file = rawpy.imread(path)
    print(names[i])
    print(", black level ", raw_file.black_level_per_channel)
    print(", white level ", raw_file.camera_white_level_per_channel)
    print(", bayer pattern ", raw_file.raw_pattern)
    print(", white balance gains ", raw_file.camera_whitebalance)
    print(", orientation", raw_file.sizes.flip)

    