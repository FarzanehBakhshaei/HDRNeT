import numpy as np



# M1: linear ProPhoto RGB -> XYZ (D50)
M1 = np.array([[0.7976749, 0.1351917, 0.0313534],
               [0.2880402, 0.7118741, 0.0000857],
               [0.0,       0.0,       0.8252100]])

# M2: Bradford chromatic adaptation, XYZ (D50) -> XYZ (D65)
M2 = np.array([[ 0.9555766, -0.0230393,  0.0631636],
               [-0.0282895,  1.0099416,  0.0210077],
               [ 0.0122982, -0.0204830,  1.3299098]])

# M3: XYZ (D65) -> linear sRGB
M3 = np.array([[ 3.2404542, -1.5371385, -0.4985314],
               [-0.9692660,  1.8760108,  0.0415560],
               [ 0.0556434, -0.2040259,  1.0572252]])

# 
M = M3 @ M2 @ M1
print(np.round(M, 4))
print("row sums: ", M.sum(axis=1))

# grey pixel test
pixel = np.array([0.5, 0.5, 0.5])
print("grey in -> out:", M @ pixel)