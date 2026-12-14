# HDRNet as the tone-mapping stage of a mini camera Image Signal Processor (ISP)

This is my simplified implementation of HDRNet, used as the tone-mapping stage of a small camera pipeline:

RAW (DNG) -> mini ISP -> linear RGB -> HDRNet -> display image

**Paper:** [Deep Bilateral Learning for Real-Time Image Enhancement](https://groups.csail.mit.edu/graphics/hdrnet/)
by Michaël Gharbi, Jiawen Chen, Jonathan T. Barron, Samuel W. Hasinoff and Frédo Durand (SIGGRAPH 2017).

The method and the dataset are theirs. If you want the reference implementation, see the authors' code:
https://github.com/google/hdrnet

HDRNet learns how a photo should look (brightness, contrast, shadows and highlights) from example pairs (pair of RAW photo and Expert C's edit of that photo) instead of classical tone mapping with a hand-written formula. It predicts local colour adjustments at low resolution and applies them to the full-resolution image, which makes it fast enough for phones.

I'm developing and training on a MacBook (Apple M4 Pro) using PyTorch's MPS backend.

Still a work in progress.


### Phase 1: Data
I use [MIT-Adobe FiveK](https://data.csail.mit.edu/graphics/fivek/) (Bychkovsky et al., CVPR 2011): 5000 RAW photos, each retouched by 5 photographers.
I picked 200 random photos and the edits of Expert C (one of the 5 photographers), as in the HDRNet paper. One photographer means one consistent style to learn.
The expert edits are 16-bit TIFFs in ProPhoto RGB. The dataset is not included in this repo (research-use licence).

Inspecting one RAW file (a0357-NKIM_030.dng): the camera sensor gives one value per pixel, shape (2602, 3908), arranged in an RGGB Bayer pattern.


### Phase 2: Mini ISP (in progress)
- Black/white level normalisation: for that photo, the sensor reads about 1024 for no light and 13,600 when full. I map this range to [0, 1]. The per channel black levels differ by at most 4 across all 200 photos, so I used their mean.

- Demosaicing: camera sensor measures only one colour per pixel (red, green or blue, in a Bayer pattern), but an image needs all three for each pixel. Demosaicing fills in the missing colours.
I used the simplest method, 2×2 binning: each block of R, G, G, B becomes one RGB pixel, so the image becomes half the size, (2602, 3908) -> (1301, 1954, 3). It holds the R, (G+G)/2, and B values that were on that block.
Result: the image is dark (linear, no gamma), green (no white balance) and sideways (portrait photo, orientation flag not applied yet)


![Demosaiced RAW before white balance and gamma](assets/phase2_demosaic.png)



- White Balance: the sensor and the light give the image a colour tint (here green). A grey object should have equal R = G = B. So each channel is multiplied by its own multiplier, called gain, to make grey come out grey.
I used the gains the camera stored in the RAW file (as-shot white balance), with green as the reference (gain 1.0).
Result: the average colour of the image went from (R 0.11, G 0.24, B 0.19) to (R 0.244, G 0.244, B 0.246), so the green tint is gone and real colours, like the green traffic light, stay. The image is still dark (no gamma) and sideways (orientation not applied yet).

![After white balance](assets/wb.png)

- Colour matrix: the camera's red, green and blue filters overlap, so some light leaks into the wrong channel and colours look washed out. Each camera stores a 3×3 matrix (color_matrix) that removes this leak and converts the camera's own RGB into standard sRGB.
I multiply every pixel by this matrix. Each row sums to 1, so grey stays grey (the matrix does not bring back a colour tint which was solved in white balance).
Result: The sky went from grey to a purpleish. The hill is a slightly warmer brown. Overall the difference is subtle, because this scene is mostly grey, and grey doesn't change. 

![After color matrix](assets/srgb_color_space.png)

On colourful photos the effect is bigger and colours get more vivid. In following photos the flowers turn clearly purple, the sky deeper blue and the boat more orange. The images are still dark, because gamma is not applied yet.


| Demosaiced | White balanced | Colour matrix (sRGB) |
|---|---|---|
| ![](assets/phase2_demosaic_image2.png) | ![](assets/wb_image2.png) | ![](assets/srgb_color_space_image2.png) |
| ![](assets/phase2_demosaic_image3.png) | ![](assets/wb_image3.png) | ![](assets/srgb_color_space_image3.png) |
| ![](assets/phase2_demosaic_image4.png) | ![](assets/wb_image4.png) | ![](assets/srgb_color_space_image4.png) |


- Orientation: camera sensors are fixed in the camera body, so a portrait photo is saved lying on its side. The camera does not rotate the pixels; it only saves a flag in the RAW file that says how the image should be rotated. I used this flag and rotated the images.

![After orientation](assets/upright.png)


### Phase 3: Expert C targets

- Expert C's photos are saved in a different colour space than my mini ISP output (ProPhoto RGB vs sRGB). I converted them to sRGB, the same colour space as my ISP output, so the two can be compared pixel by pixel.
Result: next to each other they show what HDRNet has to learn. My output is dark (linear without considering gamma), Expert C's is bright.

| My mini ISP output (linear) | Expert C (target) |
|---|---|
| ![](assets/upright.png) | ![](assets/expert_c.png) |


### Phase 4: Classical tone mapping (clipping and Reinhard baselines)
- Tone mapping squeezes the big brightness range of a real scene into the small range which our screens can show. Classical methods use one fixed curve for every pixel (global tone mapping). Global tone mapping applies the same curve to every pixel to map the scene's brightness range into the range a screen can show. A pixel's output depends only on its own value, not on where it is or what surrounds it. Its opposite, local tone mapping can treat the same value differently depending on the neighbourhood, e.g. brighten a value in a shadow but keep it in the sky. That's what HDRNet wants to do.

For these two baselines of global tone mapping, I applied exposure: I scale the pixels colors so the average brightness of the image (using geometry mean) becomes mid-grey (0.18). Then two curves are applied to compare the baselines: clip everything to 0 and 1 (baseline 1), or Reinhard's x / (1 + x), which squeezes bright values smoothly below 1 (baseline 2). Gamma is applied last.
Result: both are much brighter than my linear ISP output. Clip blows the sky out to white; Reinhard keeps some sky detail but looks flat. One curve for all pixels can't do both, which is why HDRNet makes local decisions.

| My ISP output (linear) | Clip | Reinhard | Expert C (target) |
|---|---|---|---|
| <img src="assets/upright.png" width="170"> | <img src="assets/clip_tonemap.png" width="170"> | <img src="assets/reinhard_tonemap.png" width="170"> | <img src="assets/expert_c.png" width="170"> |
| dark: linear light, no tone mapping | brighter, but the bright sky is white and lost details | sky keeps some detail, but the image looks grey | bright, while keeping warm colours and the sky has clouds |

## Limitations
- Training on small dataset: only 200 photos (180 train / 20 test) because I am fiting the model on my loptop; the paper used thousands.
- One expert's taste: the model is trained to imitate Expert C only, so a "good" model here means "close to style of Expert C", not objectively better.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch rawpy numpy opencv-python tqdm matplotlib tifffile
git clone https://github.com/yuukicammy/mit-adobe-fivek-dataset.git third_party/mit-adobe-fivek-dataset
python scripts/download_fivek.py --n 200
```
---
Farzaneh Bakhshaei