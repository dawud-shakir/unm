# directory import
from pathlib import Path

IMAGE_DIR = Path(__file__).parent / "images"
# IMAGE_DIR.mkdir(exist_ok=True)

def _find_file_case_insensitive(directory, name: str, exts=(".png", ".jpg", ".jpeg", ".tif")):
    rel = Path(str(name).replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("name must be a relative path under IMAGE_DIR")

    directory = Path(directory)
    current = directory

    for part in rel.parts[:-1]:
        match = next(
            (p for p in current.iterdir() if p.is_dir() and p.name.casefold() == part.casefold()),
            None,
        )
        if match is None:
            msg = f"Directory '{part}' not found under {current!s} (case-insensitive)."
            raise FileNotFoundError(msg)
        current = match

    target = rel.parts[-1]
    target_path = Path(target)

    if target_path.suffix:
        match = next(
            (
                p
                for p in current.iterdir()
                if p.is_file()
                and p.name.casefold() == target.casefold()
                and p.suffix.lower() in exts
            ),
            None,
        )
    else:
        target_cf = target.casefold()
        match = next(
            (
                p
                for p in current.iterdir()
                if p.is_file()
                and p.suffix.lower() in exts
                and p.stem.casefold() == target_cf
            ),
            None,
        )

    if match is not None:
        return str(match)

    msg = f"File named '{name}' not found in {directory!s} (case-insensitive)."
    raise FileNotFoundError(msg)

from PIL import Image
import numpy as np

def get_image(name: str, grayscale=False):
    img = Image.open(_find_file_case_insensitive(IMAGE_DIR, name))
    if grayscale:
        img = img.convert("L")
    return np.array(img)

# Normalize [0, 1]
def normalize(arr, bits=8):
    return arr.astype(np.float32) / 2.0**bits


# RGB -> Grayscale
def rgb_to_gray(rgb):
    # return arr.mean(axis=2)
        
    """ Turn a 3-channel image into a 1-channel image """

    # Perceptual (luminosity) formula:
    # gray = 0.2989·R + 0.5870·G + 0.1140·B

    # compute luminance from uint8 RGB (values already in 0-255)
    weights = [0.2989, 0.5870, 0.1140]
    gray = rgb[..., :3].astype(np.float64).dot(weights)
    return gray.astype(np.uint8)

def gray_to_bin(gray, threshold=0):
    bin = gray > threshold
    return bin

def rgba_to_rgb(rgba):
    # if rgba.shape[2] > 3:
        # if image is png with alpha
        # alpha (mixing weight): I = alpha*I_foreground + (1-alpha)*I_background
    return rgba[..., :3]  
    
def rgba_to_gray(rgba):
    rgb = rgba_to_rgb(rgba)
    gray = rgb_to_gray(rgb)
    return gray


def rgb_to_bin(rgb, threshold=0):
    gray = rgb_to_gray(rgb)
    bin = gray > threshold
    return bin.astype(np.uint8)

def rgba_to_bin(rgba, threshold=0):
    gray = rgba_to_gray(rgba)
    bin = gray > threshold
    return bin.astype(np.uint8)


def adjust_brightness(img, value):
    # Usage:
    # bright_img = adjust_brightness(img, value=20)
    # dark_img = adjust_brightness(img, value=-20)


    # Convert to 32-bit to prevent overflow
    # Add value to every color
    out = img.astype(np.int32) + int(value)
    # Clip [0, 255]
    out[out > 255] = 255
    out[out < 0] = 0
    # Convert back to 8-bit type
    return out.astype(np.uint8)


# implement translation, rotation, scaling, shear, mirror here
def translation(tx, ty):
    return np.array([
        [1, 0, tx],
        [0, 1, ty],
        [0, 0, 1]
    ])

def rotation(theta):
    return np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta), np.cos(theta), 0],
        [0, 0, 1]
    ])

def scaling(sx, sy):
    return np.array([
        [sx, 0, 0],
        [0, sy, 0],
        [0, 0, 1]
    ])

def shear(sh_x, sh_y):
    return np.array([
        [1, sh_x, 0],
        [sh_y, 1, 0],
        [0, 0, 1]
    ])

# About the x-axis: set theta to 0
# About the y-axis: set theta to pi/2
def mirror(theta):
    return np.array([
        [np.cos(2*theta), np.sin(2*theta), 0],
        [np.sin(2*theta), -np.cos(2*theta), 0],
        [0, 0, 1]
    ])
####################################################################
def warp_forward(img, T):
    H, W, C = img.shape
    out = np.zeros_like(img)
    
    for ys in range(H):
        for xs in range(W):
            dst = T @ np.array([xs, ys, 1])   # 1 is the scale/weight
            xd = int(round(dst[0]))
            yd = int(round(dst[1]))

            if 0 <= xd < W and 0 <= yd < H:
                out[yd, xd] = img[ys, xs]

    return out

def warp_backward(img, T):
    H, W, C = img.shape
    out = np.zeros_like(img)

    T_inv = np.linalg.inv(T)

    for yd in range(img.shape[0]):
        for xd in range(img.shape[1]):
            dst = np.array([xd, yd, 1])   # 1 is the scale/weight
            
            src = T_inv @ dst
            xs = src[0]
            ys = src[1]

            if 0 <= xs < W and 0 <= ys < H:
                out[yd, xd] = img[int(ys), int(xs)]

    return out

def center_transform(T, W, H):
    return translation(W / 2, H / 2) @ T @ translation(-W / 2, -H / 2)

####################################################################

####### BONUS question ##################################
def warp_backward_vectorized(img, T):
    H, W, C = img.shape

    # xd, yd = np.meshgrid(np.arange(W), np.arange(H), indexing='xy')
    yd, xd = np.indices((H, W))     # a grid of indicies

    out = np.zeros_like(img)
    T_inv = np.linalg.inv(T)

    # Flatten indicies and add a row of ones, making it a 3-by-(H * W) matrix where each column is a homogeneous coord
    dst = np.vstack((xd.flatten(), yd.flatten(), np.ones(np.prod(yd.shape))))

    src = T_inv @ dst

    # Nearest neighbors rounding
    xs = np.round(src[0])
    ys = np.round(src[1])

    # Back to H-by-W
    xs = xs.reshape(H, W)   # H x W
    ys = ys.reshape(H, W)   # H x W

    # Convert to integers independantly so negative decimals aren't mapped, eg, int(-0.2) = 0
    xi = xs.astype(np.int64)
    yi = ys.astype(np.int64)

    # Create a mask in-bound coords and indicies (valid == 1)
    in_bounds = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H) & (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H) # mask is W x H

    out[in_bounds] = img[yi[in_bounds], xi[in_bounds]] 
    return out

# ----------------------------------------------------------------------------
# Filters
# ----------------------------------------------------------------------------

from numpy.lib.stride_tricks import sliding_window_view

def median_filter_grayscale(image, k, pad_mode="constant"):   # defaults to constant_values=0
    pad = k // 2
    padded = np.pad(image, pad, mode=pad_mode)  
    
    # windows shape: (H, W, k, k)
    windows = sliding_window_view(padded, (k, k))
    return np.median(windows, axis=(-1, -2)).astype(np.uint8)

# example
# out = median_filter(img, k=3)

def median_filter(image, k, pad_mode='constant'):   # defaults to constant_values=0
    if image.ndim == 2:
        return median_filter_grayscale(image, k, pad_mode)
    
    pad = k // 2
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode=pad_mode)  
    
    # Slide a k×k window across the height and width dimensions only
    windows = sliding_window_view(padded, (k, k), axis=(0, 1))
    # windows shape: (H+pad, W+pad, 3, k, k)

    out = np.median(windows, axis=(-1, -2)).astype(np.uint8)    # last and second-to-last axis (the kxk window)
    # out shape: (H+pad, W+pad, 3)

    # optional: return same dtype as input
    # if np.issubdtype(image.dtype, np.integer):
    #     out = np.rint(out).astype(image.dtype)  # rint + astype = true rounding

    return out

# example
# img = np.random.randint(low=0, high=255, size=(100, 100, 3))
# plt.imshow(median_filter_rgb(img, k=3))

# ---------------------------------
# Gaussian blur (separable)
# ---------------------------------
def gaussian_kernel_1d(sigma: float, radius: int):
    x = np.arange(-radius, radius + 1)
    g = np.exp(-(x ** 2) / (2 * sigma**2))
    return g / g.sum()

def gaussian_kernel_2d(sigma: float, radius: int):
    g = gaussian_kernel_1d(sigma, radius)
    return np.outer(g, g)   # outer product

def gaussian_blur(img: np.ndarray, sigma: float = 1.0):
    if img.ndim == 3:
        # handle rgb
        out = np.zeros_like(img, dtype=np.float64)
        out[:, :, 0] = gaussian_blur(img[:, :, 0], sigma)
        out[:, :, 1] = gaussian_blur(img[:, :, 1], sigma)
        out[:, :, 2] = gaussian_blur(img[:, :, 2], sigma)

        # Return image as a [0, 1] float
        # return (out / 255.0)

        # Return image as a [0, 255] uint8
        return out.astype(np.uint8)
    else:
        radius = int(3 * sigma)
        g = gaussian_kernel_1d(sigma, radius)

        # blur rows
        tmp = np.zeros_like(img, dtype=np.float64)
        for y in range(img.shape[0]):
            tmp[y, :] = np.convolve(img[y, :], g, mode="same")

        # blur cols
        out = np.zeros_like(tmp)
        for x in range(img.shape[1]):
            out[:, x] = np.convolve(tmp[:, x], g, mode="same")

        # Normalize to [0, 1]
        # return np.clip(out / 255.0, 0, 1)

        # Clip to [0 255]
        return np.clip(out, 0, 255) # this is not necessary since gaussian kernel is normalized [0, 1]--it's good practice
    
# ----------------------------------------
# Bilateral Gaussian blur (not separable)
# ----------------------------------------
import matplotlib.pyplot as plt

def bilateral_gaussian_blur(image, sigma_s=1.0, sigma_r=1.0):
    if image.ndim > 2:
        out = np.zeros_like(image)
        out[:, :, 0] = bilateral_gaussian_blur(image[:, :, 0], sigma_s, sigma_r)
        out[:, :, 1] = bilateral_gaussian_blur(image[:, :, 1], sigma_s, sigma_r)
        out[:, :, 2] = bilateral_gaussian_blur(image[:, :, 2], sigma_s, sigma_r)
        
        if image.ndim == 4:
            # if image is png with alpha
            # alpha (mixing weight): I = alpha*I_foreground + (1-alpha)*I_background
            out[:, :, 3] = image[:, :, 3]  

        return out
    
    k = 2 * int(np.ceil(3*sigma_s)) + 1                       # sigma_r is in intensity space, not spatial space
    radius = k//2

    x_mesh, y_mesh = np.meshgrid(np.arange(-radius, radius+1), 
                                 np.arange(-radius, radius+1),
                                 indexing='xy')
    image_float = image.astype(np.float64)  

    G_s = np.exp(-((x_mesh**2 + y_mesh**2)/(2*sigma_s**2)))   # spatial: how close?

    padded = np.pad(image_float, radius, mode="constant")

    out = np.zeros_like(image, dtype=np.float64)

    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            
            patch = padded[y:y+k, x:x+k]
            
            diff = patch - image_float[y, x]
            G_r = np.exp(-((diff**2)/(2*sigma_r**2)))       # range (intensity): how similar?
            W = G_s * G_r
            
            # Not convolution: no kernel flip [h(x) = h(-x) anyway]              
            
            out[y, x] = (patch * W).sum() / W.sum()


    return np.rint(out).clip(0, 255).astype(np.uint8)   

dummy=0

# Resize
def gaussian_pyramid(rgb, levels, sigma=1.0):
    level_img = rgb.copy()

    for _ in range(levels + 1):
        # blur to reduce aliasing
        level_img = gaussian_blur(level_img, sigma)

        # subsample
        level_img = level_img[::2, ::2, :]

    return level_img.astype(np.uint8)

"""
quarter_img = gaussian_pyramid(np.ones((64, 64)), 2, sigma=np.sqrt(4.0))
"""

# ncc generates a score map with the same dimension as src
# each cell contains the score value for that particular coordinate
def ncc(src, template):
    sh, sw = src.shape
    th, tw = template.shape
    # insert your code

    # padding
    # padded_img = xxxx

    padded_img = np.pad(src, ((th//2, th//2), (tw//2, tw//2)), mode='constant') # pad with zeros


    # Note: you might have to convert color value to float for math
    padded_img = padded_img.astype(np.float32)
    tmp = template.astype(np.float32)


    # The result size after padding matches the original image size
    res_h, res_w = src.shape
    score_map = np.zeros((res_h, res_w))

    # For small templates, sliding_window_view + vectorized ops are faster.
    # For large templates, the windows array (H * W * th * tw) is memory bound,
    # and the loops become (much) faster.
    # windows = np.lib.stride_tricks.sliding_window_view(padded_img, window_shape=(th, tw), axis=(0, 1))
    # score_map = np.sum(windows * template, axis=(-1, -2)) / (np.sqrt(np.sum(windows**2, axis=(-1, -2)) * np.sum(template**2)))

    # sliding window process
    for y in range(res_h):
        for x in range(res_w):
            # extract the region of interest from the padded image
            patch = padded_img[y:y+th, x:x+tw]

            score_map[y, x] = np.sum(patch * tmp) / (np.sqrt(np.sum(patch**2) * np.sum(tmp**2)))

    return score_map

"""
main_image = adjust_brightness(img, 20)

# template: crop the face from the original Lenna image
template = img[249:377, 245:364]

# convert main_image and template to grayscale
main_image = cv2.cvtColor(main_image, cv2.COLOR_BGR2GRAY)
template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

# get score_map by ncc
score_map = ncc(main_image, template)

# Find the best match coordinates
y, x = np.unravel_index(np.argmax(score_map), score_map.shape)

kernel, w = template.shape
top_left = (x - w//2, y - kernel//2)
bottom_right = (x + w//2, y + kernel//2)

# Visualize the matching box on top of the main image
output = cv2.cvtColor(main_image, cv2.COLOR_GRAY2BGR)
cv2.rectangle(output, top_left, bottom_right, (0, 255, 0), 2)

# Visualize the scoremap that is calculated from NCC
heatmap = visualize_scoremap(score_map)
# cv2_imshow(heatmap)
# cv2_imshow(output)
plt.subplot(1, 2, 1).imshow(heatmap)
plt.subplot(1, 2, 2).imshow(output)
plt.show()
"""

# TODO: Finish it !

# def match_template(image, template, threshold=1.0):
#     best_score = -np.inf
#     best_loc = None
#     best_scale = None

#     th, tw = template.shape
#     levels = [1, 2, 3, 4]
#     for level in levels:
#         image_scaled = gaussian_pyramid(image_scaled, 1)    # blur and resize by 1/2
        
#         sh, sw = image_scaled.shape
        
#         # Return if scaled image becomes smaller than template image
#         if sh < th or sw < tw:
#             return None


#         # Pixel-by-pixel score
#         score_map = ncc(image_scaled, template)
        
#         # Find the best match coordinates
#         y, x = np.unravel_index(np.argmax(score_map), score_map.shape)
#         high_score = np.max(score_map)

#         if high_score > best_score:
#             best_score = high_score
#             best_loc = (y, x)
#             best_level = level

#     print()
#     best_score = -np.inf
#     best_loc = None
#     best_scale = None

#     for scale in scales:
#         I_s = gaussian_blur(I)
#         I_s = resize(I, scale)

#         score_map = match_template(I_s, T)

#         s, loc = max_score_and_location(score_map)

#         if s > best_score:
#             best_score = s
#             best_loc = loc
#             best_scale = scale

#     if best_scale is None or best_score < threshold:
#         return None
#     else
    
#         x_s, y_s = best_loc_scaled
#         h, w = template.shape

#         x = x_s / best_scale
#         y = y_s / best_scale
#         W_box = w / best_scale
#         H_box = h / best_scale
    
#         report_match(best_loc, best_scale, best_score)
#     else:
#         report_no_match()



##############