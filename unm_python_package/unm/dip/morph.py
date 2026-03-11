# morph.py

# 7-1 Morphology

# Opening
    # ‣removes small bright details
    # ‣keeps broader dark/background structure

# Closing
    # ‣removes small dark details
    # ‣fills little dark valleys / gaps / holes

import numpy as np

############################################################################################
### Otsu's method to find the best threshold between background and foreground pixels

def otsu(gray: np.ndarray, n_bins=256):
    assert gray.ndim == 2, 'not single-channeled'
    
    # 1) Histogram of pixel intensities
    gmin, gmax = gray.min(), gray.max()

    if gmin >= 0 and gmax <= 1:
        bin_range = (0.0, 1.0)
    elif gmin >= 0 and gmax <= 255:
        bin_range = (0.0, 255.0)
    else:
        bin_range = (float(gmin), float(gmax))

    print("bin_range:", bin_range)
    # Histogram
    bins, edges = np.histogram(gray, bins=n_bins, range=bin_range)
    centers = (edges[:-1] + edges[1:]) / 2.0
    
    # Total number of pixels 
    N = gray.shape[0] * gray.shape[1]                     

    # 2) Convert bins to probabilites
    p = bins / N

    # 3) Test for best threshold (the one with the highest variance between classes)
    best_threshold = None

    
    # Between class variance for each threshold bin
    𝜎_2 = np.zeros((n_bins), dtype=np.float32) 

    for t in range(0, 255):                 # With T as the threshold...
    
        class_0 = np.arange(0, t+1)         # bins[0, 1, ..., T]
        class_1 = np.arange(t+1, n_bins)    # bins[T + 1, ..., n_bins]

        # Class probabilities
        ω0 = np.sum(p[class_0])      #   weight/probability of background pixels
        ω1 = 1.0 - ω0           #   weight/probability of foreground pixels
        
        # Skip empty thresholds that do not actually split the data into two groups
        if ω0 == 0 or ω1 == 0:
            continue

        # Class means (weighted average of PIs)
        
        # Dividing by ω0 and ω1 to make it an (weighted) average
        # Multipying by the pixel value so higher and lower intensities are better divided

        μ0 = np.sum((centers[class_0] * p[class_0]) / ω0)           # background (p[0 ... t])
        μ1 = np.sum((centers[class_1] * p[class_1]) / ω1)           # foreground (p[t+1 ... n])
        
        # Between-class variance
        # ω0 * ω1 so that thresholds with fair splits are given priority (eg .5*.5=.25 but .1*.9=.09)
        𝜎_2[t] = ω0 * ω1 * (μ0 - μ1)**2 
        
    best_idx = 𝜎_2.argmax()
    best_threshold = centers[best_idx]
    max_var = 𝜎_2.max()
    
    return best_threshold, 𝜎_2


# def otsu(gray: np.ndarray, a=0, b=255):
#     assert gray.ndim == 2, 'not single-channeled'
    
#     # 1) Histogram of pixel intensities
#     n_bins = 256   
#     bins, _ = np.histogram(gray, bins=n_bins, range=(0, 255))   
    
#     # Total number of pixels 
#     N = gray.shape[0] * gray.shape[1]                     

#     # 2) Convert bins to probabilites
#     p = bins / N

#     # 3) Test for best threshold (the one with the highest variance between classes)
#     best_threshold = None

#     ## Store results for each threshold
#     𝜎_2 = np.zeros((n_bins), dtype=np.float32)

#     for t in range(0, 255):                 # With T as the threshold...
    
#         class_0 = np.arange(0, t+1)         # bins[0, 1, ..., T]
#         class_1 = np.arange(t+1, n_bins)    # bins[T + 1, ..., n_bins]

#         # Class probabilities
#         ω0 = np.sum(p[class_0])      #   weight/probability of background pixels
#         ω1 = 1.0 - ω0           #   weight/probability of foreground pixels
        
#         # Skip empty thresholds that do not actually split the data into two groups
#         if ω0 == 0 or ω1 == 0:
#             continue

#         # Class means (weighted average of PIs)
        
#         # Dividing by ω0 and ω1 to make it an (weighted) average
#         # Multipying by the pixel value so higher and lower intensities are better divided

#         μ0 = np.sum((class_0 * p[class_0]) / ω0)           # background (p[0 ... t])
#         μ1 = np.sum((class_1 * p[class_1]) / ω1)           # foreground (p[t+1 ... n])
        
#         # Between-class variance
#         # ω0 * ω1 so that thresholds with fair splits are given priority (eg .5*.5=.25 but .1*.9=.09)
#         𝜎_2[t] = ω0 * ω1 * (μ0 - μ1)**2 
        
#     best_threshold = 𝜎_2.argmax()
#     max_var = 𝜎_2.max()
    
#     return best_threshold, 𝜎_2


############################################################################################
### Selected elements ("masks")

def se_rect(k):
    size = (k, k) if np.ndim(k) == 0 or len(k) == 1 else k
    return np.ones(size, dtype=np.uint8)

def se_cross(k):
    size = (k, k) if np.ndim(k) == 0 or len(k) == 1 else k
    
    se = np.zeros(size, dtype=np.uint8) # binary mask (0/1)
    se[size[0] // 2, :] = 1
    se[:, size[1] // 2] = 1
    return se

def se_circle(k):
    
    size = (k, k) if np.ndim(k) == 0 or len(k) == 1 else k
    assert size[0] == size[1], "unequal radii"
    
    se = np.zeros(size, dtype=np.uint8) # binary mask (0/1)
    cy, cx = size[0] // 2, size[1] // 2
    y, x = np.ogrid[-cy:size[0]-cy, -cx:size[1]-cx]
    r = size[0] // 2
    se[x*x + y*y <= r*r] = 1
    return se

############################################################################################
### Mathematical morphological operations

def erode(src, se):
    src_bin = (src > 0).astype(np.uint8)    # convert src to binary  
    se_bin = (se > 0).astype(np.uint8)        # structuring element

    kh, kw = se_bin.shape

    pad_top = kh // 2
    pad_bottom = kh - 1 - pad_top
    pad_left = kw // 2
    pad_right = kw - 1 - pad_left

    padded = np.pad(src_bin, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="constant")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    
    # Do not include SE = 0 positions
    sel = se_bin.astype(bool)       
    
    return np.all(windows[..., sel] == 1, axis=-1).astype(np.uint8)

def dilate(src, se):
    src_bin = (src > 0).astype(np.uint8)    # convert src to binary  
    se_bin = (se > 0).astype(np.uint8)        # structuring element

    kh, kw = se_bin.shape

    pad_top = kh // 2
    pad_bottom = kh - 1 - pad_top
    pad_left = kw // 2
    pad_right = kw - 1 - pad_left

    padded = np.pad(src_bin, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant')
    
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))

    # Do not include SE = 0 positions
    sel = se_bin.astype(bool)
    
    return np.any(windows[..., sel] == 1, axis=-1).astype(np.uint8)

def open(src, se):
    # A ∘ B = (A ⊖ B) ⊕ B
    return dilate(erode(src, se), se)

def close(src, se):
    # A ∙ B = (A ⊕ B) ⊖ B
    return erode(dilate(src, se), se)

### Grayscale Morphology
    ## Uses min/max instead
    ## Same as
    # 0 = ignore this location
    # nonzero = include this location in the neighborhood


def gray_erode(src, se, flat=True):
    # The output at center pixel is the biggest gray value in that neighborhood
    

    kh, kw = se.shape

    pad_top = kh // 2
    pad_bottom = kh - 1 - pad_top
    pad_left = kw // 2
    pad_right = kw - 1 - pad_left

    padded = np.pad(src, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="constant")
    
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    # Do not include SE = 0 positions
    sel = se.astype(bool)
    
    if flat:
        return np.min(windows[..., sel], axis=-1).astype(np.uint8)
    else:
        return np.min(np.clip(windows[..., sel] - se, 0, 255), axis=-1).astype(np.uint8)
    
def gray_dilate(src, se, flat=True):
    # The output at center pixel is the smallest gray value in that neighborhood
    kh, kw = se.shape

    pad_top = kh // 2
    pad_bottom = kh - 1 - pad_top
    pad_left = kw // 2
    pad_right = kw - 1 - pad_left

    padded = np.pad(src, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="constant")
    
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    # Do not include SE = 0 positions
    sel = se.astype(bool)
    
    if flat:
        return np.max(windows[..., sel], axis=-1).astype(np.uint8)
    else:
        return np.max(np.clip(windows[..., sel] + se, 0, 255), axis=-1).astype(np.uint8)
    
def gray_close(src, se, flat=True):
    return gray_erode(gray_dilate(src, se), se)

def gray_open(src, se, flat=True):
    return gray_dilate(gray_erode(src, se), se)