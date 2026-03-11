# unm.dip.signal.py

import numpy as np

def min_max_norm(arr: np.ndarray, a=0.0, b=1.0) -> np.ndarray:
    denom = (arr.max() - arr.min() + 1e-8)  # avoid divide by zero    
    
    norm = np.clip(
        a + ((arr - arr.min()) * (b - a)) / denom,
        a, b
    )
    
    return norm.astype(np.float32)

def convolve2d(img, kernel):
    h, w = img.shape[:2]
    kh, kw = kernel.shape

    k = np.zeros((h, w), dtype=np.float64)
    k[:kh, :kw] = kernel

    F = np.fft.fft2(np.float64(img))
    H = np.fft.fft2(k)

    return np.real(np.fft.ifft2(F * H))

def gaussian_fft(img, sigma=1.0):
    k = 2 * int(np.ceil(2 * sigma)) + 1

    x = np.arange(-(k // 2), k // 2 + 1)
    g1 = np.exp(-(x**2) / (2 * sigma**2))
    g = np.outer(g1, g1)    # k x k
    g = g / g.sum()

    h, w = img.shape[:2]
    kh, kw = g.shape

    kernel = np.zeros((h, w), dtype=np.float64)
    kernel[:kh, :kw] = g

    F = np.fft.fft2(np.float64(img))
    H = np.fft.fft2(kernel)

    return np.real(np.fft.ifft2(F * H))


