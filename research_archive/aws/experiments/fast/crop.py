"""Page crop preprocessing (one image in, deterministic, no learning, no OCR).

page_box: grey photo -> axis-aligned box of the page, found on a 512-px copy as the largest connected bright region
(31-px box-filtered brightness > 0.75 x median brightness), holes filled, + 3% margin. If the region covers < 25% of the
photo the full photo is used (fallback). crop_letterbox: crop that box from the FULL-resolution JPEG, then the same
grey letterbox as src.data.letterbox (long side 1024, area resize, mid-grey pad). So small pages get more pixels per
character than with the full-photo letterbox; the page-to-1024 scale factor is the only geometric change.
"""
import cv2, numpy as np
from scipy import ndimage
from src.data import GREY


def page_box(g):
    h, w = g.shape; s = 512 / max(h, w)
    x = cv2.resize(g, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA).astype(np.float32)
    sm = ndimage.uniform_filter(x, 15)
    m = sm > np.median(sm) * .75
    lab, n = ndimage.label(m)
    if n == 0: return 0, 0, w, h, 1.
    big = ndimage.binary_fill_holes(lab == (np.bincount(lab.ravel())[1:].argmax() + 1))
    share = big.mean()
    if share < .25: return 0, 0, w, h, float(share)
    ys, xs = np.where(big)
    y0, y1, x0, x1 = ys.min() / s, (ys.max() + 1) / s, xs.min() / s, (xs.max() + 1) / s
    my, mx = .03 * (y1 - y0), .03 * (x1 - x0)
    return (int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(w, x1 + mx)), int(min(h, y1 + my)), float(share))


def crop_letterbox(path, size=1024):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    x0, y0, x1, y1, _ = page_box(g)
    im = g[y0:y1, x0:x1]; h, w = im.shape; s = size / max(h, w)
    if s != 1.0:
        im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        h, w = im.shape
    out = np.full((size, size), GREY, np.uint8)
    top, left = (size - h) // 2, (size - w) // 2
    out[top:top + h, left:left + w] = im
    return out
