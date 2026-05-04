""" pipeline: Sauvola binarisation → warp/skew correction →
HPP bands → DBSCAN refinement → dual seam tracing → polygon export
"""

import cv2
import numpy as np
import sys
from pathlib import Path
from scipy.ndimage import gaussian_filter, minimum_filter1d, rotate as ndimage_rotate
from scipy.ndimage import gaussian_filter1d
from skimage.filters import threshold_sauvola

sys.path.insert(0, str(Path(__file__).parent))

OUT_DIR = Path("output")
OUT_DIR.mkdir(exist_ok=True)

PALETTE = [  # BGR tuples
    (  0, 102, 255),
    (  0, 204,  51),
    (255,  51,  51),
    (255, 153,   0),
    (153,  51, 255),
    (  0, 204, 204),
    (255,  51, 204),
    (102, 255,   0),
    (255, 204,   0),
    (  0, 153, 255),
    (204, 102,   0),
    ( 51, 204, 153),
    (255,  51, 102),
    (102, 102, 255),
    ( 51, 255, 204),
]


def crop_leaf_roi(bgr: np.ndarray, pad: int = 8) -> tuple:
    """Crops away the dark border and returns (cropped_bgr, (x0, y0, x1, y1))."""
    gray   = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (15, 15), 0)
    _, leaf_mask = cv2.threshold(blurred, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (40, 40))
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel)


    contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        H, W = bgr.shape[:2]
        return bgr, (0, 0, W, H)

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)


    H, W = bgr.shape[:2]
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(W, x + w + pad)
    y1 = min(H, y + h + pad)

    return bgr[y0:y1, x0:x1].copy(), (x0, y0, x1, y1)

def estimate_warp_field(binary: np.ndarray,
                        n_strips: int = 40,
                        poly_deg: int = 3) -> tuple:
    """Estimates a per-column vertical warp field to flatten physical leaf bowing.
    Divides the image into vertical strips, tracks the ink centroid in each,
    fits a spline, and returns the per-column shift needed to centre the spine.
    Returns (delta_y, spine_y), both shape (W,).
    """
    from scipy.interpolate import UnivariateSpline

    H, W = binary.shape
    mid_row = H // 2

    strip_w = max(1, W // n_strips)
    xs, ys  = [], []

    for i in range(n_strips):
        x0 = i * strip_w
        x1 = min(W, x0 + strip_w)
        strip     = binary[:, x0:x1]
        row_sums  = strip.sum(axis=1)
        ink_rows  = np.where(row_sums > 0)[0]
        if len(ink_rows) < 5:
            continue

        top_ink = int(ink_rows[0])
        bot_ink = int(ink_rows[-1])
        cy = (top_ink + bot_ink) / 2.0
        xs.append((x0 + x1) / 2.0)
        ys.append(cy)

    if len(xs) < poly_deg + 2:
        return np.zeros(W, dtype=np.float32), np.full(W, mid_row, dtype=np.float64)

    xs_arr = np.array(xs, dtype=np.float64)
    ys_arr = np.array(ys, dtype=np.float64)


    spl = UnivariateSpline(xs_arr, ys_arr,
                           k=min(poly_deg, len(xs_arr) - 1),
                           s=len(xs_arr) * 20)
    col_idx = np.arange(W, dtype=np.float64)
    spine_y = spl(col_idx)


    delta_y = (spine_y - mid_row).astype(np.float32)

    return delta_y, spine_y


def apply_warp_correction(image: np.ndarray,
                          delta_y: np.ndarray) -> np.ndarray:
    """Applies the column-wise delta_y displacement via cv2.remap to flatten the bow."""
    H, W = image.shape[:2]


    map_x = np.tile(np.arange(W, dtype=np.float32), (H, 1))
    row_arr = np.arange(H, dtype=np.float32).reshape(H, 1)

    map_y = (row_arr + delta_y[np.newaxis, :]).astype(np.float32)

    fill = 255 if image.ndim == 2 else (255, 255, 255)
    if image.ndim == 2:
        warped = cv2.remap(image, map_x, map_y,
                           interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT,
                           borderValue=255)
    else:
        warped = cv2.remap(image, map_x, map_y,
                           interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT,
                           borderValue=(255, 255, 255))
    return warped


def preprocess(bgr: np.ndarray) -> dict:
    """CLAHE → Non-Local Means → Sauvola binarization → morphological clean."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr


    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)


    denoised = cv2.fastNlMeansDenoising(enhanced, h=10, templateWindowSize=7,
                                         searchWindowSize=21)


    thresh = threshold_sauvola(denoised, window_size=51, k=0.25)
    binary = (denoised < thresh).astype(np.uint8) * 255


    k_open  = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary  = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  k_open)
    binary  = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)

    return {"gray": gray, "enhanced": enhanced, "binary": binary}


def detect_skew(binary: np.ndarray,
                max_angle: float = 8.0,
                coarse_step: float = 1.0,
                fine_step: float = 0.1) -> float:
    """Two-pass HPP variance search. Returns the best correction angle."""
    H, W = binary.shape
    small = cv2.resize(binary, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)

    def hpp_var(img, angle):
        rot = ndimage_rotate(img, angle, reshape=True, cval=0, order=1) if abs(angle) > 1e-4 else img
        return float(np.var(rot.sum(axis=1)))

    coarse = np.arange(-max_angle, max_angle + coarse_step, coarse_step)
    vars_c  = [hpp_var(small, a) for a in coarse]
    best_c  = coarse[int(np.argmax(vars_c))]

    fine   = np.arange(best_c - coarse_step, best_c + coarse_step + fine_step, fine_step)
    vars_f  = [hpp_var(binary, a) for a in fine]
    return float(fine[int(np.argmax(vars_f))])


def correct_skew(image: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.1:
        return image.copy()
    H, W = image.shape[:2]
    cx, cy = W / 2, H / 2
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
    nW = int(H * sin_a + W * cos_a)
    nH = int(H * cos_a + W * sin_a)
    M[0, 2] += nW / 2 - cx
    M[1, 2] += nH / 2 - cy
    fill = 255 if image.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(image, M, (nW, nH),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=fill)


def hpp_segment(binary: np.ndarray,
                sigma: float = 5.0,
                valley_ratio: float = 0.12,
                min_height: int = 20,
                margin_frac: float = 0.08) -> list:
    """Returns list of (y_top, y_bottom) rough line bands via HPP valleys.
    Bands in the top/bottom `margin_frac` of the image that have significantly
    lower ink density than the median band are discarded as margin artifacts.
    """
    H, W = binary.shape
    hpp = binary.sum(axis=1).astype(float)
    hpp_s = gaussian_filter1d(hpp, sigma=sigma)
    threshold = hpp_s.max() * valley_ratio

    in_line = False
    bands = []
    y_start = 0
    for y, v in enumerate(hpp_s):
        if not in_line and v > threshold:
            y_start = y
            in_line = True
        elif in_line and v <= threshold:
            if y - y_start >= min_height:
                bands.append((y_start, y))
            in_line = False
    if in_line:
        bands.append((y_start, len(hpp_s) - 1))

    if len(bands) >= 3:
        margin_top = H * margin_frac
        margin_bot = H * (1.0 - margin_frac)
        interior_heights = [yb - yt for yt, yb in bands
                            if not (yb < margin_top or yt > margin_bot)]
        if not interior_heights:
            interior_heights = [yb - yt for yt, yb in bands]
        ref_h = float(np.percentile(interior_heights, 25))
        filtered = []
        for (yt, yb) in bands:
            in_margin = (yb < margin_top) or (yt > margin_bot)
            band_h = yb - yt
            if in_margin and band_h < 0.90 * ref_h:
                continue  # border notch, skip
            filtered.append((yt, yb))
        bands = filtered

    return bands, hpp_s


def component_cluster(binary: np.ndarray,
                      min_area: int = 30,
                      eps_frac: float = 0.02) -> list:
    """
    Find ink strokes, cluster their y-centroids with DBSCAN.
    Returns list of (y_top, y_bottom) per cluster, sorted top→bottom.
    eps_frac: DBSCAN eps as fraction of image height (auto-adaptive).
    """
    try:
        from sklearn.cluster import DBSCAN
    except ImportError:
        return []

    H, W = binary.shape
    n, _, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    cy_list = []
    ymin_list, ymax_list = [], []
    max_area = H * W * 0.03

    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if min_area <= area <= max_area:
            cy_list.append(centroids[i, 1])
            ymin_list.append(stats[i, cv2.CC_STAT_TOP])
            ymax_list.append(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT])

    if len(cy_list) < 3:
        return []

    cy_arr = np.array(cy_list).reshape(-1, 1)
    eps = H * eps_frac
    labels = DBSCAN(eps=eps, min_samples=3).fit_predict(cy_arr)

    bands = []
    for cid in sorted(set(labels) - {-1}):
        mask = labels == cid
        yt = int(np.array(ymin_list)[mask].min())
        yb = int(np.array(ymax_list)[mask].max())
        if yb - yt >= 15:
            bands.append((yt, yb))

    bands.sort(key=lambda b: b[0])
    return bands


def detect_artifacts(bgr_leaf: np.ndarray,
                     min_radius: int = 12,
                     max_radius_frac: float = 0.18) -> list:
    """Detects binding holes and tears in the leaf image.
    Uses Hough circles for round holes and contour circularity for oval ones.
    Returns a list of dicts with keys: type, cx, cy, radius, bbox.
    """
    H, W = bgr_leaf.shape[:2]


    min_r = max(25, int(H * 0.05))
    max_r = int(min(H, W) * max_radius_frac)

    gray    = cv2.cvtColor(bgr_leaf, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (11, 11), 0)

    _, dark_mask = cv2.threshold(blurred, 0, 255,
                                 cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)


    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    dark_clean = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, open_k, iterations=2)

    circles_raw = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.5,
        minDist=min_r * 3,
        param1=80,
        param2=45,
        minRadius=min_r,
        maxRadius=max_r
    )

    artifacts: list = []
    seen_centers: list = []

    def _is_duplicate(cx, cy, r, tol=30):
        for (ex, ey, er) in seen_centers:
            if abs(cx - ex) < tol and abs(cy - ey) < tol:
                return True
        return False

    if circles_raw is not None:
        for (cx, cy, r) in np.round(circles_raw[0]).astype(int):
            cx, cy, r = int(cx), int(cy), int(r)
            if _is_duplicate(cx, cy, r):
                continue

            y0c = max(0, cy - r); y1c = min(H, cy + r)
            x0c = max(0, cx - r); x1c = min(W, cx + r)
            roi_mean = float(gray[y0c:y1c, x0c:x1c].mean())
            if roi_mean < 80:
                artifacts.append({
                    "type":   "hole",
                    "cx":     cx, "cy": cy, "radius": r,
                    "bbox":   (max(0, cx - r), max(0, cy - r),
                               min(W, cx + r), min(H, cy + r))
                })
                seen_centers.append((cx, cy, r))

    contours, _ = cv2.findContours(dark_clean, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < np.pi * min_r ** 2:
            continue
        perimeter = cv2.arcLength(cnt, True)
        if perimeter < 1:
            continue
        circularity = 4 * np.pi * area / (perimeter ** 2)
        x, y, w, h = cv2.boundingRect(cnt)
        r_approx = int((w + h) / 4)
        if r_approx < min_r:
            continue

        if r_approx > max_r:
            continue


        if x <= 2 or y <= 2 or (x + w) >= W - 2 or (y + h) >= H - 2:
            continue

        cx_c = x + w // 2
        cy_c = y + h // 2


        if circularity >= 0.55:
            if not _is_duplicate(cx_c, cy_c, r_approx):

                roi_mean = float(gray[y:y+h, x:x+w].mean())
                if roi_mean < 80:
                    artifacts.append({
                        "type":   "hole",
                        "cx":     cx_c, "cy": cy_c, "radius": r_approx,
                        "bbox":   (x, y, x + w, y + h)
                    })
                    seen_centers.append((cx_c, cy_c, r_approx))


        elif circularity < 0.30 and (w / max(h, 1) > 3 or h / max(w, 1) > 3):
            long_side = max(w, h)
            if min_r * 5 < long_side < max_r * 4:
                if not _is_duplicate(cx_c, cy_c, r_approx, tol=60):
                    artifacts.append({
                        "type":   "tear",
                        "cx":     cx_c, "cy": cy_c, "radius": r_approx,
                        "bbox":   (x, y, x + w, y + h)
                    })
                    seen_centers.append((cx_c, cy_c, r_approx))

    return artifacts


def build_cost_map(binary: np.ndarray,
                   sigma_v: float = 3.0,
                   artifacts: list | None = None) -> np.ndarray:
    """Builds a cost map where low values = whitespace = good seam positions.
    Burns a high-cost halo around any detected artifacts so seams route around them.
    """
    cost = gaussian_filter(binary.astype(np.float32) / 255.0,
                           sigma=(sigma_v, 0.5))
    cost = cost.astype(np.float64)


    if artifacts:
        H, W = cost.shape
        for art in artifacts:
            cx, cy, r = art["cx"], art["cy"], art["radius"]
            halo_r = int(r * 1.30) + 4
            y0 = max(0, cy - halo_r); y1 = min(H, cy + halo_r + 1)
            x0 = max(0, cx - halo_r); x1 = min(W, cx + halo_r + 1)
            ys, xs = np.ogrid[y0:y1, x0:x1]
            dist2 = (ys - cy) ** 2 + (xs - cx) ** 2

            inside = dist2 <= r ** 2
            halo   = (dist2 <= halo_r ** 2) & ~inside
            cost[y0:y1, x0:x1][inside] = 2.0
            decay = 1.0 - np.sqrt(dist2[halo].astype(float)) / halo_r
            cost[y0:y1, x0:x1][halo] = np.maximum(
                cost[y0:y1, x0:x1][halo], decay * 1.5)

    return cost


def trace_seam_windowed(cost_map: np.ndarray,
                        hint_y: int,
                        window: int = 20,
                        smoothness: int = 8) -> np.ndarray:
    """Traces a minimum-cost seam along the image width, constrained to a
    vertical window around hint_y. Returns an int array of row indices, shape (W,).
    """
    H, W = cost_map.shape
    lo = max(0, hint_y - window)
    hi = min(H, hint_y + window + 1)
    sub = cost_map[lo:hi, :]
    win_h = hi - lo

    dp   = np.empty((win_h, W), dtype=np.float64)
    dp[:, 0] = sub[:, 0]

    k = smoothness
    for x in range(1, W):
        dp[:, x] = sub[:, x] + minimum_filter1d(dp[:, x - 1],
                                                  size=2 * k + 1,
                                                  mode='nearest')

    seam_local = np.empty(W, dtype=np.int32)
    seam_local[-1] = int(np.argmin(dp[:, -1]))
    for x in range(W - 2, -1, -1):
        y = seam_local[x + 1]
        y0 = max(0, y - k)
        y1 = min(win_h, y + k + 1)
        seam_local[x] = y0 + int(np.argmin(dp[y0:y1, x]))

    return (seam_local + lo).astype(np.int32)


def _ink_column_mask(binary: np.ndarray,
                     yt: int, yb: int,
                     min_ink_frac: float = 0.05) -> np.ndarray:
    """Returns a boolean column mask indicating where ink exists in the given band.
    Dilates horizontally to bridge word gaps; only large voids (holes, tears) break it.
    """
    band     = binary[max(0, yt):min(binary.shape[0], yb), :]
    band_h   = band.shape[0]
    W        = binary.shape[1]
    min_ink  = max(2, int(band_h * min_ink_frac))
    col_sums = band.sum(axis=0)
    mask     = (col_sums >= min_ink).astype(np.uint8)
    kw   = max(30, int(W * 0.05))  # wide enough to bridge word gaps
    kern = np.ones((1, kw), dtype=np.uint8)
    mask = cv2.dilate(mask.reshape(1, -1), kern)[0].astype(bool)
    return mask


def _find_ink_segments(mask: np.ndarray,
                       min_gap: int = 30) -> list:
    """Converts a boolean column mask into (x_start, x_end) ink segments.
    Gaps narrower than min_gap are bridged; larger gaps split the line.
    """
    padded = np.concatenate([[False], mask, [False]])
    starts = np.where(~padded[:-1] & padded[1:])[0]  # rising edges
    ends   = np.where(padded[:-1] & ~padded[1:])[0]  # falling edges

    if len(starts) == 0:
        return []

    segs = [(int(s), int(e)) for s, e in zip(starts, ends)]


    merged = [segs[0]]
    for s, e in segs[1:]:
        gap = s - merged[-1][1]
        if gap < min_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))


    return [(s, e) for s, e in merged if e - s >= 150]


def dual_seam_lines(binary: np.ndarray,
                    rough_bands: list,
                    smoothness: int = 8,
                    artifacts: list | None = None) -> list:
    """Traces tight curvilinear top+bottom seams for each rough band and
    assembles them into closed polygons that follow the actual inter-line whitespace.
    """
    cost_map = build_cost_map(binary, sigma_v=3.0, artifacts=artifacts)
    H, W = binary.shape


    if rough_bands:
        heights = [yb - yt for yt, yb in rough_bands]
        avg_h   = int(np.median(heights))
        win = max(10, avg_h // 3)
    else:
        win = 20

    border_margin = max(8, int(H * 0.08))  # keep seams off the leaf edge


    results = []
    for (yt, yb) in rough_bands:

        top_hint = max(win, yt, border_margin)
        bot_hint = min(H - 1 - win, yb, H - 1 - border_margin)


        top_seam = trace_seam_windowed(cost_map, top_hint, window=win, smoothness=smoothness)
        bot_seam = trace_seam_windowed(cost_map, bot_hint, window=win, smoothness=smoothness)


        top_seam = np.clip(top_seam, border_margin, H - 1 - border_margin)
        bot_seam = np.clip(bot_seam, border_margin, H - 1 - border_margin)


        crossed = top_seam >= bot_seam
        if crossed.any():
            mid = (top_seam + bot_seam) // 2
            top_seam = np.where(crossed, np.maximum(0, mid - 3), top_seam)
            bot_seam = np.where(crossed, np.minimum(H - 1, mid + 3), bot_seam)


        ink_mask = _ink_column_mask(binary, yt, yb, min_ink_frac=0.05)
        segments = _find_ink_segments(ink_mask, min_gap=250)

        if not segments:
            continue

        for (x0, x1) in segments:
            xs      = np.arange(x0, x1, dtype=np.int32)
            top_seg = top_seam[x0:x1]
            bot_seg = bot_seam[x0:x1]


            top_pts = np.stack([xs,       top_seg],        axis=1)
            bot_pts = np.stack([xs[::-1], bot_seg[::-1]],  axis=1)
            polygon = np.vstack([top_pts, bot_pts]).astype(np.int32)

            results.append({
                "top":      top_seam,
                "bot":      bot_seam,
                "top_seg":  top_seg,
                "bot_seg":  bot_seg,
                "polygon":  polygon,
                "x_range":  (x0, x1),
                "y_center": int((top_seg.mean() + bot_seg.mean()) / 2),
            })

    results.sort(key=lambda r: r["y_center"])
    return results


def split_wide_bands(bands: list,
                     binary: np.ndarray,
                     max_height_ratio: float = 1.6,
                     split_sigma: float = 1.5) -> list:
    """Splits any band that is too tall (likely two merged lines) by finding
    local ink-density valleys within it.
    """
    from scipy.signal import argrelmin

    if len(bands) < 2:
        return bands

    heights = [yb - yt for yt, yb in bands]
    med_h   = float(np.median(heights))
    max_h   = max_height_ratio * med_h

    hpp_full = binary.sum(axis=1).astype(float)
    result = []

    for (yt, yb) in bands:
        bh = yb - yt
        if bh <= max_h:
            result.append((yt, yb))
            continue


        sub_hpp = hpp_full[yt:yb]
        sub_s   = gaussian_filter1d(sub_hpp, sigma=split_sigma)


        n_sublines = max(2, min(round(bh / med_h), 3))


        mins_idx, = argrelmin(sub_s, order=5)


        interior_lo = int(bh * 0.20)
        interior_hi = int(bh * 0.80)
        interior_mask = (mins_idx >= interior_lo) & (mins_idx <= interior_hi)
        mins_idx_int = mins_idx[interior_mask]

        if len(mins_idx_int) == 0:
            result.append((yt, yb))
            continue


        min_vals = sub_s[mins_idx_int]
        sorted_idx = np.argsort(min_vals)
        split_mins = sorted(mins_idx_int[sorted_idx[:n_sublines - 1]])


        split_pts = [0] + list(split_mins) + [bh]
        for j in range(len(split_pts) - 1):
            sub_t = yt + split_pts[j]
            sub_b = yt + split_pts[j + 1]
            if sub_b - sub_t >= 15:
                result.append((int(sub_t), int(sub_b)))

    result.sort(key=lambda b: b[0])
    return result


def merge_bands(hpp_bands: list,
                cluster_bands: list,
                H: int,
                iou_thresh: float = 0.4) -> list:
    """Merges HPP and DBSCAN band lists. HPP anchors the count; DBSCAN trims
    each band's exact vertical extent. Falls back to HPP-only when DBSCAN is empty.
    """
    if not cluster_bands:

        hpp_sorted = sorted(hpp_bands, key=lambda b: b[0])
        merged = [hpp_sorted[0]] if hpp_sorted else []
        for yt, yb in hpp_sorted[1:]:
            py, pb = merged[-1]
            if yt <= pb:
                merged[-1] = (py, max(pb, yb))
            else:
                merged.append((yt, yb))
        return merged

    primary, secondary = hpp_bands, cluster_bands


    refined: list = []
    for (hy_t, hy_b) in sorted(primary, key=lambda b: b[0]):
        inside = [(ct, cb) for (ct, cb) in secondary
                  if ct >= hy_t - 5 and cb <= hy_b + 5]
        if inside:
            new_t = min(ct for ct, cb in inside)
            new_b = max(cb for ct, cb in inside)

            refined.append((max(hy_t, new_t - 2), min(hy_b, new_b + 2)))
        else:
            refined.append((hy_t, hy_b))


    refined.sort(key=lambda b: b[0])
    merged = [refined[0]]
    for yt, yb in refined[1:]:
        py, pb = merged[-1]
        overlap = min(pb, yb) - max(py, yt)
        union   = max(pb, yb) - min(py, yt)
        if union > 0 and overlap / union > iou_thresh:
            merged[-1] = (min(py, yt), max(pb, yb))
        else:
            merged.append((yt, yb))

    return merged


def render_output(original: np.ndarray,
                  line_polygons: list,
                  thickness: int = 3,
                  label_prefix: str = "Line",
                  artifacts: list | None = None) -> np.ndarray:
    """Draws coloured seam polygons and line labels on the image.
    Artifacts (holes, tears) get a separate annotated ring overlay.
    """
    canvas = original.copy()
    if not line_polygons:
        return canvas


    y_centers = np.array([l["y_center"] for l in line_polygons])
    tol = max(15, int(np.median(np.diff(np.sort(y_centers))) * 0.4)) if len(y_centers) > 1 else 30

    logical_line = []  # line index per segment
    line_order   = []  # insertion order
    current_line_id = 0
    prev_y = None
    for seg in line_polygons:
        yc = seg["y_center"]
        if prev_y is None or abs(yc - prev_y) > tol:
            current_line_id += 1
        logical_line.append(current_line_id)
        if current_line_id not in line_order:
            line_order.append(current_line_id)
        prev_y = yc


    line_seg_count: dict = {}
    line_seg_idx:   dict = {}
    for lid in logical_line:
        line_seg_count[lid] = line_seg_count.get(lid, 0) + 1
        line_seg_idx[lid]   = 0

    font  = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.5, original.shape[0] / 1200)

    for i, line in enumerate(line_polygons):
        lid   = logical_line[i]
        color = PALETTE[(lid - 1) % len(PALETTE)]
        polygon = line["polygon"].reshape(-1, 1, 2)

        cv2.polylines(canvas, [polygon], isClosed=True,
                      color=color, thickness=thickness, lineType=cv2.LINE_AA)


        suffix = ""
        if line_seg_count.get(lid, 1) > 1:
            suffix = chr(ord('a') + line_seg_idx[lid])
            line_seg_idx[lid] += 1
        label = f"{label_prefix} {lid}{suffix}"


        x0 = line.get("x_range", (10, 100))[0]
        top_for_label = line.get("top_seg", line["top"])
        y_label = int(top_for_label[0]) + 2
        x_label = max(2, x0)

        (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
        cv2.rectangle(canvas,
                      (x_label - 2, y_label - th - 2),
                      (x_label + tw + 2, y_label + 2),
                      (0, 0, 0), -1)
        cv2.putText(canvas, label, (x_label, y_label),
                    font, scale, color, 1, cv2.LINE_AA)

    if artifacts:
        H_c, W_c = canvas.shape[:2]
        art_font  = cv2.FONT_HERSHEY_SIMPLEX
        art_scale = max(0.45, original.shape[0] / 1400)
        for art in artifacts:
            cx, cy, r = art["cx"], art["cy"], art["radius"]
            atype = art["type"]

            if atype == "hole":

                cv2.circle(canvas, (cx, cy), r + 6, (255, 255, 255), 3, cv2.LINE_AA)

                cv2.circle(canvas, (cx, cy), r + 2, (0, 255, 220), 2, cv2.LINE_AA)

                cv2.line(canvas, (cx - r // 2, cy), (cx + r // 2, cy),
                         (0, 255, 220), 1, cv2.LINE_AA)
                cv2.line(canvas, (cx, cy - r // 2), (cx, cy + r // 2),
                         (0, 255, 220), 1, cv2.LINE_AA)
                art_label = "Binding Hole"
                badge_color = (0, 220, 180)
            else:

                x0t, y0t, x1t, y1t = art["bbox"]
                cv2.rectangle(canvas, (x0t, y0t), (x1t, y1t),
                              (255, 180, 0), 2, cv2.LINE_AA)
                art_label = "Tear"
                badge_color = (0, 140, 255)


            lx = max(2, cx - r)
            ly = max(art_scale * 30, cy - r - 4)
            (ltw, lth), _ = cv2.getTextSize(art_label, art_font, art_scale, 1)
            cv2.rectangle(canvas,
                          (int(lx) - 2, int(ly) - lth - 3),
                          (int(lx) + ltw + 3, int(ly) + 2),
                          (0, 0, 0), -1)
            cv2.putText(canvas, art_label, (int(lx), int(ly)),
                        art_font, art_scale, badge_color, 1, cv2.LINE_AA)

    return canvas


def render_stages(original, binary, hpp_bands, cluster_bands, line_polygons,
                  hpp_smooth, skew_angle, warp_range=0.0,
                  artifacts=None) -> np.ndarray:
    """Builds a 5-panel comparison strip: Original | Binary | HPP | DBSCAN | Seams."""
    H, W = original.shape[:2]
    target_h = min(H, 600)
    scale = target_h / H
    tW = int(W * scale)

    def rs(img):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return cv2.resize(img, (tW, target_h), interpolation=cv2.INTER_AREA)


    hpp_vis = original.copy()
    for i, (yt, yb) in enumerate(hpp_bands):
        c = PALETTE[i % len(PALETTE)]
        cv2.rectangle(hpp_vis, (0, yt), (W, yb), c, 2)


    cl_vis = original.copy()
    for i, (yt, yb) in enumerate(cluster_bands):
        c = PALETTE[i % len(PALETTE)]
        cv2.rectangle(cl_vis, (0, yt), (W, yb), c, 2)


    seam_vis = render_output(original, line_polygons, artifacts=artifacts)

    panels = [rs(original), rs(binary), rs(hpp_vis), rs(cl_vis), rs(seam_vis)]


    labels = ["Original", "Sauvola Binary",
              f"HPP ({len(hpp_bands)} bands)",
              f"DBSCAN ({len(cluster_bands)} clusters)",
              f"Seam Polygons ({len(line_polygons)} lines)"]

    bar_h = 28
    labeled = []
    for panel, lbl in zip(panels, labels):
        bar = np.zeros((bar_h, tW, 3), dtype=np.uint8)
        cv2.putText(bar, lbl, (6, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
        labeled.append(np.vstack([bar, panel]))


    strip_h = 32
    combined = np.hstack(labeled)
    info = np.zeros((strip_h, combined.shape[1], 3), dtype=np.uint8)
    info[:] = (30, 30, 30)
    art_str = f"  |  {sum(1 for a in (artifacts or []) if a['type']=='hole')} hole(s) detected"
    cv2.putText(info,
                f"PalmScript  |  skew: {skew_angle:+.1f}deg  |  warp bow: {warp_range:.1f}px  |  {len(line_polygons)} lines{art_str}",
                (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 200, 255), 1)
    return np.vstack([info, combined])


def process_image(img_path: str) -> None:
    name = Path(img_path).stem
    print(f"\n[{name}]")

    bgr = cv2.imread(img_path)
    if bgr is None:
        print(f"  Cannot read {img_path}")
        return

    H_full, W_full = bgr.shape[:2]
    print(f"  Size: {W_full}x{H_full}")

    print("  Stage 0B: Detecting leaf ROI...")
    bgr_leaf, (rx0, ry0, rx1, ry1) = crop_leaf_roi(bgr)
    print(f"  Leaf ROI: ({rx0},{ry0}) -> ({rx1},{ry1})  [{bgr_leaf.shape[1]}x{bgr_leaf.shape[0]}]")

    print("  Stage 1: Preprocessing...")
    prep   = preprocess(bgr_leaf)
    binary = prep["binary"]


    print("  Stage 1B: Estimating page warp...")
    delta_y, spine_y = estimate_warp_field(binary, n_strips=50, poly_deg=3)
    warp_range = float(delta_y.max() - delta_y.min())
    if warp_range > 3.0:

        bgr_leaf  = apply_warp_correction(bgr_leaf, delta_y)
        binary    = apply_warp_correction(binary,   delta_y)
        print(f"  Warp corrected: spine bow = {warp_range:.1f}px across width")
    else:
        print(f"  Warp negligible ({warp_range:.1f}px) — skipping")

    print("  Stage 0: Skew detection...")
    angle = detect_skew(binary)
    print(f"  Skew angle: {angle:+.2f}deg")

    if abs(angle) >= 0.1:
        bgr_corr    = correct_skew(bgr_leaf, angle)
        binary_corr = correct_skew(binary,   angle)
        print(f"  Corrected by {angle:+.2f}deg")
    else:
        bgr_corr    = bgr_leaf
        binary_corr = binary

    print("  Stage 2B: Detecting structural artifacts...")
    artifacts = detect_artifacts(bgr_corr)
    hole_count = sum(1 for a in artifacts if a["type"] == "hole")
    tear_count = sum(1 for a in artifacts if a["type"] == "tear")
    print(f"  Artifacts: {hole_count} hole(s), {tear_count} tear(s)")

    print("  Stage 3A: HPP segmentation...")


    hpp_bands, hpp_smooth = hpp_segment(binary_corr, sigma=4.0,
                                        valley_ratio=0.06, min_height=15,
                                        margin_frac=0.12)

    hpp_bands = split_wide_bands(hpp_bands, binary_corr,
                                 max_height_ratio=1.6, split_sigma=1.5)
    print(f"  HPP bands: {len(hpp_bands)}")

    print("  Stage 3B: Component clustering...")
    cluster_bands = component_cluster(binary_corr, min_area=25, eps_frac=0.010)
    print(f"  DBSCAN clusters: {len(cluster_bands)}")

    rough = merge_bands(hpp_bands, cluster_bands, H=binary_corr.shape[0])
    print(f"  Merged bands: {len(rough)}")


    print("  Stage 3C: Dual seam tracing...")
    line_polygons = dual_seam_lines(binary_corr, rough, smoothness=8,
                                    artifacts=artifacts)
    print(f"  Seam polygons: {len(line_polygons)}")

    print("  Stage 5: Rendering...")


    out_main = render_output(bgr_corr, line_polygons, thickness=3,
                             artifacts=artifacts)


    out_full = bgr.copy()
    crop_h, crop_w = out_main.shape[:2]

    paste_y0 = ry0
    paste_y1 = min(H_full, ry0 + crop_h)
    paste_x0 = rx0
    paste_x1 = min(W_full, rx0 + crop_w)
    out_full[paste_y0:paste_y1, paste_x0:paste_x1] = \
        out_main[:paste_y1 - paste_y0, :paste_x1 - paste_x0]

    p_main = OUT_DIR / f"{name}_segmented.jpg"
    cv2.imwrite(str(p_main), out_full, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"  Saved: {p_main}")


    out_panel = render_stages(bgr_corr, binary_corr, hpp_bands,
                               cluster_bands, line_polygons,
                               hpp_smooth, angle, warp_range,
                               artifacts=artifacts)
    p_panel = OUT_DIR / f"{name}_comparison.jpg"
    cv2.imwrite(str(p_panel), out_panel, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"  Saved: {p_panel}")


if __name__ == "__main__":
    import time

    sample_dir = Path("sample_images")
    images = sorted(sample_dir.glob("*.tif")) + \
             sorted(sample_dir.glob("*.tiff")) + \
             sorted(sample_dir.glob("*.jpg")) + \
             sorted(sample_dir.glob("*.png"))

    if not images:
        print("No images found in sample_images/")
        sys.exit(1)

    print(f"Found {len(images)} image(s). Processing...")
    t0 = time.time()

    for img_path in images:
        process_image(str(img_path))

    print(f"\nDone in {time.time() - t0:.1f}s")
    print(f"Outputs saved to: {OUT_DIR.resolve()}")
