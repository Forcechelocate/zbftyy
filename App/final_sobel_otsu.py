# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Finalized Sobel-Otsu reference. RGB arrays at the public API, OpenCV BGR at capture."""
import argparse
import cv2
import numpy as np

DEFAULT_THRESH = 10
SOF = 255

def to_gray(image):
    if image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Expected a nonempty uint8 image")
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image

def bgr_to_gray_bt601(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

def clamp_for_link(gray):
    """Legacy byte-marker transports only. Apply before verifying the transmitted raster."""
    return np.minimum(gray, 254).astype(np.uint8)

def prepare_frame(image, width, height, *, still=True):
    """Fit the grayscale raster to the physical port, preserving aspect ratio."""
    gray = bgr_to_gray_bt601(image)
    h, w = gray.shape
    scale = min(width / w, height / h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    if (w, h) == (width, height):
        return gray
    resized = cv2.resize(gray, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    frame = np.zeros((height, width), dtype=np.uint8)
    x, y = (width - rw) // 2, (height - rh) // 2
    frame[y:y+rh, x:x+rw] = resized
    return frame

def gradients(image):
    gray = to_gray(image)
    # For a radius-one median, replicated and half-sample symmetric borders coincide.
    return gradients_from_median(cv2.medianBlur(gray, 3))

def gradients_from_median(work):
    p = np.pad(work.astype(np.int32), 1, mode="edge")
    p0, p1, p2 = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    p3, p4, p5 = p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:]
    p6, p7, p8 = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    gx = (p2 + 2 * p5 + p8) - (p0 + 2 * p3 + p6)
    gy = (p0 + 2 * p1 + p2) - (p6 + 2 * p7 + p8)
    mag = np.minimum(255, (np.abs(gx) + np.abs(gy)) >> 1)
    ax, ay = np.abs(gx), np.abs(gy)
    m = np.pad(mag, 1, mode="constant", constant_values=0)
    c = m[1:-1, 1:-1]
    is_h = (12 * ay) <= (5 * ax)
    is_v = (12 * ax) <= (5 * ay)
    same = (gx * gy) >= 0
    keep = (
        (is_h & (c >= m[1:-1, :-2]) & (c >= m[1:-1, 2:]))
        | ((~is_h) & is_v & (c >= m[:-2, 1:-1]) & (c >= m[2:, 1:-1]))
        | ((~is_h) & (~is_v) & same & (c >= m[:-2, 2:]) & (c >= m[2:, :-2]))
        | ((~is_h) & (~is_v) & (~same) & (c >= m[:-2, :-2]) & (c >= m[2:, 2:]))
    )
    thinned = np.where(keep, mag, 0)
    return thinned.astype(np.uint8), mag.astype(np.uint8)

def exact_integer_otsu(hist: np.ndarray, prev_t: int = 0) -> int:
    counts = [int(c) for c in hist]
    L = len(counts)
    Ns = sum(counts)
    if Ns == 0:
        return prev_t
    ST = sum(k * counts[k] for k in range(L))
    W0, S0 = 0, 0
    best_t, best_q, best_r, best_B = None, -1, 0, 1
    for t in range(L - 1):
        W0 += counts[t]
        S0 += t * counts[t]
        W1 = Ns - W0
        if W0 == 0 or W1 == 0:
            continue
        D = Ns * S0 - W0 * ST
        B = W0 * W1
        q, r = divmod(D * D, B)
        if (best_t is None) or (q > best_q) or (q == best_q and r * best_B > best_r * B):
            best_t, best_q, best_r, best_B = t, q, r, B
    return prev_t if best_t is None else best_t

def otsu_hw(thinned, prev_thr=None):
    """Return the inclusive cutoff from this raster (the report defaults its split to zero)."""
    hist = np.bincount(thinned.ravel(), minlength=256)
    hist[0] = 0
    return max(exact_integer_otsu(hist) + 1, DEFAULT_THRESH)

def classify(thin, cutoff):
    return (thin >= cutoff).astype(np.uint8) * 255

def reference(image, previous=None):
    thin, mag = gradients(image)
    cutoff = otsu_hw(thin)
    return classify(thin, cutoff), mag, cutoff

def reference_sobel_otsu(gray, thr_prev=None):
    edges, mag, cutoff = reference(gray)
    return mag, edges, cutoff

def sobel_mag_hw(gray):
    return gradients(gray)[1]

def process_frames(frames, thr0=DEFAULT_THRESH):
    """Streaming N-1. First frame uses 10 by default. Flat frames schedule 10."""
    used = thr0
    out = []
    for frame in frames:
        thin, mag = gradients(frame)
        next_cutoff = otsu_hw(thin)
        out.append(dict(mag=mag, edges=classify(thin, used), thr_used=used, thr_next=next_cutoff))
        used = next_cutoff
    return out

def main():
    parser = argparse.ArgumentParser(description="Run the PDF golden model at native image resolution")
    parser.add_argument("image")
    parser.add_argument("output")
    args = parser.parse_args()
    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"Cannot read {args.image}")
    edges, _, cutoff = reference(bgr_to_gray_bt601(image))
    if not cv2.imwrite(args.output, edges):
        raise OSError(args.output)
    print(f"{edges.shape[1]} x {edges.shape[0]}, cutoff {cutoff}, edge pixels {np.count_nonzero(edges)}")

if __name__ == "__main__":
    main()
