"""
align.py -- register hand-held frames to one reference frame (SIFT + RANSAC homography).

The two clips of one take (before / after the fence) are filmed from (almost) the same spot, but the phone
is hand-held: it shakes a bit inside each clip and moves a bit between the two clips. Every frame of both
clips is registered directly to ONE reference frame (no chaining -> no drift), so that
    * the fence is pixel-locked over the whole output (the effect draws a static fence mask), and
    * the cut from the 'before' clip to the 'after' clip has no jump.

Features on the moving person are outliers; RANSAC removes them. Optionally a mask can exclude regions
(e.g. the person) from feature detection.
"""
import cv2
import numpy as np


class Registrar:
    def __init__(self, ref, n_features=4000, ratio=0.75, ransac_px=2.0, model="homography"):
        self.ref = ref
        self.ratio = ratio
        self.ransac_px = ransac_px
        self.model = model
        self.sift = cv2.SIFT_create(nfeatures=n_features)
        self.ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        self.kp_ref, self.des_ref = self.sift.detectAndCompute(self.ref_gray, None)
        self.matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64})

    def estimate(self, img, mask=None):
        """Return (3x3 H mapping img -> ref, info dict)."""
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        m = None if mask is None else (mask == 0).astype(np.uint8) * 255  # mask = region to IGNORE
        kp, des = self.sift.detectAndCompute(g, m)
        if des is None or len(kp) < 8:
            return np.eye(3), {"inliers": 0, "matches": 0, "err": np.nan}
        knn = self.matcher.knnMatch(des, self.des_ref, k=2)
        good = [a for a, b in (p for p in knn if len(p) == 2) if a.distance < self.ratio * b.distance]
        if len(good) < 8:
            return np.eye(3), {"inliers": 0, "matches": len(good), "err": np.nan}
        src = np.float32([kp[a.queryIdx].pt for a in good])
        dst = np.float32([self.kp_ref[a.trainIdx].pt for a in good])
        if self.model == "affine":
            A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_px)
            H = np.vstack([A, [0, 0, 1]]) if A is not None else np.eye(3)
        else:
            H, inl = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, self.ransac_px, maxIters=5000, confidence=0.999)
            if H is None:
                H, inl = np.eye(3), np.zeros((len(good), 1), np.uint8)
        inl = inl.ravel().astype(bool)
        proj = cv2.perspectiveTransform(src[inl].reshape(-1, 1, 2), H).reshape(-1, 2)
        err = float(np.median(np.linalg.norm(proj - dst[inl], axis=1))) if inl.any() else np.nan
        return H, {"inliers": int(inl.sum()), "matches": len(good), "err": err}


def warp(img, H, size, border=cv2.BORDER_REPLICATE, interp=cv2.INTER_LINEAR):
    return cv2.warpPerspective(img, H, size, flags=interp, borderMode=border)


def valid_mask(H, src_size, dst_size):
    """Pixels of the warped image that come from inside the source frame."""
    w, h = src_size
    ones = np.full((h, w), 255, np.uint8)
    return cv2.warpPerspective(ones, H, dst_size, flags=cv2.INTER_NEAREST, borderValue=0) > 0


def smooth_homographies(Hs, win=5):
    """Temporal smoothing of the homography entries (normalised H[2,2]=1). Removes high-frequency
    registration noise but keeps the (wanted) compensation of slow hand shake small: use a small window."""
    if win <= 1 or len(Hs) < 3:
        return list(Hs)
    A = np.stack([H / H[2, 2] for H in Hs]).reshape(len(Hs), 9)
    k = np.ones(win) / win
    pad = np.pad(A, ((win // 2, win - 1 - win // 2), (0, 0)), mode="edge")
    S = np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(9)], 1)
    return [s.reshape(3, 3) for s in S]


def common_crop(Hs, size, margin=2):
    """Largest axis-aligned rectangle (approx.) that is valid in all warped frames -> (x0, y0, x1, y1)."""
    w, h = size
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    x0, y0, x1, y1 = 0.0, 0.0, float(w), float(h)
    for H in Hs:
        c = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
        x0 = max(x0, c[0, 0], c[3, 0])
        x1 = min(x1, c[1, 0], c[2, 0])
        y0 = max(y0, c[0, 1], c[1, 1])
        y1 = min(y1, c[2, 1], c[3, 1])
    return int(np.ceil(x0)) + margin, int(np.ceil(y0)) + margin, int(np.floor(x1)) - margin, int(np.floor(y1)) - margin
