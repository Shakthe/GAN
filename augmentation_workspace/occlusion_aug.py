"""
Occlusion-aware augmentation: synthetic hand-to-face occlusion.

New augmentation step (Task 1) that lives ALONGSIDE the existing
affine / color-jitter / Gaussian-noise pipeline in augment.py — it does
not modify or replace any of those. Motivation: failure analysis (paper
Fig. 6) showed the primary failure mode is misclassifying a "distracted"
student as "focused" when a hand resting on the chin/cheek occludes the
lower-face landmarks.

Design (approved parameters):
- Face located with an OpenCV DNN detector (res10 SSD) first, falling back to
  Haar cascades (frontal then profile); the largest detected face is used. The
  DNN recovers tilted / downward-facing heads that frontal Haar misses — and
  those are exactly our target pose.
- A neutral occluder patch is placed over the LOWER FACE (chin / mouth /
  cheek region), sized and positioned relative to the detected face box.
- These are wide webcam shots (face is a small part of the frame), so the
  patch is placed relative to the FACE, not the image. When NO face is
  localized by either detector, occlusion is SKIPPED (image left clean) rather
  than blind-patched, so every materialized occlusion is a real face occlusion.

The function is deterministic given an explicit numpy Generator (rng), so
the materialized dataset is fully reproducible.
"""

import os
import cv2
import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))

# Primary detector: OpenCV DNN res10 SSD face detector (robust to tilted /
# downward-facing heads, which frontal Haar misses — and those are exactly
# our target pose). Model files fetched from OpenCV's official repos.
_DNN_PROTO = os.path.join(_HERE, "models", "deploy.prototxt")
_DNN_MODEL = os.path.join(_HERE, "models", "res10_300x300_ssd_iter_140000.caffemodel")
_DNN = cv2.dnn.readNetFromCaffe(_DNN_PROTO, _DNN_MODEL)
_DNN_CONF = 0.5  # min detection confidence

# Secondary fallback: Haar cascades (ship with opencv-python).
_FRONTAL = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
_PROFILE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_profileface.xml"
)


def _detect_dnn(arr_rgb):
    """Largest DNN-detected face as (x, y, w, h), or None."""
    H, W = arr_rgb.shape[:2]
    bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
    blob = cv2.dnn.blobFromImage(
        cv2.resize(bgr, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0)
    )
    _DNN.setInput(blob)
    det = _DNN.forward()
    best = None
    best_area = 0
    for i in range(det.shape[2]):
        conf = float(det[0, 0, i, 2])
        if conf < _DNN_CONF:
            continue
        x0, y0, x1, y1 = (det[0, 0, i, 3:7] * np.array([W, H, W, H]))
        w, h = x1 - x0, y1 - y0
        if w <= 0 or h <= 0:
            continue
        if w * h > best_area:
            best_area = w * h
            best = (int(x0), int(y0), int(w), int(h))
    return best


def _detect_haar(gray):
    """Largest Haar-detected face as (x, y, w, h), or None. Frontal then profile."""
    faces = _FRONTAL.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if len(faces) == 0:
        faces = _PROFILE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: int(f[2]) * int(f[3]))


def _detect_face(arr_rgb):
    """DNN first, then Haar. Returns (box, method) where method in {'dnn','haar',None}."""
    box = _detect_dnn(arr_rgb)
    if box is not None:
        return box, "dnn"
    box = _detect_haar(cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2GRAY))
    if box is not None:
        return box, "haar"
    return None, None


def apply_hand_occlusion(img, rng=None, return_meta=False):
    """
    Apply a synthetic hand-to-face occlusion patch over the lower face.

    Parameters
    ----------
    img : PIL.Image  (RGB)
    rng : np.random.Generator, optional (for reproducibility)
    return_meta : if True, also return a dict with detection/placement info.

    Returns
    -------
    PIL.Image (RGB), or (PIL.Image, meta_dict) if return_meta.
    """
    if rng is None:
        rng = np.random.default_rng()

    arr = np.array(img.convert("RGB"))
    H, W = arr.shape[:2]

    face, method = _detect_face(arr)
    if face is None:
        # No face localized -> skip occlusion (leave image clean) rather than
        # blind-patch, so every materialized occlusion is a real face occlusion.
        meta = {"detected": False, "method": None, "applied": False, "box": None}
        return (img, meta) if return_meta else img

    fx, fy, fw, fh = (float(v) for v in face)

    # Patch geometry relative to the face box (approved ranges).
    pw = rng.uniform(0.55, 0.95) * fw          # width  0.55-0.95 of face width
    ph = rng.uniform(0.45, 0.70) * fh          # height 0.45-0.70 of face height
    top = fy + 0.45 * fh                        # anchored to lower face
    x_center = fx + fw / 2.0 + rng.uniform(-0.15, 0.15) * fw  # cheek/chin jitter

    x0 = int(round(x_center - pw / 2.0))
    y0 = int(round(top))
    x1 = int(round(x_center + pw / 2.0))
    y1 = int(round(top + ph))

    # Clip to image bounds.
    x0 = max(0, min(x0, W - 1))
    x1 = max(0, min(x1, W))
    y0 = max(0, min(y0, H - 1))
    y1 = max(0, min(y1, H))
    if x1 <= x0 or y1 <= y0:
        meta = {"detected": True, "method": method, "applied": False, "box": None}
        return (img, meta) if return_meta else img

    # Neutral occluder fill (value U(100,150)) + light Gaussian texture so
    # it reads as a soft occluder rather than a flat block.
    v = rng.uniform(100, 150)
    patch = np.full((y1 - y0, x1 - x0, 3), v, dtype=np.float32)
    patch += rng.normal(0.0, 5.0, patch.shape)
    arr[y0:y1, x0:x1] = np.clip(patch, 0, 255).astype(np.uint8)

    out = Image.fromarray(arr)
    meta = {"detected": True, "method": method, "applied": True, "box": (x0, y0, x1, y1)}
    return (out, meta) if return_meta else out
