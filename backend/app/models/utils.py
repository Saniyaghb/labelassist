import cv2
import numpy as np


def mask_to_polygon(mask: np.ndarray, eps_frac: float = 0.002):
    """Boolean mask -> simplified polygon of the largest outer contour.

    Holes and secondary components are dropped (documented limitation).
    Returns [[x, y], ...] or None if the mask is empty/too small.
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 4:
        return None
    c = cv2.approxPolyDP(c, eps_frac * cv2.arcLength(c, True), True)
    pts = c.reshape(-1, 2)
    if len(pts) < 3:
        return None
    return [[float(x), float(y)] for x, y in pts]


def polygon_bbox(poly):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]


def polygon_area(poly) -> float:
    s = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0
