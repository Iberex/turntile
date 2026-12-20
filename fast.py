"""
The two heavy computations of recognize.py, compiled to machine code by numba.

They give the same answers as the numpy versions, only faster. numba is optional:
without it recognize.py keeps using numpy. The first start after a change is
slower, because the code is compiled once and then saved in __pycache__.
"""

import numba
import numpy as np

SETTINGS = dict(nogil=True, cache=True, fastmath=True, error_model="numpy")


@numba.njit(**SETTINGS)
def render(rx, ry, rz, boxes, places, height):
    """Depth of one pose at many places: array places x pixels."""
    count, pixels = places.shape[0], rx.shape[0]
    result = np.empty((count, pixels), np.float32)
    zero, one, far_away = np.float32(0), np.float32(1), np.float32(9999)
    half, tiny = np.float32(0.5), np.float32(1e-7)  # never divide by zero
    inv_z = np.empty(pixels, np.float32)
    for i in range(pixels):
        inv_z[i] = one / (rz[i] + tiny)
    inv_x, inv_y = np.empty(pixels, np.float32), np.empty(pixels, np.float32)
    for p in range(count):
        turn = places[p, 2] * np.float32(np.pi / 180)
        c, s = np.cos(turn), np.sin(turn)
        x = -(c * places[p, 0] + s * places[p, 1])
        y = s * places[p, 0] - c * places[p, 1]
        row = result[p]
        for i in range(pixels):
            inv_x[i] = one / (c * rx[i] + s * ry[i] + tiny)
            inv_y[i] = one / (c * ry[i] - s * rx[i] + tiny)
            row[i] = far_away
        for b in range(boxes.shape[0]):
            middle_x = (boxes[b, 0] + boxes[b, 1]) * half - x
            middle_y = (boxes[b, 2] + boxes[b, 3]) * half - y
            half_x = (boxes[b, 1] - boxes[b, 0]) * half
            half_y = (boxes[b, 3] - boxes[b, 2]) * half
            low, high = boxes[b, 4] - height, boxes[b, 5] - height
            for i in range(pixels):
                a, d = low * inv_z[i], high * inv_z[i]
                near, far = max(min(a, d), one), max(a, d)
                middle, size = middle_x * inv_x[i], abs(inv_x[i]) * half_x
                near, far = max(near, middle - size), min(far, middle + size)
                middle, size = middle_y * inv_y[i], abs(inv_y[i]) * half_y
                near, far = max(near, middle - size), min(far, middle + size)
                row[i] = min(row[i], near if near < far else far_away)
    return result


@numba.njit(**SETTINGS)
def mismatch(seen, cover, measured, depth, wrong, close, empty_cost, weight, scale):
    """How badly computed depth images fit. One number per row."""
    cost = np.empty(seen.shape[0], np.float32)
    zero, far_away = np.float32(0), np.float32(9000)
    for p in range(seen.shape[0]):
        row = seen[p]
        total = np.float32(empty_cost)
        for i in range(row.shape[0]):
            total += cover[i] if row[i] < far_away else zero
        for k in range(measured.shape[0]):
            i = measured[k]
            off = min(abs(row[i] - depth[i]), scale)
            total += off * wrong[i] if row[i] <= far_away else zero
        for k in range(close.shape[0]):
            value = row[close[k]]
            if value > 230 and value < far_away:
                total += np.float32(0.5)
        cost[p] = total * weight
    return cost
