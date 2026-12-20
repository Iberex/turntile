"""
Recognise wooden Tetris blocks and how they lie, with depth only (no color).

Idea: we know exactly what every Tetris block looks like. So we try every block,
in every way it can lie or stand, at many places on the table, and compute what
the camera WOULD see. The one that looks most like the real image wins.

This also works when a block stands so close that the sensor is overexposed and
gives no depth: the outline of the block is still sharp.

Table coordinates in mm: x = right in the camera image, y = away from the camera,
z = up. The zero point is on the table, straight under the camera.
"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

# --- Size of the real blocks ----------------------------------------------------
UNIT_MM = 36.5       # side of one small Tetris square
THICK_MM = 32.0      # thickness of the wood

SHAPES = {           # the squares (column, row) of every block
    "I": [(0, 0), (1, 0), (2, 0), (3, 0)],
    "O": [(0, 0), (1, 0), (0, 1), (1, 1)],
    "T": [(0, 0), (1, 0), (2, 0), (1, 1)],
    "L": [(0, 0), (1, 0), (2, 0), (2, 1)],
    "J": [(0, 0), (1, 0), (2, 0), (0, 1)],
    "S": [(0, 0), (1, 0), (1, 1), (2, 1)],
    "Z": [(0, 1), (1, 1), (1, 0), (2, 0)],
}
# After how many degrees does the block look the same again, when lying flat?
TURN_FLAT = {"I": 180, "O": 90, "T": 360, "L": 360, "J": 360, "S": 180, "Z": 180}

MIN_HEIGHT_MM = 12   # lower than this is table
MAX_BLOCKS = 4
MAX_ERROR = 0.28     # a worse match than this is not a Tetris block


class Pose:
    """One block in one way of lying or standing: a few boxes in mm."""

    def __init__(self, shape, quarter, flat):
        self.shape, self.quarter, self.flat = shape, quarter, flat
        cells = SHAPES[shape]
        for _ in range(quarter):
            cells = [(-row, column) for column, row in cells]
        left, low = min(c for c, _ in cells), min(r for _, r in cells)
        self.cells = sorted((c - left, r - low) for c, r in cells)
        self.columns = max(c for c, _ in self.cells) + 1
        self.rows = max(r for _, r in self.cells) + 1
        self.build()

    def build(self):
        boxes = []
        for c0, c1, r0, r1 in merge_cells(self.cells):
            x0, x1 = [(c - self.columns / 2) * UNIT_MM for c in (c0, c1)]
            if self.flat:
                y0, y1 = [(r - self.rows / 2) * UNIT_MM for r in (r0, r1)]
                boxes.append((x0, x1, y0, y1, 0, THICK_MM))
            else:
                boxes.append((x0, x1, -THICK_MM / 2, THICK_MM / 2, r0 * UNIT_MM, r1 * UNIT_MM))
        self.boxes = np.array(boxes, np.float32)
        self.height = float(self.boxes[:, 5].max())
        if self.flat:
            self.turn = TURN_FLAT[self.shape]
        else:  # turned half a circle we see the back: the same for I and O
            same = {(self.columns - 1 - c, r) for c, r in self.cells} == set(self.cells)
            self.turn = 180 if same else 360

    @property
    def name(self):
        if self.flat:
            return "flat"
        return "upright" if self.rows > self.columns or self.shape == "O" else "on its side"


def merge_cells(cells):
    """Cover the squares with as few rectangles as possible: (c0, c1, r0, r1)."""
    best = None
    for swap in (False, True):
        todo = {(r, c) if swap else (c, r) for c, r in cells}
        boxes = []
        while todo:
            c, r = min(todo, key=lambda cell: (cell[1], cell[0]))
            end = c
            while (end, r) in todo:
                end += 1
            top = r
            while all((k, top) in todo for k in range(c, end)):
                todo -= {(k, top) for k in range(c, end)}
                top += 1
            boxes.append((r, top, c, end) if swap else (c, end, r, top))
        if best is None or len(boxes) < len(best):
            best = boxes
    return best


def all_poses(shapes="IOTLJSZ"):
    poses = []
    for shape in shapes:
        poses.append(Pose(shape, 0, True))
        seen = set()
        for quarter in range(4):
            pose = Pose(shape, quarter, False)
            # Seen from the back a standing block is mirrored: skip doubles.
            mirror = tuple(sorted((pose.columns - 1 - c, r) for c, r in pose.cells))
            if tuple(pose.cells) in seen or mirror in seen:
                continue
            seen.add(tuple(pose.cells))
            # A standing J is the same thing as a standing L seen from behind.
            if shape not in "JZ":
                poses.append(pose)
    return poses


class View:
    """The pixels of one camera image that we compare with."""

    def __init__(self, depth, overexposed, table, lens, step):
        up = np.asarray(table.normal, float)
        forward = np.array([0, 0, 1.0]) - up * up[2]
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, up)
        if right[0] < 0:
            right = -right
        self.axes = np.column_stack([right, forward, up])
        self.camera_height = float(table.distance)

        height = table.slope * depth + table.distance - table.error
        known = (depth > 0) & lens.usable
        block = table.heights(depth) > 0
        bright = overexposed & ~table.overexposed & lens.usable
        # Small loose specks are noise: they say nothing either.
        count, parts, stats, _ = cv2.connectedComponentsWithStats((block | bright).astype(np.uint8))
        speck = (stats[:, cv2.CC_STAT_AREA] < 80)[parts]
        block, bright, known = block & ~speck, bright & ~speck, known & ~speck
        # Pixels that were something else than table during calibration (cables)
        # and pixels without depth say nothing.
        ground = known & table.is_table & (height < MIN_HEIGHT_MM)
        self.block_image = block | bright

        pick = np.zeros(depth.shape, bool)
        pick[::step, ::step] = True
        pick &= lens.usable
        rays = (lens.rays[pick] @ self.axes).astype(np.float32)
        self.rays = rays
        self.depth = np.where(block & known, depth, 0)[pick].astype(np.float32)
        self.is_block = (block | bright)[pick]
        self.is_ground = (ground & ~bright)[pick]
        self.bright = bright[pick]
        self.area = float(self.is_block.sum())

    def crop(self, keep):
        new = object.__new__(View)
        new.__dict__.update(self.__dict__)
        for name in ("rays", "depth", "is_block", "is_ground", "bright"):
            setattr(new, name, getattr(self, name)[keep])
        return new


def render(view, pose, places):
    """Depth of one pose at many places (x, y, degrees): array places x pixels."""
    places = np.asarray(places, np.float32)
    turn = np.radians(places[:, 2:3])
    c, s = np.cos(turn), np.sin(turn)
    rx, ry, rz = view.rays.T
    # Turn the rays instead of the block: then every box is straight.
    inv_x = 1 / safe(c * rx + s * ry)
    inv_y = 1 / safe(-s * rx + c * ry)
    inv_z = 1 / safe(rz)[None]
    x = -(c * places[:, :1] + s * places[:, 1:2])
    y = -(-s * places[:, :1] + c * places[:, 1:2])
    z = view.camera_height
    result = np.full(inv_x.shape, 9999, np.float32)
    for x0, x1, y0, y1, z0, z1 in pose.boxes:
        near = np.zeros_like(result)
        far = np.full_like(result, 9999)
        for low, high, start, inverse in ((x0, x1, x, inv_x), (y0, y1, y, inv_y),
                                          (z0, z1, z, inv_z)):
            a, b = (low - start) * inverse, (high - start) * inverse
            near = np.maximum(near, np.minimum(a, b))
            far = np.minimum(far, np.maximum(a, b))
        hit = (near < far) & (near > 1)
        result = np.where(hit & (near < result), near, result)
    return result


def safe(values):
    return np.where(np.abs(values) < 1e-6, 1e-6, values).astype(np.float32)


def mismatch(view, seen):
    """How badly the computed depth images fit. 0 = perfect. One number per row."""
    covered = seen < 9000
    cost = (covered & view.is_ground) * 1.0          # block where we see table
    cost += (~covered & view.is_block) * 1.0         # nothing where we see a block
    cost += (covered & ~view.is_ground & ~view.is_block) * 0.15
    wrong = np.minimum(np.abs(seen - view.depth), 30) / 30
    cost += (covered & (view.depth > 0)) * wrong * 0.8
    cost += (covered & view.bright & (seen > 230)) * 0.5  # overexposed = close by
    return cost.sum(axis=1)


class Recognizer:
    def __init__(self, lens, shapes="IOTLJSZ"):
        self.lens = lens
        self.poses = all_poses(shapes)
        self.last = []  # what we found last time
        self.pool = ThreadPoolExecutor(4)  # the N5095 has 4 cores

    def find(self, depth, overexposed, table):
        """Return a list of blocks: dicts with shape, pose, x, y, angle, error."""
        coarse = View(depth, overexposed, table, self.lens, 8)
        medium = View(depth, overexposed, table, self.lens, 5)
        fine = View(depth, overexposed, table, self.lens, 3)
        if fine.area < 25:
            return []
        # Only look at the pixels around the blocks.
        coarse, medium, fine = [self.nearby(view) for view in (coarse, medium, fine)]

        # Quick check first: are it still the same blocks, maybe moved a little?
        if self.last:
            blocks, cost = self.polish(fine, self.last)
            found = self.report(fine, blocks)
            extra = fine.is_block & (self.draw(fine, blocks)[0] > 9000)  # something new?
            if cost < 0.15 * fine.area and extra.sum() < 25 and len(found) == len(blocks) and all(b["error"] < 0.1 for b in found):
                self.last = blocks
                return found

        # Build the scene block by block; keep a few alternatives on the way.
        scenes = [([], fine.area)]
        best = scenes[0]
        for _ in range(MAX_BLOCKS):
            grown = []
            for blocks, cost in scenes:
                for block in self.add_block(coarse, medium, blocks):
                    grown.append(self.polish(fine, blocks + [block]))
            grown.sort(key=lambda scene: scene[1])
            # Another block must explain a clear part of the image.
            if not grown or grown[0][1] > best[1] - max(12, 0.06 * fine.area):
                break
            best, scenes = grown[0], grown[:2]
            if best[1] < 0.07 * fine.area:
                break
        blocks, cost = best
        for _ in range(2):  # a last, precise adjustment
            blocks = self.polish(fine, blocks)[0] if blocks else blocks
        self.last = blocks
        return self.report(fine, blocks)

    def nearby(self, view):
        rays = view.rays
        block = rays[view.is_block]
        u, v = rays[:, 0] / np.linalg.norm(rays, axis=1), rays[:, 2] / np.linalg.norm(rays, axis=1)
        bu, bv = (block[:, [0, 2]] / np.linalg.norm(block, axis=1)[:, None]).T
        edge = 0.12
        return view.crop((u > bu.min() - edge) & (u < bu.max() + edge)
                         & (v > bv.min() - edge) & (v < bv.max() + edge))

    def draw(self, view, blocks):
        """Depth image of a list of (pose, place)."""
        seen = np.full((1, len(view.rays)), 9999, np.float32)
        for pose, place in blocks:
            seen = np.minimum(seen, render(view, pose, [place]))
        return seen

    def add_block(self, coarse, fine, blocks):
        """The best few new blocks to put next to the ones we already have."""
        others = self.draw(coarse, blocks)
        open_pixels = coarse.is_block & (others[0] > 9000)
        if open_pixels.sum() < max(4, 0.08 * coarse.area):
            return []
        rays = coarse.rays[open_pixels]

        def search(pose):
            found = []
            # Places where the middle of the block falls on a block pixel.
            spots = set()
            for level in (0.3, 0.7):
                z = pose.height * level
                down = rays[:, 2] < -1e-3 if z < coarse.camera_height else rays[:, 2] > 1e-3
                scale = (z - coarse.camera_height) / rays[down, 2]
                points = rays[down, :2] * scale[:, None]
                points = points[(points[:, 1] > 30) & (points[:, 1] < 420)]
                spots |= set(map(tuple, np.round(points / 20).astype(int)))
            if not spots:
                return found
            angles = np.arange(0, pose.turn, 22.5)
            places = np.array([(x * 20, y * 20, a) for x, y in spots for a in angles], np.float32)
            for start in range(0, len(places), 256):
                part = places[start:start + 256]
                cost = mismatch(coarse, np.minimum(others, render(coarse, pose, part)))
                for k in np.argsort(cost)[:4]:
                    found.append((cost[k], pose, part[k]))
            return found

        candidates = sum(self.pool.map(search, self.poses), [])
        candidates.sort(key=lambda item: item[0])

        # Refine the best ones, at most 2 per pose.
        others = self.draw(fine, blocks)
        used, chosen = {}, []
        for _, pose, place in candidates:
            if used.get(id(pose), 0) >= 2:
                continue
            used[id(pose)] = used.get(id(pose), 0) + 1
            chosen.append((pose, place))
            if len(chosen) >= 20:
                break
        refined = list(self.pool.map(
            lambda item: self.refine(fine, others, *item, rounds=5, spread=(10, 10, 12)), chosen))
        refined.sort(key=lambda item: item[0])
        return [(pose, place) for _, pose, place in refined[:3]]

    def refine(self, view, others, pose, place, rounds=6, spread=(8, 8, 10)):
        """Move and turn one block a little until it fits best."""
        rng = np.random.default_rng(1)  # own generator: threads cannot share one
        place, spread = np.array(place, np.float32), np.array(spread, np.float32)
        best = None
        for _ in range(rounds):
            tries = place + rng.normal(0, 1, (28, 3)).astype(np.float32) * spread
            tries[0] = place
            cost = mismatch(view, np.minimum(others, render(view, pose, tries)))
            k = int(np.argmin(cost))
            place, best = tries[k], float(cost[k])
            spread = spread * 0.6
        return best, pose, place

    def polish(self, view, blocks):
        """Refine all blocks together, one after the other."""
        blocks, cost = list(blocks), None
        for _ in range(2 if len(blocks) > 1 else 1):
            for i, (pose, place) in enumerate(blocks):
                others = self.draw(view, blocks[:i] + blocks[i + 1:])
                cost, pose, place = self.refine(view, others, pose, place, 4, (5, 5, 5))
                blocks[i] = (pose, place)
        return blocks, cost

    def report(self, view, blocks):
        result = []
        whole = self.draw(view, blocks)[0]
        for i, (pose, place) in enumerate(blocks):
            alone = render(view, pose, [place])[0]
            mine = (alone < 9000) & (alone <= whole + 0.01)
            if mine.sum() < 8:
                continue
            one = view.crop(mine)
            error = float(mismatch(one, alone[mine][None])[0] / mine.sum())
            result.append({"shape": pose.shape, "pose": pose.name, "flat": pose.flat,
                           "cells": pose.cells, "x": float(place[0]), "y": float(place[1]),
                           "angle": float(place[2] % pose.turn), "error": error,
                           "known": error < MAX_ERROR and float(place[1]) > 55})
        return result
