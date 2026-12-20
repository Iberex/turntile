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

import cv2
import numpy as np

try:
    import fast  # compiled versions of the two heavy computations, needs numba
except ImportError:
    fast = None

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
MAX_BLOCKS = 4       # in one group of touching blocks
MAX_GROUPS = 5       # separate things on the table that we look at
MIN_PIXELS = 80      # a block with fewer visible pixels is not reliable
MIN_GAIN = 220       # a block must explain at least this many pixels
DEPTH_SCALE_MM = 20  # a depth error this big counts as completely wrong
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

    def __init__(self, depth, overexposed, table, lens):
        up = np.asarray(table.normal, float)
        forward = np.array([0, 0, 1.0]) - up * up[2]
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, up)
        if right[0] < 0:
            right = -right
        self.axes = np.column_stack([right, forward, up]).astype(np.float32)
        self.camera_height = float(table.distance)
        self.lens = lens

        height = table.slope * depth + table.distance - table.error
        known = (depth > 0) & lens.usable
        block = table.heights(depth) > 0
        self.bright = overexposed & ~table.overexposed & lens.usable
        self.block = block | self.bright
        self.depth = np.where(known, depth, 0).astype(np.float32)
        # Pixels that were something else than table during calibration (cables)
        # and pixels without depth say nothing.
        self.ground = known & table.is_table & (height < MIN_HEIGHT_MM) & ~self.bright

    def groups(self):
        """Split the image into separate things on the table, biggest first."""
        count, parts, stats, _ = cv2.connectedComponentsWithStats(self.block.astype(np.uint8))
        order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
        for k in order[:MAX_GROUPS]:
            if stats[k, cv2.CC_STAT_AREA] >= MIN_GAIN:
                yield Group(self, parts == k, stats[k])


class Group:
    """One thing on the table. Other things in the image are ignored."""

    def __init__(self, view, mine, stats):
        x, y, w, h, self.area = [int(v) for v in stats]
        edge = 14
        self.box = (slice(max(0, y - edge), y + h + edge), slice(max(0, x - edge), x + w + edge))
        self.view, self.mine = view, mine

    def pixels(self, wanted):
        """Every n-th pixel, so that about 'wanted' pixels are on the block."""
        step = max(2, round(np.sqrt(self.area / wanted)))
        cut = (self.box[0], self.box[1])
        pick = np.zeros(self.mine[cut].shape, bool)
        pick[step // 2::step, step // 2::step] = True
        pick &= self.view.lens.usable[cut]
        return Pixels(self.view, cut, pick, self.mine[cut], step)


class Pixels:
    """A selection of pixels, with what it costs to see a block there or not."""

    def __init__(self, view, cut, pick, mine, step):
        self.weight = step * step  # how many real pixels one of ours stands for
        self.grid = pick[step // 2::step, step // 2::step]
        self.camera_height = view.camera_height
        self.rays = (view.lens.rays[cut][pick] @ view.axes).astype(np.float32)
        self.is_block = mine[pick]
        self.near = self.is_block & view.bright[cut][pick]  # overexposed = close by
        ground = view.ground[cut][pick] & ~self.is_block
        self.depth = np.where(self.is_block | ground, view.depth[cut][pick], 0)
        self.empty_cost = float(self.is_block.sum())
        # Extra cost of seeing a block at this pixel, compared with seeing nothing.
        # Where we know the depth, the difference in depth is added to this. So the
        # lowest edge of a block, which looks almost like table, costs almost nothing.
        self.cover = np.where(self.is_block, -1.0, np.where(ground, 0.0, 0.15)).astype(np.float32)
        self.wrong = np.where(self.is_block, 0.8, 1.0).astype(np.float32) / DEPTH_SCALE_MM
        self.prepare()

    def prepare(self):
        self.measured = np.flatnonzero(self.depth > 0)
        self.close = np.flatnonzero(self.near)

    def around(self, pose, place, margin):
        """Only the pixels that this block can reach when it moves a little."""
        bigger = object.__new__(Pose)
        bigger.boxes = pose.boxes + np.array([-margin, margin] * 3, np.float32)
        keep = render(self, bigger, [place])[0] < 9000
        new = object.__new__(Pixels)
        new.__dict__.update(self.__dict__)
        for name in ("rays", "is_block", "near", "depth", "cover", "wrong"):
            setattr(new, name, getattr(self, name)[keep])
        new.prepare()
        return new, keep

    def solid(self, pixels):
        """How many real pixels of these are in a solid patch, not a thin edge."""
        image = np.zeros(self.grid.shape, np.uint8)
        image[self.grid] = pixels
        return int(cv2.erode(image, np.ones((3, 3), np.uint8), borderValue=0).sum()) * self.weight
    def mismatch(self, seen):
        """How badly computed depth images fit, in real pixels. One number per row."""
        if fast:
            return fast.mismatch(seen, self.cover, self.measured, self.depth, self.wrong,
                                 self.close, self.empty_cost, self.weight,
                                 np.float32(DEPTH_SCALE_MM))
        cost = (seen < 9000).astype(np.float32) @ self.cover + self.empty_cost
        part = seen[:, self.measured]
        wrong = np.abs(part - self.depth[self.measured])
        np.minimum(wrong, DEPTH_SCALE_MM, out=wrong)
        wrong[part > 9000] = 0
        cost += wrong @ self.wrong[self.measured]
        if len(self.close):
            part = seen[:, self.close]
            cost += ((part > 230) & (part < 9000)).sum(axis=1) * 0.5
        return cost * self.weight


def render(pixels, pose, places):
    """Depth of one pose at many places (x, y, degrees): array places x pixels."""
    places = np.asarray(places, np.float32)
    if fast:
        rx, ry, rz = np.ascontiguousarray(pixels.rays.T)
        return fast.render(rx, ry, rz, pose.boxes, places, np.float32(pixels.camera_height))
    turn = np.radians(places[:, 2:3])
    c, s = np.cos(turn), np.sin(turn)
    rx, ry, rz = pixels.rays.T
    # Turn the rays instead of the block: then every box is straight.
    tiny = np.float32(1e-7)  # never divide by zero
    inv_x = 1 / (c * rx + s * ry + tiny)
    inv_y = 1 / (c * ry - s * rx + tiny)
    inv_z = 1 / (rz + tiny)
    x = -(c * places[:, :1] + s * places[:, 1:2])
    y = s * places[:, :1] - c * places[:, 1:2]
    z = pixels.camera_height
    result = None
    for x0, x1, y0, y1, z0, z1 in pose.boxes:
        a, b = (z0 - z) * inv_z, (z1 - z) * inv_z
        near, far = np.maximum(np.minimum(a, b), 1), np.maximum(a, b)
        for low, high, start, inverse in ((x0, x1, x, inv_x), (y0, y1, y, inv_y)):
            # Middle of the box -+ half its size: cheaper than sorting both sides.
            middle = ((low + high) / 2 - start) * inverse
            half = np.abs(inverse) * ((high - low) / 2)
            near = np.maximum(near, middle - half)
            far = np.minimum(far, np.add(middle, half, out=middle))
        near[near >= far] = 9999
        result = near if result is None else np.minimum(result, near, out=result)
    return result



class Recognizer:
    def __init__(self, lens, shapes="IOTLJSZ"):
        self.lens = lens
        self.poses = all_poses(shapes)
        self.last = []      # what we found last time
        self.rejected = []  # things that are not blocks, such as cables
        self.leftover = 0   # pixels that no block could explain last time

    def find(self, depth, overexposed, table):
        """Return a list of blocks: dicts with shape, pose, x, y, angle, error."""
        view = View(depth, overexposed, table, self.lens)
        blocks, result, rejected, leftover = [], [], [], 0
        for group in view.groups():
            if any((group.mine & old).sum() > 0.9 * (group.mine | old).sum() for old in self.rejected):
                rejected.append(group.mine)
                continue  # looks the same as last time: still not a block
            fine = group.pixels(700)
            found = self.follow(fine) or self.search(group, fine)
            answers = self.report(fine, found)
            known = [block for block, answer in zip(found, answers) if answer["known"]]
            if known:
                leftover = max(leftover, self.unexplained(fine, known))
            if not any(answer["known"] for answer in answers):
                rejected.append(group.mine)
            for block, answer in zip(found, answers):
                # A block behind another one can be split in two groups: keep one.
                double = any(b["shape"] == answer["shape"]
                             and np.hypot(b["x"] - answer["x"], b["y"] - answer["y"]) < 25
                             for b in result)
                if not double:
                    blocks.append(block)
                    result.append(answer)
        self.last = [block for block, answer in zip(blocks, result) if answer["known"]]
        self.rejected, self.leftover = rejected, leftover
        return result

    def follow(self, fine):
        """Quick check: are they still the same blocks, maybe moved a little?"""
        blocks = []
        for block in self.last:
            covered = self.draw(fine, [block])[0] < 9000
            if covered.sum() > 8 and fine.is_block[covered].mean() > 0.5:
                blocks.append(block)
        if not blocks:
            return None
        blocks, cost = self.polish(fine, blocks, spread=(5, 5, 5))
        extra = self.unexplained(fine, blocks) - self.leftover
        good = extra < MIN_PIXELS and cost < 0.2 * fine.empty_cost * fine.weight + self.leftover * 2
        return blocks if good and all(b["error"] < 0.18 for b in self.report(fine, blocks)) else None

    def unexplained(self, fine, blocks):
        """Pixels of something solid that is not one of these blocks."""
        return fine.solid(fine.is_block & (self.draw(fine, blocks)[0] > 9000))

    def search(self, group, fine):
        """Build the scene block by block; keep a few alternatives on the way."""
        coarse, medium = group.pixels(130), group.pixels(300)
        scenes = [([], group.area)]
        best = scenes[0]
        for _ in range(MAX_BLOCKS):
            grown = []
            for blocks, _ in scenes:
                new = [blocks + [block] for block in self.add_block(coarse, medium, blocks)]
                grown += [self.polish(medium, scene) for scene in new]
            grown.sort(key=lambda scene: scene[1])
            # Another block must explain a clear part of the image.
            if not grown or grown[0][1] > best[1] - MIN_GAIN:
                break
            best, scenes = grown[0], grown[:2]
            if self.unexplained(fine, best[0]) < MIN_PIXELS:
                break  # nothing left that could be a block
        blocks = best[0]
        if blocks:  # last, precise adjustments
            blocks, _ = self.polish(fine, blocks, spread=(4, 4, 4))
            blocks, _ = self.polish(fine, blocks, spread=(1.5, 1.5, 1.5))
        return blocks

    def draw(self, pixels, blocks):
        """Depth image of a list of (pose, place)."""
        seen = np.full((1, len(pixels.rays)), 9999, np.float32)
        for pose, place in blocks:
            seen = np.minimum(seen, render(pixels, pose, [place]))
        return seen

    def add_block(self, coarse, medium, blocks):
        """The best few new blocks to put next to the ones we already have."""
        others = self.draw(coarse, blocks)
        open_pixels = coarse.is_block & (others[0] > 9000)
        if open_pixels.sum() * coarse.weight < MIN_GAIN / 2:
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
            places = np.array([(x * 20, y * 20, a) for x, y in sorted(spots) for a in angles],
                              np.float32)
            for start in range(0, len(places), 128):
                part = places[start:start + 128]
                cost = coarse.mismatch(np.minimum(others, render(coarse, pose, part)))
                for k in np.argsort(cost)[:4]:
                    found.append((cost[k], pose, part[k]))
            return found

        candidates = sum(map(search, self.poses), [])
        candidates.sort(key=lambda item: item[0])

        # Refine the best ones, at most 3 per pose.
        others = self.draw(medium, blocks)
        used, chosen = {}, []
        for _, pose, place in candidates:
            if used.get(id(pose), 0) >= 3:
                continue
            used[id(pose)] = used.get(id(pose), 0) + 1
            chosen.append((pose, place))
            if len(chosen) >= 18:
                break
        refined = [self.refine(medium, others, *item, rounds=5, spread=(10, 10, 12))
                   for item in chosen]
        refined.sort(key=lambda item: item[0])
        return [(pose, place) for _, pose, place in refined[:3]]

    def refine(self, pixels, others, pose, place, rounds, spread):
        """Move and turn one block a little until it fits best."""
        rng = np.random.default_rng(1)  # always the same steps: steady answers
        place, spread = np.array(place, np.float32), np.array(spread, np.float32)
        # Pixels far from the block do not change: count them only once.
        everywhere = pixels
        pixels, keep = pixels.around(pose, place, 2.5 * float(spread[0]) + 5)
        outside = everywhere.mismatch(others)[0] - pixels.mismatch(others[:, keep])[0]

        others, best = others[:, keep], None
        for _ in range(rounds):
            tries = place + rng.normal(0, 1, (28, 3)).astype(np.float32) * spread
            tries[0] = place
            cost = pixels.mismatch(np.minimum(others, render(pixels, pose, tries)))
            k = int(np.argmin(cost))
            place, best = tries[k], float(cost[k] + outside)
            spread = spread * 0.6
        return best, pose, place

    def polish(self, pixels, blocks, spread=(5, 5, 5)):
        """Refine all blocks together, one after the other."""
        blocks, cost = list(blocks), None
        for _ in range(2 if len(blocks) > 1 else 1):
            for i, (pose, place) in enumerate(blocks):
                others = self.draw(pixels, blocks[:i] + blocks[i + 1:])
                cost, pose, place = self.refine(pixels, others, pose, place, 4, spread)
                blocks[i] = (pose, place)
        return blocks, cost

    def report(self, pixels, blocks):
        """Describe the blocks. 'error' says how badly the visible part fits."""
        result = []
        alone = [render(pixels, pose, [place])[0] for pose, place in blocks]
        for (pose, place), seen in zip(blocks, alone):
            mine = (seen < 9000) & (seen <= np.min(alone, axis=0) + 0.01)
            error = 1.0
            if mine.sum() * pixels.weight >= MIN_PIXELS:
                cost = np.maximum(pixels.cover, 0)
                wrong = np.minimum(np.abs(seen - pixels.depth), DEPTH_SCALE_MM) * pixels.wrong
                cost = cost + np.where(pixels.depth > 0, wrong, 0)
                cost = cost + np.where(pixels.near & (seen > 230), 0.5, 0)
                error = float(cost[mine].mean())
            result.append({"shape": pose.shape, "pose": pose.name, "flat": pose.flat,
                           "cells": pose.cells, "x": float(place[0]), "y": float(place[1]),
                           "angle": float(place[2] % pose.turn), "error": error,
                           "known": error < MAX_ERROR and float(place[1]) > 55})
        return result