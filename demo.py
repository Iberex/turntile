"""
Femto Bolt demo: recognise wooden Tetris blocks with the depth sensor (no color).

Made for this set-up: the camera stands low on the table (about 10 cm high) and
looks down at an angle. The blocks lie in front of it, 10 to 40 cm away.

Controls:
    C        calibrate: save the EMPTY table as background
    Q / ESC  quit

How it works:
    1. calibration finds the table: the biggest flat surface nearby
    2. every pixel becomes a 3D point, and we compute its height above the table
    3. every area that sticks out becomes a contour
    4. we measure the length, width and height of each block in mm
    5. the proportions of those three sizes tell us which block it is

Very close to the lens the sensor is overexposed and gives no depth. We see that
in the infrared image of the same sensor, and use it as "something stands here".
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
from pyorbbecsdk import Config, Context, OBError, OBFormat, OBSensorType, Pipeline

# --- Settings you may want to change -----------------------------------------
# The wide-angle mode is the only one that can measure this close to the lens.
SENSOR_SIZE, FPS = 512, 15
STEP = 2                 # use every 2nd pixel: 4x less work for the processor
SIZE = SENSOR_SIZE // STEP
CALIBRATION_FRAMES = 30  # frames averaged for the background (about 2 seconds)
MIN_HEIGHT_MM = 12       # anything lower than this counts as table
MAX_HEIGHT_MM = 200      # anything higher is ignored (arms, people)
MAX_DISTANCE_MM = 400    # ignore everything further away than this
MIN_LONGEST_MM = 45      # a block has at least one side this long...
MIN_MIDDLE_MM = 20       # ...and a second side this long, the rest is noise
MAX_O_MM = 110           # an O is never bigger than this (a hand or arm is)
OVEREXPOSED = 65000      # infrared brightness that means "too close" (max 65535)
VIEW_NEAR_MM, VIEW_FAR_MM = 60, 500  # color range of the plain depth image
VIEW_HEIGHT_MM = 100     # color range of the height image after calibration
WINDOW_SCALE = 3         # enlarge the small image on screen

WINDOW = "Femto Bolt - Tetris blocks"
BACKGROUND_FILE = Path(__file__).with_name("background.npz")
LABEL_COLORS = {"O": (0, 255, 255), "I": (255, 255, 0), "?": (170, 170, 170)}  # BGR


# --- Geometry: from pixels to mm on the table -----------------------------------
class Lens:
    """Lens data from the SDK. A wide-angle lens bends the image; we undo that."""

    def __init__(self, matrix, distortion):
        self.matrix, self.distortion = matrix, distortion
        x, y = np.meshgrid(np.arange(0, SENSOR_SIZE, STEP), np.arange(0, SENSOR_SIZE, STEP))
        pixels = np.column_stack([x.ravel(), y.ravel()]).astype(np.float64)

        # Find the straight direction of every pixel: start with a guess and
        # correct it until bending it again gives the pixel we started with.
        focal = np.array([matrix[0, 0], matrix[1, 1]])
        straight = (pixels - matrix[:2, 2]) / focal
        for _ in range(60):
            straight += 0.7 * (pixels - self.to_sensor(straight)) / focal
        error = np.linalg.norm(pixels - self.to_sensor(straight), axis=1)

        # Direction * depth = 3D point in mm.
        self.rays = np.column_stack([straight, np.ones(len(straight))])
        self.rays = self.rays.reshape(SIZE, SIZE, 3).astype(np.float32)
        self.usable = (error < 0.5).reshape(SIZE, SIZE)  # not the outer corners

        # How much area one pixel covers at a distance of 1 mm.
        down, right = np.gradient(self.rays[..., :2], axis=(0, 1))
        self.pixel_area = np.abs(right[..., 0] * down[..., 1] - right[..., 1] * down[..., 0])

    def to_sensor(self, directions):
        points = np.column_stack([directions, np.ones(len(directions))])
        return cv2.projectPoints(points, np.zeros(3), np.zeros(3),
                                 self.matrix, self.distortion)[0][:, 0]

    def to_pixels(self, points):
        """3D points in mm -> pixel positions in our smaller image."""
        return self.to_sensor(points[:, :2] / points[:, 2:]) / STEP


class Table:
    """The flat surface that the blocks lie on."""

    def __init__(self, normal, distance, background, overexposed, lens):
        self.normal = normal      # direction straight up from the table
        self.distance = distance  # height of the camera above the table
        self.rays = lens.rays
        self.overexposed = overexposed  # was already too bright without blocks
        # Two directions along the table surface, at right angles to each other.
        along = np.cross(normal, [0, 1, 0] if abs(normal[1]) < 0.9 else [1, 0, 0])
        along = along / np.linalg.norm(along)
        self.axes = np.column_stack([along, np.cross(normal, along)]).astype(np.float32)

        self.slope = (lens.rays @ normal).astype(np.float32)
        # The measured table is never perfectly flat. Remember the small errors
        # of the empty table, so we can subtract them from every new image.
        error = self.slope * background + distance
        self.is_table = (background > 0) & (np.abs(error) < 12)
        self.error = np.where(self.is_table, error, 0).astype(np.float32)

        # The closest background distance around every pixel. Something new must
        # be closer than that, so flickering edges of cables do not count.
        filled = np.where(background > 0, background, 9999).astype(np.float32)
        self.closest = cv2.erode(filled, np.ones((5, 5), np.uint8))

        # A small map of the table seen from above (1 cell = 5 mm), to ignore
        # everything that is not right above the table, such as people behind it.
        nearby = self.is_table & (background < MAX_DISTANCE_MM)
        points = (lens.rays * background[..., None])[nearby] @ self.axes
        self.corner = points.min(axis=0)
        cells = ((points - self.corner) / 5).astype(np.int32)
        self.map = np.zeros((cells[:, 1].max() + 1, cells[:, 0].max() + 1), np.uint8)
        cv2.fillConvexPoly(self.map, cv2.convexHull(cells), 1)

    def heights(self, depth):
        """Height above the table in mm for every pixel, 0 = nothing there."""
        height = self.slope * depth + self.distance - self.error
        keep = (depth > 0) & (depth < MAX_DISTANCE_MM) & (depth < self.closest - 5)
        keep &= (height > MIN_HEIGHT_MM) & (height < MAX_HEIGHT_MM)

        # Keep only the points that are right above the table.
        rows, columns = np.nonzero(keep)
        points = self.rays[rows, columns] * depth[rows, columns, None]
        cells = np.floor((points @ self.axes - self.corner) / 5).astype(np.int32)
        on_map = ((cells >= 0) & (cells < self.map.shape[::-1])).all(axis=1)
        on_map[on_map] = self.map[cells[on_map, 1], cells[on_map, 0]] > 0

        result = np.zeros(depth.shape, np.float32)
        result[rows[on_map], columns[on_map]] = height[rows[on_map], columns[on_map]]
        return result


def find_table(background, overexposed, lens):
    """Find the biggest flat surface near the camera. Returns (table, warning)."""
    points = lens.rays * background[..., None]
    nearby = points[(background > 0) & (background < MAX_DISTANCE_MM) & lens.usable]
    if len(nearby) < 2000:
        return None, "No table found - point the camera at the table, press C"

    # Try planes through 3 random points and keep the one that fits most points.
    rng = np.random.default_rng(0)
    sample = nearby[rng.choice(len(nearby), 2000, replace=False)]
    best, best_count = None, 0
    for _ in range(300):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        size = np.linalg.norm(normal)
        if size < 500:
            continue  # the three points are almost on one line
        fits = np.abs((sample - a) @ (normal / size)) < 4
        if fits.sum() > best_count:
            best, best_count = (normal / size, a), fits.sum()
    if best is None or best_count < 0.2 * len(sample):
        return None, "No flat table found - empty the table, press C"

    # Refine: best plane through all nearby points that fit.
    normal, point = best
    for _ in range(5):
        fitting = nearby[np.abs((nearby - point) @ normal) < 6]
        point = fitting.mean(axis=0)
        normal = np.linalg.eigh(np.cov((fitting - point).T))[1][:, 0]
    if normal[2] > 0:
        normal = -normal  # let it point from the table towards the camera
    table = Table(normal, -normal @ point, background, overexposed, lens)

    warning = ""
    if camera_angle(table) > 75:
        warning = "Camera looks too low over the table - aim more downwards"
    return table, warning


def camera_angle(table):
    """Angle of the camera in degrees: 0 = looking straight down."""
    return np.degrees(np.arccos(min(1.0, abs(table.normal[2]))))


# --- Block detection ---------------------------------------------------------------
def classify(length, width, height, is_rectangle):
    """Return 'O', 'I' or '?' from the three sizes of a block.

    Sorting the sizes makes the answer independent of how the block lies:
        O (2x2): the two longest sizes are equal           -> ratio 1
        I (1x4): the longest is 4x the second longest      -> ratio 4
        L, T, S, Z (3x2): ratio 1.5, so they become '?'
    The shortest size is not used. That helps, because the back of a tall
    block is hidden and then we cannot see how thick it is.
    'is_rectangle' is False when the top face has missing corners or is an
    irregular shape, such as a hand.
    """
    longest, middle, _ = sorted((length, width, height), reverse=True)
    ratio = longest / middle
    if not is_rectangle:
        return "?"
    if ratio < 1.25 and longest < MAX_O_MM:
        return "O"
    if 2.8 < ratio < 5.5:
        return "I"
    return "?"


def describe_pose(length, width, height):
    """Say in words how the block lies on the table."""
    shortest, _, longest = sorted((length, width, height))
    if height < 1.3 * shortest:
        return "flat"
    if height > longest / 1.3:
        return "standing"
    return "on its side"


def find_blocks(depth, overexposed, table, lens):
    """Find everything on the table. Returns (height image, list of blocks)."""
    # A small median filter removes single noisy pixels.
    depth = cv2.medianBlur(depth.astype(np.float32), 3)
    height = table.heights(depth)

    # A block = pixels above the table + pixels that became overexposed.
    too_close = overexposed & ~table.overexposed & lens.usable
    mask = ((height > 0) | too_close).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    blocks = []
    for contour in contours:
        if len(contour) < 16:
            continue  # only a few pixels: noise

        # Work on a small cut-out around this contour: that is faster.
        x, y, w, h = cv2.boundingRect(contour)
        inside = np.zeros((h, w), np.uint8)
        cv2.drawContours(inside, [contour], -1, 1, -1, offset=(-x, -y))
        cut = height[y:y + h, x:x + w]
        measured = (inside > 0) & (cut > 0)
        if measured.sum() < 30:
            continue  # nothing to measure

        # Height of the top face: count the pixels per 4 mm of height and take
        # the highest level with many pixels. A few stray pixels above the
        # block (a fingertip, a noisy edge) are too rare to count.
        count, edges = np.histogram(cut[measured], np.arange(0, MAX_HEIGHT_MM + 5, 4))
        count = np.convolve(count, [1, 1, 1], "same")
        level = edges[np.nonzero(count > 0.4 * count.max())[0][-1]]
        top = np.median(cut[measured & (cut > level - 4) & (cut < level + 8)])

        # Keep the top face. The upper edge of the front is in here too, but
        # seen from above that falls exactly on the edge of the block.
        face = measured & (cut > max(0.5 * top, top - 6)) & (cut < top + 8)
        face = face.astype(np.uint8)
        _, parts, stats, _ = cv2.connectedComponentsWithStats(face)
        if len(stats) < 2:
            continue
        biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        rows, columns = np.nonzero(parts == biggest)
        rows, columns = rows + y, columns + x
        if len(rows) < 10:
            continue

        # Pixels -> 3D points -> positions in mm on the table surface.
        # Measured there, a block has its real size from any camera angle.
        face_depth = depth[rows, columns]
        points = lens.rays[rows, columns] * face_depth[:, None]
        flat = (points @ table.axes).astype(np.float32)

        # Turn the points so the block is straight, then measure both sides.
        # Skip the outer 2%: edge pixels are a mix of block and table. We
        # measure between pixel centers, so add one pixel for the real size.
        angle = np.radians(cv2.minAreaRect(flat)[2])
        turn = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
        low, high = np.percentile(flat @ turn, [2, 98], axis=0)
        pixel_area = lens.pixel_area[rows, columns] * face_depth ** 2
        mm_per_px = np.sqrt(np.median(pixel_area))
        low, high = low - mm_per_px / 2, high + mm_per_px / 2
        length, width = max(high - low), min(high - low)
        _, middle, longest = sorted((length, width, top))
        if longest < MIN_LONGEST_MM or middle < MIN_MIDDLE_MM:
            continue  # cables and noise

        # How much of its rectangle does the top face cover? We can only check
        # that if the face is wide enough and not partly overexposed.
        facing = np.abs(table.slope[rows, columns])
        fill = np.sum(pixel_area / facing) / (length * width)
        lost = np.mean(too_close[y:y + h, x:x + w][inside > 0])
        is_rectangle = fill > 0.75 or width < 10 * mm_per_px or lost > 0.2

        # Corners of the top face, back from the table to the image for drawing.
        corners = np.array([[low[0], low[1]], [high[0], low[1]],
                            [high[0], high[1]], [low[0], high[1]]]) @ turn.T
        corners = corners @ table.axes.T + table.normal * (top - table.distance)
        blocks.append({
            "name": classify(length, width, top, is_rectangle),
            "pose": describe_pose(length, width, top),
            "size": (length, width, top),
            "too_close": lost > 0.2,
            "corners": lens.to_pixels(corners),
        })
    height[too_close] = np.maximum(height[too_close], 1)  # also draw these
    return height, blocks


# --- Drawing -------------------------------------------------------------------
def colorize(values, low, high):
    """Turn a mm image into a color image. Pixels at 0 (no data) stay black."""
    scaled = np.clip((values - low) / (high - low) * 255, 0, 255).astype(np.uint8)
    image = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    image[values <= 0] = 0
    return cv2.resize(image, None, fx=WINDOW_SCALE, fy=WINDOW_SCALE,
                      interpolation=cv2.INTER_NEAREST)


def put_text(image, text, x, y, color=(255, 255, 255), size=0.5):
    """Text with a dark edge, readable on any background."""
    black = (0, 0, 0)
    for dx, dy, shade in ((-1, 0, black), (1, 0, black), (0, -1, black),
                          (0, 1, black), (0, 0, color)):
        cv2.putText(image, text, (int(x) + dx, int(y) + dy),
                    cv2.FONT_HERSHEY_SIMPLEX, size, shade, 1, cv2.LINE_AA)


def draw_blocks(image, blocks):
    for block in blocks:
        color = LABEL_COLORS[block["name"]]
        corners = (block["corners"] * WINDOW_SCALE).astype(np.int32)
        cv2.polylines(image, [corners], True, color, 2)
        # Keep the label inside the window, also for blocks near an edge.
        x = np.clip(corners[:, 0].min(), 5, image.shape[1] - 180)
        y = np.clip(corners[:, 1].min() - 30, 80, image.shape[0] - 60)
        length, width, height = block["size"]
        put_text(image, block["name"], x, y, color, size=1.2)
        put_text(image, block["pose"], x + 35, y, color)
        put_text(image, f"{length:.0f}x{width:.0f} h{height:.0f} mm", x, y + 20, color)


# --- Background ------------------------------------------------------------------
def average_background(frames):
    """Average the calibration frames. Returns (background, overexposed)."""
    stack = np.stack([depth for depth, _ in frames])
    count = (stack > 0).sum(axis=0)
    background = stack.sum(axis=0) / np.maximum(count, 1)
    background[count < len(frames) / 2] = 0  # mostly missing: do not trust it
    overexposed = np.mean([bright for _, bright in frames], axis=0) > 0.1
    return background.astype(np.float32), overexposed


def load_background():
    """Return (background, overexposed) of last time, or None."""
    if BACKGROUND_FILE.exists():
        with np.load(BACKGROUND_FILE) as saved:
            if "overexposed" in saved and saved["background"].shape == (SIZE, SIZE):
                print("Loaded the saved background. Press C if the camera has moved.")
                return saved["background"], saved["overexposed"]
    return None


# --- Camera ----------------------------------------------------------------------
def start_camera():
    """Start depth + infrared of the depth sensor. Returns (pipeline, lens)."""
    if Context().query_devices().get_count() == 0:
        sys.exit("No Orbbec camera found. Check the USB 3 cable and the power.")
    try:
        pipeline = Pipeline()
        config = Config()
        for sensor in (OBSensorType.IR_SENSOR, OBSensorType.DEPTH_SENSOR):
            profiles = pipeline.get_stream_profile_list(sensor)
            profile = profiles.get_video_stream_profile(SENSOR_SIZE, SENSOR_SIZE,
                                                        OBFormat.Y16, FPS)
            config.enable_stream(profile)
        pipeline.start(config)
    except OBError as error:
        sys.exit(f"Could not start the depth stream: {error}\n"
                 "Is another program, such as OrbbecViewer, using the camera?")
    i, d = profile.get_intrinsic(), profile.get_distortion()  # of the depth stream
    matrix = np.array([[i.fx, 0, i.cx], [0, i.fy, i.cy], [0, 0, 1]])
    distortion = np.array([d.k1, d.k2, d.p1, d.p2, d.k3, d.k4, d.k5, d.k6])
    return pipeline, Lens(matrix, distortion)


def read_camera(pipeline):
    """Return (depth in mm, overexposed pixels), or None if no frame arrived."""
    frames = pipeline.wait_for_frames(1000)
    if frames is None:
        return None
    depth_frame, ir_frame = frames.get_depth_frame(), frames.get_ir_frame()
    if depth_frame is None or ir_frame is None:
        return None
    images = [np.frombuffer(frame.get_data(), dtype=np.uint16)
              .reshape(SENSOR_SIZE, SENSOR_SIZE)[::STEP, ::STEP]
              for frame in (depth_frame, ir_frame)]
    depth = images[0].astype(np.float32) * depth_frame.get_depth_scale()
    return depth, images[1] >= OVEREXPOSED


def main():
    pipeline, lens = start_camera()
    table, warning = None, ""
    saved = load_background()
    if saved is not None:
        table, warning = find_table(*saved, lens)
    calibration = None  # a list of frames while we are calibrating
    fps, last_time = 0.0, time.perf_counter()
    print("C = calibrate on the empty table, Q or ESC = quit")

    try:
        while True:
            frame = read_camera(pipeline)
            if frame is None:
                print("No depth frame received, trying again...")
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue
            depth, overexposed = frame

            # Collect calibration frames, then find the table in their average.
            if calibration is not None:
                calibration.append(frame)
                if len(calibration) == CALIBRATION_FRAMES:
                    background, bright = average_background(calibration)
                    calibration = None
                    table, warning = find_table(background, bright, lens)
                    if table is not None:
                        np.savez(BACKGROUND_FILE, background=background,
                                 overexposed=bright)
                        print(f"Background saved. Camera {table.distance:.0f} mm above "
                              f"the table, angle {camera_angle(table):.0f} degrees.")
                    if warning:
                        print("WARNING:", warning)

            # Choose what to show.
            if calibration is not None:
                image = colorize(depth, VIEW_NEAR_MM, VIEW_FAR_MM)
                status = f"Calibrating {len(calibration)}/{CALIBRATION_FRAMES} - keep the table empty"
            elif table is None:
                image = colorize(depth, VIEW_NEAR_MM, VIEW_FAR_MM)
                status = "Take all blocks away, then press C"
            else:
                height, blocks = find_blocks(depth, overexposed, table, lens)
                image = colorize(height, 0, VIEW_HEIGHT_MM)
                draw_blocks(image, blocks)
                status = f"Objects: {len(blocks)}"
                if any(block["too_close"] for block in blocks):
                    put_text(image, "Too close to the camera: move the block back a bit",
                             8, 42, (80, 80, 255))
            if warning:
                put_text(image, warning, 8, 42, (80, 80, 255))

            # Smoothed frames per second.
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / (now - last_time)
            last_time = now
            put_text(image, f"{status}   {fps:.0f} fps", 8, 20)
            put_text(image, "C = calibrate   Q = quit", 8, image.shape[0] - 10)
            cv2.imshow(WINDOW, image)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("c"), ord("C")):
                calibration, warning = [], ""
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break  # window closed with the X
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
