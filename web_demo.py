"""
Live web page that shows the Tetris blocks in front of the Femto Bolt in 3D.

Start:  double-click start_demo.bat  (the page opens by itself)
Stop:   close the black window

The camera and the maths of the lens and the table come from demo.py, the block
recognition from recognize.py and the web page itself is page.html.
The page can only be opened on this computer.
"""

import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

import demo
import recognize

PORT = 8321
STILL_FRAMES = 4        # recognise after this many frames without movement
MOVED_PIXELS = 60       # more changed pixels than this = something moves
CHECK_SECONDS = 20      # how often we check whether the camera was moved

# Shared between the camera loop and the web server.
shared = {"blocks": [], "message": "Camera start…", "shapes": "IO",
          "unit": recognize.UNIT_MM, "thick": recognize.THICK_MM}
wishes = {"empty": False, "shapes": None}
sensor_image = b""


class Page(BaseHTTPRequestHandler):
    def reply(self, data, kind):
        try:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except ConnectionError:
            pass  # the page was closed or reloaded

    def do_GET(self):
        if self.path == "/":
            html = Path(__file__).with_name("page.html").read_bytes()
            self.reply(html, "text/html; charset=utf-8")
        elif self.path == "/state":
            self.reply(json.dumps(shared).encode(), "application/json")
        elif self.path.startswith("/sensor.jpg"):
            self.reply(sensor_image, "image/jpeg")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/empty":
            wishes["empty"] = True
        elif self.path.startswith("/shapes?"):
            chosen = "".join(s for s in recognize.SHAPES if s in self.path[8:])
            if chosen:
                wishes["shapes"] = chosen
        self.reply(b"{}", "application/json")

    def log_message(self, *_):
        pass  # keep the black window quiet


def changed_pixels(a, b):
    """How many nearby pixels differ between two frames (depth, overexposed)."""
    near = np.minimum(np.where(a[0] > 0, a[0], 9999), np.where(b[0] > 0, b[0], 9999)) < 350
    moved = near & (a[0] > 0) & (b[0] > 0) & (np.abs(a[0] - b[0]) > 12)
    return int(moved.sum() + (a[1] != b[1]).sum())


def camera_moved(depth, overexposed, table, lens):
    """Find the table again and compare it with the saved one."""
    now, _ = demo.find_table(depth, overexposed, lens)
    if now is None:
        return False
    angle = np.degrees(np.arccos(min(1.0, float(now.normal @ table.normal))))
    return angle > 4 or abs(now.distance - table.distance) > 10


def main():
    global sensor_image
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://localhost:{PORT}"
    print(f"Web page: {address}   (close this window to stop)")

    pipeline, lens = demo.start_camera()
    webbrowser.open(address)
    finder = recognize.Recognizer(lens, shared["shapes"])
    saved, table = demo.load_background(), None
    if saved is not None:
        table, _ = demo.find_table(*saved, lens)

    calibration, problem, moved = None, "", False
    previous, still, done, checked, picture = None, 0, None, 0.0, 0.0
    try:
        while True:
            frame = demo.read_camera(pipeline)
            if frame is None:
                shared["message"] = "Geen beeld van de camera, ik probeer opnieuw…"
                continue
            depth, overexposed = frame

            # Wishes from the web page.
            if wishes["empty"]:
                wishes["empty"], calibration = False, []
                shared["blocks"] = []
            if wishes["shapes"]:
                shared["shapes"], wishes["shapes"] = wishes["shapes"], None
                finder = recognize.Recognizer(lens, shared["shapes"])
                done = None

            # A few times per second: the small sensor picture on the page.
            if time.monotonic() - picture > 0.4:
                picture = time.monotonic()
                if table is None:
                    image = demo.colorize(depth, demo.VIEW_NEAR_MM, demo.VIEW_FAR_MM)
                else:
                    image = demo.colorize(table.heights(depth), 0, demo.VIEW_HEIGHT_MM)
                bright = cv2.resize(overexposed.astype(np.uint8), image.shape[1::-1],
                                    interpolation=cv2.INTER_NEAREST)
                image[bright > 0] = (255, 255, 255)
                sensor_image = cv2.imencode(".jpg", image)[1].tobytes()

            # Saving the empty table.
            if calibration is not None:
                calibration.append(frame)
                shared["message"] = "Lege tafel opslaan… niets bewegen"
                if len(calibration) == demo.CALIBRATION_FRAMES:
                    background, bright = demo.average_background(calibration)
                    calibration = None
                    table, problem = demo.find_table(background, bright, lens)
                    done, moved, checked = None, False, time.monotonic()
                    if table is not None:
                        np.savez(demo.BACKGROUND_FILE, background=background, overexposed=bright)
                continue
            if table is None:
                shared["message"] = ("Ik vind geen tafel. Haal alles weg en probeer opnieuw" if problem
                                     else "Haal de blokjes weg en klik op ‘Lege tafel opslaan’")
                continue

            # Wait until nothing moves: hands are not blocks.
            if previous is not None and changed_pixels(frame, previous) > MOVED_PIXELS:
                still = 0
            else:
                still += 1
            previous = frame
            if still < STILL_FRAMES:
                shared["message"] = "Er beweegt iets…"
                continue
            if time.monotonic() - checked > CHECK_SECONDS:
                checked = time.monotonic()
                moved = camera_moved(depth, overexposed, table, lens)

            # Only compute again when the table looks different from last time.
            if done is None or changed_pixels(frame, done) > MOVED_PIXELS:
                shared["message"] = "Kijken wat er ligt…"
                started = time.perf_counter()
                found = finder.find(depth, overexposed, table)
                blocks = [b for b in found if b["known"]]
                shared["blocks"] = blocks
                done, unknown = frame, len(found) - len(blocks)
                print(time.strftime("%H:%M:%S"), f"{time.perf_counter() - started:.1f}s",
                      [(b["shape"], b["pose"], round(b["angle"]), round(b["error"], 2)) for b in found])
            count = len(shared["blocks"])
            text = "Nog geen blokje gezien" if count == 0 else f"{count} blokje{'s' if count > 1 else ''}"
            if unknown:
                text += " (en iets dat ik niet herken)"
            if moved:
                text = "De camera is verschoven: sla de lege tafel opnieuw op"
            shared["message"] = text
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()
