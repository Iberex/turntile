"""
Live web page that shows the Tetris blocks in front of the Femto Bolt in 3D.

Start:  double-click start_demo.bat  (the page opens by itself)
Stop:   close the black window

The camera and the maths of the lens and the table come from demo.py, the block
recognition from recognize.py and the web page itself is page.html.
The page can only be opened on this computer.

The recognition runs in its own process. So the camera image keeps moving while
the blocks are being computed.
"""

import json
import multiprocessing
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
STILL_SECONDS = 0.15    # recognise when nothing moved for this long
PICTURE_SECONDS = 0.06  # at most one sensor picture per this time
MOVED_PIXELS = 60       # more changed pixels than this = something moves
CHECK_SECONDS = 20      # how often we check whether the camera was moved

# Shared between the camera loop and the web server.
shared = {"blocks": [], "message": "Camera start…", "shapes": "IO",
          "unit": recognize.UNIT_MM, "thick": recognize.THICK_MM}
wishes = {"empty": False, "shapes": None}
speed = {"fps": 0.0, "seconds": 0.0}
sensor_image = b""
new_image = threading.Condition()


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
        elif self.path == "/speed":
            text = f"{speed['fps']:.0f} beelden per seconde"
            if speed["seconds"]:
                text += f", laatste herkenning {speed['seconds']:.1f} s".replace(".", ",")
            self.reply(text.encode(), "text/plain; charset=utf-8")
        elif self.path.startswith("/sensor"):
            self.stream()
        else:
            self.send_error(404)

    def stream(self):
        """Keep sending the newest sensor picture over one connection."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=picture")
        self.end_headers()
        try:
            while True:
                with new_image:
                    new_image.wait(5)
                    image = sensor_image
                self.wfile.write(b"--picture\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(image)).encode() + b"\r\n\r\n" + image + b"\r\n")
        except OSError:
            pass  # the page was closed or reloaded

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


def recognise(orders, matrix, distortion):
    """Runs in its own process: gets images, sends back the blocks."""
    lens = demo.Lens(matrix, distortion)
    table = finder = None
    while True:
        try:
            order, *data = orders.recv()
            if order == "table":
                table, _ = demo.find_table(*data, lens)
            elif order == "shapes":
                finder = recognize.Recognizer(lens, data[0])
            elif order == "look":
                started = time.perf_counter()
                found = finder.find(*data, table)
                orders.send((found, time.perf_counter() - started))
        except (EOFError, OSError, KeyboardInterrupt):
            return  # the demo was closed


def main():
    global sensor_image
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Page)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://localhost:{PORT}"
    print(f"Web page: {address}   (close this window to stop)")

    pipeline, lens = demo.start_camera()
    worker, other_end = multiprocessing.Pipe()
    process = multiprocessing.Process(target=recognise, daemon=True,
                                      args=(other_end, lens.matrix, lens.distortion))
    process.start()
    other_end.close()
    worker.send(("shapes", shared["shapes"]))
    webbrowser.open(address)

    saved, table = demo.load_background(), None
    if saved is not None:
        table, _ = demo.find_table(*saved, lens)
        worker.send(("table", *saved))

    calibration, problem, moved, unknown = None, "", False, 0
    previous, still, done, busy = None, [], None, False
    checked = picture = still_since = 0.0
    last_frame = time.perf_counter()
    try:
        while True:
            frame = demo.read_camera(pipeline)
            if frame is None:
                shared["message"] = "Geen beeld van de camera, ik probeer opnieuw…"
                continue
            depth, overexposed = frame
            now = time.perf_counter()
            speed["fps"] = 0.95 * speed["fps"] + 0.05 / max(now - last_frame, 0.001)
            last_frame = now

            # Wishes from the web page.
            if wishes["empty"]:
                wishes["empty"], calibration = False, []
                shared["blocks"] = []
            if wishes["shapes"]:
                shared["shapes"], wishes["shapes"] = wishes["shapes"], None
                worker.send(("shapes", shared["shapes"]))
                done = None

            # The small sensor picture on the page.
            if now - picture > PICTURE_SECONDS:
                picture = now
                if table is None:
                    image = demo.colorize(depth, demo.VIEW_NEAR_MM, demo.VIEW_FAR_MM, scale=1)
                else:
                    image = demo.colorize(table.heights(depth), 0, demo.VIEW_HEIGHT_MM, scale=1)
                image[overexposed] = (255, 255, 255)
                with new_image:
                    sensor_image = cv2.imencode(".jpg", image)[1].tobytes()
                    new_image.notify_all()

            # The answer of the recognition, when it is ready.
            if busy and worker.poll():
                found, speed["seconds"] = worker.recv()
                busy = False
                shared["blocks"] = [b for b in found if b["known"]]
                unknown = len(found) - len(shared["blocks"])
                print(time.strftime("%H:%M:%S"), f"{speed['seconds']:.2f}s {speed['fps']:.0f} fps",
                      [(b["shape"], b["pose"], round(b["angle"]), round(b["error"], 2)) for b in found])

            # Saving the empty table.
            if calibration is not None:
                calibration.append(frame)
                shared["message"] = "Lege tafel opslaan… niets bewegen"
                if len(calibration) == demo.CALIBRATION_FRAMES:
                    background, bright = demo.average_background(calibration)
                    calibration = None
                    table, problem = demo.find_table(background, bright, lens)
                    done, moved, checked = None, False, now
                    if table is not None:
                        np.savez(demo.BACKGROUND_FILE, background=background, overexposed=bright)
                        worker.send(("table", background, bright))
                continue
            if table is None:
                shared["message"] = ("Ik vind geen tafel. Haal alles weg en probeer opnieuw" if problem
                                     else "Haal de blokjes weg en klik op ‘Lege tafel opslaan’")
                continue

            # Wait until nothing moves: hands are not blocks.
            if previous is None or changed_pixels(frame, previous) > MOVED_PIXELS:
                still, still_since = [], now
            previous = frame
            still = still[-5:] + [frame]
            if now - still_since < STILL_SECONDS:
                shared["message"] = "Er beweegt iets…"
                continue
            if now - checked > CHECK_SECONDS:
                checked = now
                moved = camera_moved(depth, overexposed, table, lens)

            # Only compute again when the table looks different from last time.
            # The average of a few still images has less noise than one image.
            if not busy and (done is None or changed_pixels(frame, done) > MOVED_PIXELS):
                worker.send(("look", *demo.average_background(still)))
                done, busy = frame, True
            if busy:
                shared["message"] = "Kijken wat er ligt…"
                continue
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
        process.terminate()


if __name__ == "__main__":
    main()