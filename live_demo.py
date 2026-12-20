"""
Run the demo and update it by itself.

The code is written on another computer and sent to GitHub. This script runs on
the demo computer. Every few seconds it asks GitHub if there is a new version.
If so, it closes the demo, gets the new files and starts the demo again.

Start it with start_demo_live.bat. Close the black window to stop everything.
Use start_demo.bat when nothing may change, such as on the day of the demo.
"""

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
CHECK_SECONDS = 15   # how often we ask GitHub for a new version
CLOSE_SECONDS = 8    # how long the demo gets to close the camera properly

GIT = shutil.which("git") or r"C:\Program Files\Git\cmd\git.exe"
# Starts web_demo.py. Ctrl+Break then counts as "stop", so it releases the camera.
START = """
import signal, sys, webbrowser
signal.signal(signal.SIGBREAK, signal.default_int_handler)
if "quiet" in sys.argv:
    webbrowser.open = lambda *_: None
import web_demo
web_demo.main()
"""
# Never open a login window from here: that would cover the demo.
QUIET = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}


def say(text):
    print(time.strftime("[%H:%M:%S]"), text, flush=True)


def git(*arguments):
    """Run one git command. Returns (worked, output)."""
    try:
        done = subprocess.run([GIT, *arguments], cwd=FOLDER, env=QUIET, timeout=60,
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace")
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, str(error)
    return done.returncode == 0, (done.stdout or done.stderr).strip()


# --- The demo itself ---------------------------------------------------------------
def start_demo(open_page=True):
    """Start the demo. An open web page connects again by itself."""
    say("Demo started.")
    return subprocess.Popen([sys.executable, "-c", START, "" if open_page else "quiet"],
                            cwd=FOLDER, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)


def stop_demo(demo):
    """Ask the demo to stop, so it can release the camera by itself."""
    if demo.poll() is not None:
        return
    os.kill(demo.pid, signal.CTRL_BREAK_EVENT)
    try:
        demo.wait(CLOSE_SECONDS)
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(demo.pid)], capture_output=True)
        demo.wait()


# --- Updates -----------------------------------------------------------------------
def find_update():
    """Return (new version or None, problem or "")."""
    worked, output = git("fetch", "--quiet")
    if not worked:
        return None, "Cannot reach GitHub, the demo keeps running. " + output
    worked, new = git("rev-parse", "@{upstream}")
    if not worked:
        return None, "This folder is not linked to GitHub yet. " + output
    behind = git("rev-list", "--count", "HEAD..@{upstream}")[1]
    return (new if behind not in ("", "0") else None), ""


def check_code(version):
    """Return "" if all Python files of a version can be read, else the error."""
    for name in git("ls-tree", "-r", "--name-only", version)[1].splitlines():
        if name.endswith(".py"):
            try:
                compile(git("show", f"{version}:{name}")[1], name, "exec")
            except (SyntaxError, ValueError) as error:
                return f"{name}: {error}"
    return ""


def install_update(version):
    """Get the new files. Returns "" or the problem."""
    changed = git("diff", "--name-only", "HEAD", version)[1].splitlines()
    worked, output = git("merge", "--ff-only", "--quiet", version)
    if not worked:
        return "Files were changed on this computer, so the update is blocked. " + output
    if "requirements.txt" in changed:
        say("Installing packages...")
        done = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                               "-r", "requirements.txt"], cwd=FOLDER)
        if done.returncode != 0:
            return "Could not install the packages of requirements.txt."
    return ""


def main():
    say(f"Looking for a new version every {CHECK_SECONDS} seconds.")
    demo = start_demo()
    refused = None        # a version that does not work: wait for the next one
    last_problem = ""
    crashed = False
    next_check = time.monotonic()
    try:
        while True:
            time.sleep(0.5)
            if not crashed and demo.poll() is not None:
                if demo.returncode == 0:
                    say("Demo closed.")
                    return
                crashed = True
                say("The demo stopped with an error (see above). Waiting for a new version...")

            if time.monotonic() < next_check:
                continue
            version, problem = find_update()
            if version and version != refused:
                problem = check_code(version)
                if problem:
                    problem = "The new version has a mistake, keeping the old one. " + problem
                else:
                    say("New version found, restarting the demo...")
                    stop_demo(demo)
                    new_page = "page.html" in git("diff", "--name-only", "HEAD", version)[1]
                    problem = install_update(version)
                    demo, crashed = start_demo(open_page=new_page), False
                refused = version if problem else None
            if problem and problem != last_problem:
                say(problem)
            if not (version and version == refused):
                last_problem = problem
            next_check = time.monotonic() + CHECK_SECONDS
    except KeyboardInterrupt:
        say("Stopping.")
    finally:
        stop_demo(demo)


if __name__ == "__main__":
    main()
