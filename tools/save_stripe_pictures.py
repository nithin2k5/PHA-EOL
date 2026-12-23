"""
tools/save_stripe_pictures.py
=============================
Saves full-size pictures from a camera, exactly as the stripe check gets
them, sorted by what they show. The stripe check is tested on them with
tools/test_stripe_pictures.py.

Run from the project folder, with EOL Tester closed so the camera is free:

    venv\\Scripts\\python tools\\save_stripe_pictures.py            (camera 1)
    venv\\Scripts\\python tools\\save_stripe_pictures.py cam2

Type the part number, put a part in the fixture and press the button for
what it is. Move the cable a little between pictures. They go to
stripe_pictures/<camera>/<part number>/<kind>/ and stay on this PC.
"""
import os
import re
import sys
import threading
import tkinter as tk
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]

import cv2                                              # noqa: E402
from PIL import Image, ImageTk                          # noqa: E402

from stripe_kinds import KINDS                          # noqa: E402
from vision_engine import camera                        # noqa: E402
from vision_engine.config import load_camera_config     # noqa: E402

VIEW = (960, 540)


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "cam1"
    if source not in ("cam1", "cam2"):
        sys.exit("Say cam1 or cam2.")
    index, width, height = load_camera_config(source)
    stream = camera.acquire(index, width, height)
    if stream is None:
        sys.exit("%s is not set up. Choose it in Vision Settings first." % source)

    win = tk.Tk()
    win.title("Save stripe pictures - %s, %d x %d" % (source, width, height))
    top = tk.Frame(win)
    top.pack(fill="x", padx=10, pady=8)
    tk.Label(top, text="Part number").pack(side="left")
    part = tk.Entry(top, width=24)
    part.pack(side="left", padx=8)
    note = tk.Label(top, text="Starting the camera...", anchor="w")
    note.pack(side="left", padx=8)
    view = tk.Label(win, bg="black")
    view.pack(padx=10)
    row = tk.Frame(win)
    row.pack(fill="x", padx=10, pady=10)
    buttons = {}
    state = {"shown": None, "busy": False, "closed": False}

    def folder(kind):
        name = re.sub(r"[^A-Za-z0-9._-]", "_", part.get().strip()).strip(".")
        return os.path.join(ROOT, "stripe_pictures", source, name, kind) if name else None

    def count():
        for kind, label, _ in KINDS:
            path = folder(kind)
            n = len(os.listdir(path)) if path and os.path.isdir(path) else 0
            buttons[kind].config(text="%s (%d)" % (label, n))

    def save(kind):
        path = folder(kind)
        if state["busy"]:
            return
        if path is None:
            note.config(text="Type the part number first.")
            return
        state["busy"] = True
        note.config(text="Saving...")
        done = {}

        def work():     # a full-size PNG takes a while on the line PC
            try:
                frame, _ = stream.read_after(stream.frames_read(), timeout=5.0)
                if frame is None:
                    done["text"] = "No picture from the camera."
                    return
                os.makedirs(path, exist_ok=True)
                name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".png"
                ok, data = cv2.imencode(".png", frame)
                if not ok:
                    raise OSError("the picture could not be written")
                data.tofile(os.path.join(path, name))
                done["text"] = "Saved %s/%s" % (kind, name)
            except Exception as e:
                done["text"] = "Not saved: %s" % e

        def wait():
            if state["closed"]:
                return
            if not done:
                win.after(50, wait)
                return
            state["busy"] = False
            note.config(text=done["text"])
            count()
        threading.Thread(target=work, daemon=True).start()
        win.after(50, wait)

    for kind, label, _ in KINDS:
        buttons[kind] = tk.Button(row, text=label, command=lambda k=kind: save(k), pady=8)
        buttons[kind].pack(side="left", expand=True, fill="x", padx=3)
    part.bind("<KeyRelease>", lambda e: count())

    def tick():
        frame = stream.peek()
        if frame is not None and frame is not state["shown"]:
            if state["shown"] is None:
                note.config(text="Ready.")
            state["shown"] = frame
            scale = min(VIEW[0] / frame.shape[1], VIEW[1] / frame.shape[0])
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            view.config(image=photo)
            view.image = photo
        elif frame is None and stream.wait_until_open(0) is False and not stream.is_alive():
            note.config(text="The camera doesn't answer. Is EOL Tester still open?")
        win.after(100, tick)

    def close():
        state["closed"] = True
        stream.release()
        win.destroy()
    win.protocol("WM_DELETE_WINDOW", close)
    part.focus_set()
    count()
    tick()
    win.mainloop()


if __name__ == "__main__":
    main()
