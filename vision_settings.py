"""
vision_settings.py
===================
Vision Settings page.

Teach, tune and verify the template-matching models that gate production.

The page is a thin shell over the vision engine (vision_engine/part_inspection,
vision_engine/stripes, vision_engine/measurement and vision_engine/optical): it
never matches, judges or measures anything itself, so what an operator verifies
here is exactly what the test cycle will do on the line.

It is built like the other consoles - handed a window or a panel to fill - and
drawn in the shared palette from ui.py.
"""
import os
import re
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import customtkinter as ctk

import ui

try:
    import cv2
    import numpy as np
    from vision_engine.enhance import enhance
    _cv2_ok = True
except ImportError:
    _cv2_ok = False

try:
    from PIL import Image, ImageTk
    _pil_ok = True
except ImportError:
    _pil_ok = False


# ── Palette ────────────────────────────────────────────────────────────────────
# Taken from ui.py so the page reads as part of the same application.
BG          = ui.APP_BG
PANEL       = ui.SURFACE
LINE        = ui.BORDER
FIELD       = ui.SURFACE
VIEW_BG     = ui.SUBTLE          # behind an image, where it does not fill the view
TXT         = ui.TEXT
TXT_DIM     = ui.TEXT_MUTED
TXT_FAINT   = ui.TEXT_MUTED
ACCENT      = ui.ACCENT
OK_GREEN    = ui.SUCCESS
NG_RED      = ui.DANGER
WARN        = ui.WARNING_HOVER   # the darker orange, to stay legible on white

FONT = ui.FONT_FAMILY
MONO = "Consolas"

BTN_PRIMARY = "primary"
BTN_SUCCESS = "success"
BTN_DANGER  = "danger"
BTN_NEUTRAL = "neutral"

_BUTTON_COLOURS = {
    BTN_PRIMARY: (ui.ACCENT_FILL, ui.ACCENT_HOVER),
    BTN_SUCCESS: (ui.SUCCESS, ui.SUCCESS_HOVER),
    BTN_DANGER:  (ui.DANGER, ui.DANGER_HOVER),
    BTN_NEUTRAL: (ui.SUBTLE, ui.BORDER),
}

# ── Camera config (same file and keys the vision engine reads) ─────────────────

def _camera_source() -> str:
    from vision_engine import load_vision_config
    return load_vision_config().get("camera_source", "cam1")


def _load_cam_cfg(source=None) -> dict:
    """Saved device for a camera source; the inspection camera by default."""
    from vision_engine import load_camera_config
    index, width, height = load_camera_config(source or _camera_source())
    return {"index": index, "width": width, "height": height, "enabled": index >= 0}


def _save_cam_cfg(index: int, width: int, height: int, enabled: bool, source=None):
    """Store a camera; a disabled camera is saved as index -1."""
    from vision_engine import save_camera_config
    save_camera_config(source or _camera_source(), index if enabled else -1, width, height)


def _probe_cameras(max_index: int = 6, skip: int = -1):
    """Indices that open *and* deliver a frame, with the sizes they deliver.

    A device that opens but never yields a frame is worse than no device at all —
    it looks configured and then fails mid-cycle — so opening is not enough to
    call a camera present. Each has "sizes", smallest first, and "width" and
    "height", its largest. Index `skip` is left out, for a camera in use.
    """
    found = []
    if not _cv2_ok:
        return found
    from vision_engine import camera
    log = ["Camera scan %s, OpenCV %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), cv2.__version__),
           "Cameras Windows lists: %s" % (", ".join(_windows_cameras()) or "none")]
    for i in range(max_index):
        if i == skip:
            log.append("camera %d: skipped, in use by this dialog" % i)
            continue
        try:
            cam = camera.probe(i, log=log)
        except Exception as e:
            log.append("camera %d: failed - %s" % (i, e))
            cam = None
        if cam:
            cam["width"], cam["height"] = max(cam["sizes"], key=lambda s: s[0] * s[1])
            found.append(cam)
    _write_scan_log(log)
    return found


# Where each camera scan is described, so a camera that isn't found on a
# machine can be looked into from what was tried there
SCAN_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "camera_scan.log")


def _windows_cameras():
    """The names of the cameras Windows has connected now, or [] if it can't say."""
    import subprocess
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-PnpDevice -PresentOnly -Class Camera,Image -ErrorAction SilentlyContinue"
             " | ForEach-Object { $_.Status + ' ' + $_.FriendlyName }"],
            capture_output=True, text=True, timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def _write_scan_log(lines):
    try:
        os.makedirs(os.path.dirname(SCAN_LOG), exist_ok=True)
        with open(SCAN_LOG, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except OSError:
        pass


def _cam_label(cam: dict) -> str:
    """How a found camera reads in the list of devices."""
    if cam.get("saved"):
        return "Camera %d  (set up, %dx%d)" % (cam["index"], cam["width"], cam["height"])
    return "Camera %d  (up to %dx%d)" % (cam["index"], cam["width"], cam["height"])


def _read_image(path):
    """cv2.imread that also opens paths with non-ASCII characters on Windows."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# ── Part master (the model master is where every part number is defined) ───────

def _fetch_master_parts():
    """[(part number, model name), ...] from the model master, or None if it
    can't be reached.

    The page otherwise only talks to the camera and the filesystem, so this
    stays a soft, best-effort lookup: callers fall back to free-text entry
    when it returns None instead of blocking teaching.
    """
    try:
        import db
        conn = db.connect()
        try:
            cur = conn.cursor()
            cur.execute("SELECT MM_PART_NUMBER, MM_MODEL_NAME FROM TBL_MODEL_MASTER "
                        "ORDER BY MM_PART_NUMBER")
            rows = [(str(r[0]), r[1] or "") for r in cur.fetchall() if r[0]]
            cur.close()
        finally:
            conn.close()
        return rows
    except Exception:
        return None


def _part_choice_label(pno, pname):
    return "%s — %s" % (pno, pname) if pname else pno


class _PnoField:
    """Part-number input: a locked-to-the-master combobox when the model master
    is reachable, a free-text Entry when it isn't. Exposes the same get / set /
    lock / focus_set / bind / pack surface either way so call sites don't need
    to know which one is live underneath.
    """

    def __init__(self, parent, master_parts, font_size=15, loading=False):
        """`loading`: the master is still being fetched (see load_in_background);
        until then the field is a greyed, empty entry, and get() gives what
        set() was given."""
        self._parent, self._font_size = parent, font_size
        self._binds, self._pack_kw = [], None
        self._locked, self._pending = False, None
        self._loading = loading
        self._build(master_parts)

    def _build(self, master_parts):
        self._by_label = {}
        self.is_master_backed = bool(master_parts)
        if master_parts:
            labels = []
            for pno, pname in master_parts:
                label = _part_choice_label(pno, pname)
                self._by_label[label] = pno
                labels.append(label)
            self.widget = ttk.Combobox(self._parent, state="readonly", values=labels,
                                       font=(MONO, self._font_size))
        else:
            self.widget = tk.Entry(self._parent, bg=FIELD, fg=TXT,
                                   font=(MONO, self._font_size),
                                   insertbackground=TXT, relief="flat",
                                   highlightthickness=1, highlightbackground=LINE,
                                   highlightcolor=ACCENT, disabledbackground=FIELD,
                                   disabledforeground=TXT_DIM)
            if self._loading:
                self.widget.config(state="disabled")

    def load_in_background(self, win, on_done=None):
        """Fetch the model master off the UI thread (it can take as long as the
        database's connect timeout), then become the field it calls for.
        `on_done(master_parts)` runs on the UI thread afterwards."""
        result = {}
        worker = threading.Thread(
            target=lambda: result.update(parts=_fetch_master_parts()), daemon=True)
        worker.start()

        def _wait():
            try:
                if not win.winfo_exists():
                    return
                if worker.is_alive():
                    win.after(50, _wait)
                    return
            except tk.TclError:
                return      # the dialog has closed
            self._loaded(result.get("parts"))
            if on_done is not None:
                on_done(result.get("parts"))

        _wait()

    def _loaded(self, master_parts):
        old = self.widget
        try:
            had_focus = old.focus_get() is old
        except (KeyError, tk.TclError):
            had_focus = False
        self._loading = False
        self._build(master_parts)
        if self._pack_kw is not None:
            self.widget.pack(before=old, **self._pack_kw)
        old.destroy()
        for sequence, func in self._binds:
            self._bind_widget(sequence, func)
        if self._pending is not None:
            self.set(self._pending)
        if self._locked:
            self.lock()
        elif had_focus:
            self.widget.focus_set()

    def get(self) -> str:
        if self._loading:
            return self._pending or ""
        raw = self.widget.get().strip()
        if raw in self._by_label:
            return self._by_label[raw]
        return raw.upper()

    def set(self, pno):
        self._pending = pno
        if self._loading:
            self.widget.config(state="normal")
            self.widget.delete(0, "end")
            self.widget.insert(0, pno)
            self.widget.config(state="disabled")
        elif self.is_master_backed:
            label = next((l for l, p in self._by_label.items() if p == pno), pno)
            self.widget.set(label)
        else:
            self.widget.delete(0, "end")
            self.widget.insert(0, pno)

    def lock(self):
        self._locked = True
        if self._loading:
            return
        if self.is_master_backed:
            self.widget.config(state="disabled")
        else:
            self.widget.config(state="readonly", readonlybackground=FIELD, fg=TXT_DIM)

    def focus_set(self):
        self.widget.focus_set()

    def pack(self, **kw):
        self._pack_kw = kw
        self.widget.pack(**kw)

    def bind(self, sequence, func):
        self._binds.append((sequence, func))
        self._bind_widget(sequence, func)

    def _bind_widget(self, sequence, func):
        self.widget.bind(sequence, func)
        # A readonly combobox never emits KeyRelease from a pick — it emits
        # its own selection event — so route both through the same handler.
        if self.is_master_backed and sequence == "<KeyRelease>":
            self.widget.bind("<<ComboboxSelected>>", func)


# ── Small widget helpers ───────────────────────────────────────────────────────

def _btn(parent, text, kind=BTN_NEUTRAL, command=None, width=None, font_size=11,
         pady=6, icon=None):
    """A rounded button in one of the palette's meaningful colours."""
    fg, hover = _BUTTON_COLOURS[kind]
    ink = ui.readable_on(fg)
    b = ctk.CTkButton(parent, text=text, command=command,
                      fg_color=fg, hover_color=hover, text_color=ink,
                      text_color_disabled=ui.DISABLED_TEXT,
                      corner_radius=ui.CORNER_RADIUS_SMALL,
                      font=(FONT, font_size, "bold"),
                      width=width or 60, height=font_size * 2 + pady * 2,
                      image=ui.icon_image(icon, ink, 18) if icon else None,
                      compound="left")
    b._colors = (fg, hover)
    b._icon = (icon, ink)
    return b


def _set_btn_enabled(btn, enabled: bool):
    icon, ink = btn._icon
    if enabled:
        btn.configure(state="normal", fg_color=btn._colors[0])
    else:
        btn.configure(state="disabled", fg_color=ui.DISABLED_BG)
    if icon:
        btn.configure(image=ui.icon_image(icon, ink if enabled else ui.DISABLED_TEXT, 18))


def _card(parent, title, subtitle=None, icon=None):
    """Rounded card with the navy title strip. Returns the card; fill `.body`."""
    outer = ui.ctk_card(parent)
    head = ui.ctk_card_header(outer, title.upper(), icon=icon)
    if subtitle:
        ctk.CTkLabel(head, text=subtitle, fg_color=ui.NAVY,
                     text_color=ui.ACCENT_SOFT, font=(FONT, 10)).pack(
                         side="left", padx=(4, 0))

    body = tk.Frame(outer, bg=PANEL)
    body.pack(fill="both", expand=True, padx=14, pady=12)
    outer.head = head
    outer.body = body
    return outer


def _kv_row(parent, label, value="—", value_fg=TXT, mono=False):
    """One label/value line. Returns the value label so callers can update it."""
    f = tk.Frame(parent, bg=parent["bg"])
    f.pack(fill="x", pady=2)
    tk.Label(f, text=label, bg=parent["bg"], fg=TXT_DIM, font=(FONT, 11),
             width=11, anchor="w").pack(side="left")
    v = tk.Label(f, text=value, bg=parent["bg"], fg=value_fg, anchor="w",
                 font=(MONO, 11) if mono else (FONT, 10, "bold"))
    v.pack(side="left", fill="x", expand=True)
    return v


def _to_photo(img_bgr, box_w, box_h):
    """BGR ndarray → PhotoImage scaled to fit (box_w, box_h). Returns (photo, scale)."""
    if img_bgr.ndim == 2:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    ih, iw = rgb.shape[:2]
    scale = min(box_w / iw, box_h / ih)
    dw, dh = max(1, int(iw * scale)), max(1, int(ih * scale))
    im = Image.fromarray(rgb).resize((dw, dh), Image.Resampling.BILINEAR)
    return ImageTk.PhotoImage(im), scale


def _threshold_caption(value: float) -> tuple:
    """Plain-language reading of a correlation threshold."""
    if value < 0.55:
        return "Very lenient — almost any frame will pass", NG_RED
    if value < 0.68:
        return "Lenient — tolerates lighting and position drift", WARN
    if value < 0.85:
        return "Balanced — recommended for production", OK_GREEN
    if value < 0.94:
        return "Strict — needs consistent lighting and fixturing", WARN
    return "Very strict — near-identical frames only", NG_RED


# ═══════════════════════════════════════════════════════════════════════════════
# ROI marker
# ═══════════════════════════════════════════════════════════════════════════════

class RoiView(tk.Canvas):
    """Image view with a draggable, resizable region-of-interest marker.

    The marker lives as canvas items on top of the image instead of being burnt
    into the pixel buffer, so it stays sharp at any display scale and can be
    nudged or resized after it is drawn.

    Interaction:
      drag on empty space  -> draw a new box
      drag inside the box  -> move it
      drag a handle        -> resize from that edge or corner
      Delete / Escape      -> clear

    With a locked size (see lock_size) the handles disappear and a click drops a
    box of that exact size where you point, so a box drawn on one image can be
    repositioned onto the part in the next without changing what it crops.

    With `enhanced`, the picture is shown with its light evened out, as the
    vision checks see it when teaching; get_image() still returns it as given.
    """

    HANDLE = 4          # handle half-size, screen px
    GRAB = 7            # grab tolerance around an edge, screen px
    MIN_ROI = 10        # smallest useful template, image px

    _CURSORS = {
        "nw": "size_nw_se", "se": "size_nw_se",
        "ne": "size_ne_sw", "sw": "size_ne_sw",
        "n": "sb_v_double_arrow", "s": "sb_v_double_arrow",
        "w": "sb_h_double_arrow", "e": "sb_h_double_arrow",
        "move": "fleur",
    }

    MAX_ZOOM = 16.0
    ZOOM_STEP = 1.25

    def __init__(self, parent, on_change=None, editable=True, zoomable=False,
                 on_zoom=None, enhanced=False, **kw):
        super().__init__(parent, bg=VIEW_BG, highlightthickness=0,
                         bd=0, cursor="crosshair", **kw)
        self._on_change = on_change
        self._editable = editable
        self._image = None          # BGR ndarray
        self._shown = None          # what is drawn: _image, enhanced or not
        self._pic = None            # _shown scaled for the view (see _draw_picture)
        self._enhanced = enhanced
        self._roi = None            # {"x","y","width","height"} in image coords
        self._view = None           # (scale, ox, oy, dw, dh)
        self._photo = None
        self._drag = None
        self._placeholder = "No image"
        self._hint = None
        self._accent = OK_GREEN
        self._locked_size = None    # (w, h) in image px, or None for free drawing
        # Shapes drawn over the image, as point lists in image coordinates
        self._outlines = []
        self._outline_color = ui.ACCENT_FILL
        # Labelled boxes that are shown but not edited: (roi, colour, label)
        self._frames = []
        # Zoom: 1 fits the whole image. `_centre` is the image point shown at
        # the middle of the view, or None for the middle of the image.
        self._zoomable = zoomable
        self._on_zoom = on_zoom
        self._zoom = 1.0
        self._centre = None
        self._pan = None

        self.bind("<Configure>", lambda e: self._redraw())
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Motion>", self._on_hover)
        self.bind("<Leave>", lambda e: self.config(cursor="crosshair"))
        self.bind("<Delete>", self.clear_roi)
        self.bind("<Escape>", self.clear_roi)
        if zoomable:
            # Wheel zooms; the right or middle button drags the picture, so
            # the left button stays free for drawing the box
            self.bind("<MouseWheel>", self._on_wheel)
            for button in (2, 3):
                self.bind("<ButtonPress-%d>" % button, self._on_pan_start)
                self.bind("<B%d-Motion>" % button, self._on_pan)
                self.bind("<ButtonRelease-%d>" % button, self._on_pan_end)

    # -- public API ---------------------------------------------------------

    def set_image(self, img, keep_roi=True):
        prev_shape = None if self._image is None else self._image.shape[:2]
        self._image = img
        self._shown = enhance(img) if img is not None and self._enhanced else img
        self._pic = None
        if img is not None:
            if not keep_roi:
                self._roi = None
            elif prev_shape and prev_shape != img.shape[:2]:
                self._roi = None        # a box means nothing at a new resolution
            if prev_shape != img.shape[:2]:
                # The same zoom on a frame of the same size, so a live view
                # stays where it was zoomed to
                self._set_zoom(1.0, None)
        self._redraw()

    # -- zoom ---------------------------------------------------------------

    def get_zoom(self):
        return self._zoom

    def zoom_by(self, factor):
        """Zoom about the middle of the view."""
        if self._view is None:
            return
        self._zoom_at(factor, self.winfo_width() / 2, self.winfo_height() / 2)

    def zoom_fit(self):
        self._set_zoom(1.0, None)
        self._redraw()

    def _set_zoom(self, zoom, centre):
        zoom = min(max(zoom, 1.0), self.MAX_ZOOM)
        changed = abs(zoom - self._zoom) > 1e-6
        self._zoom = zoom
        self._centre = centre if zoom > 1.0 else None
        if changed and self._on_zoom:
            self._on_zoom(zoom)

    def _zoom_at(self, factor, sx, sy):
        """Zoom by `factor`, keeping the image point under (sx, sy) in place."""
        s, ox, oy, _, _ = self._view
        ix, iy = (sx - ox) / s, (sy - oy) / s
        new = min(max(self._zoom * factor, 1.0), self.MAX_ZOOM)
        s2 = s * new / self._zoom
        # Put the centre where it keeps (ix, iy) under the pointer
        cx = (self.winfo_width() / 2 - (sx - ix * s2)) / s2
        cy = (self.winfo_height() / 2 - (sy - iy * s2)) / s2
        self._set_zoom(new, (cx, cy))
        self._redraw()

    def _on_wheel(self, event):
        if self._view is not None and self._drag is None:
            self._zoom_at(self.ZOOM_STEP if event.delta > 0 else 1 / self.ZOOM_STEP,
                          event.x, event.y)
        return "break"      # the page's scroll area must not scroll as well

    def _on_pan_start(self, event):
        if self._view is None or self._zoom <= 1.0:
            return
        s, ox, oy, _, _ = self._view
        self._pan = (event.x, event.y, ((self.winfo_width() / 2 - ox) / s,
                                        (self.winfo_height() / 2 - oy) / s))
        self.config(cursor="fleur")

    def _on_pan(self, event):
        if self._pan is None or self._view is None:
            return
        x0, y0, (cx, cy) = self._pan
        s = self._view[0]
        self._centre = (cx - (event.x - x0) / s, cy - (event.y - y0) / s)
        self._redraw()

    def _on_pan_end(self, event):
        self._pan = None
        self.config(cursor="crosshair" if self._editable else "arrow")

    def get_image(self):
        return self._image

    def set_placeholder(self, text):
        self._placeholder = text
        if self._image is None:
            self._redraw()

    def set_hint(self, text):
        """Caption drawn along the bottom of the view."""
        self._hint = text
        self._redraw()

    def set_editable(self, editable):
        self._editable = editable
        self.config(cursor="crosshair" if editable else "arrow")
        self._redraw()

    def set_accent(self, color):
        self._accent = color
        self._redraw()

    def set_outlines(self, outlines, color=None):
        """Draw these shapes over the image, as lines that stay thin at any zoom."""
        self._outlines = [list(map(tuple, o)) for o in (outlines or [])]
        if color:
            self._outline_color = color
        self._redraw()

    def set_frames(self, frames):
        """Draw these boxes over the image, dashed and labelled, without
        making them editable. `frames` lists (roi, colour, label)."""
        self._frames = [(dict(r), c, t) for r, c, t in (frames or []) if r]
        self._redraw()

    def lock_size(self, wh):
        """Pin the box to (w, h), or pass None to allow free drawing again."""
        self._locked_size = tuple(wh) if wh else None
        self._redraw()

    def _place_locked(self, cx, cy):
        """A locked-size box centred on (cx, cy), kept inside the image."""
        w, h = self._locked_size
        ih, iw = self._image.shape[:2]
        w, h = min(w, iw), min(h, ih)
        x = min(max(cx - w // 2, 0), iw - w)
        y = min(max(cy - h // 2, 0), ih - h)
        return {"x": int(x), "y": int(y), "width": int(w), "height": int(h)}

    def get_roi(self):
        return dict(self._roi) if self._roi else None

    def set_roi(self, roi, notify=True):
        self._roi = dict(roi) if roi else None
        self._redraw()
        if notify:
            self._notify()

    def clear_roi(self, event=None):
        if not self._editable:
            return
        self._roi = None
        self._redraw()
        self._notify()

    # -- coordinate mapping -------------------------------------------------

    def _compute_view(self):
        if self._image is None:
            self._view = None
            return
        cw, ch = self.winfo_width(), self.winfo_height()
        if cw < 5 or ch < 5:
            self._view = None
            return
        ih, iw = self._image.shape[:2]
        scale = min(cw / iw, ch / ih) * self._zoom
        dw, dh = max(1, int(iw * scale)), max(1, int(ih * scale))
        if self._centre is None:
            ox, oy = (cw - dw) // 2, (ch - dh) // 2
        else:
            # Centre on the chosen point, but never scroll past an edge of
            # the image while it is bigger than the view
            ox = cw / 2 - self._centre[0] * scale
            oy = ch / 2 - self._centre[1] * scale
            ox = (cw - dw) / 2 if dw <= cw else min(0, max(cw - dw, ox))
            oy = (ch - dh) / 2 if dh <= ch else min(0, max(ch - dh, oy))
            self._centre = ((cw / 2 - ox) / scale, (ch / 2 - oy) / scale)
        self._view = (scale, ox, oy, dw, dh)

    def _to_screen(self, ix, iy):
        s, ox, oy, _, _ = self._view
        return ox + ix * s, oy + iy * s

    def _to_image(self, sx, sy):
        s, ox, oy, _, _ = self._view
        ih, iw = self._image.shape[:2]
        ix = min(max((sx - ox) / s, 0), iw)
        iy = min(max((sy - oy) / s, 0), ih)
        return int(round(ix)), int(round(iy))

    def _roi_screen(self):
        r = self._roi
        x0, y0 = self._to_screen(r["x"], r["y"])
        x1, y1 = self._to_screen(r["x"] + r["width"], r["y"] + r["height"])
        return x0, y0, x1, y1

    # -- drawing ------------------------------------------------------------

    def _redraw(self):
        self.delete("all")
        self._compute_view()
        cw, ch = max(self.winfo_width(), 1), max(self.winfo_height(), 1)

        if self._view is None:
            self.create_text(cw // 2, ch // 2, text=self._placeholder,
                             fill=TXT_FAINT, font=(FONT, 13), justify="center")
            return

        s, ox, oy, dw, dh = self._view
        self._draw_picture(s, ox, oy, dw, dh, cw, ch)
        self.create_rectangle(ox, oy, ox + dw, oy + dh, outline=LINE)

        for shape in self._outlines:
            pts = [c for x, y in shape for c in self._to_screen(x, y)]
            self.create_polygon(*pts, outline=self._outline_color, fill="", width=2)

        for r, colour, label in self._frames:
            x0, y0 = self._to_screen(r["x"], r["y"])
            x1, y1 = self._to_screen(r["x"] + r["width"], r["y"] + r["height"])
            self.create_rectangle(x0, y0, x1, y1, outline=colour, width=2, dash=(6, 3))
            if label:
                tid = self.create_text(x0 + 3, y0 + 3, text=label, anchor="nw",
                                       fill=ui.readable_on(colour), font=(MONO, 10, "bold"))
                bx0, by0, bx1, by1 = self.bbox(tid)
                rid = self.create_rectangle(bx0 - 3, by0 - 1, bx1 + 3, by1 + 1,
                                            fill=colour, outline="")
                self.tag_raise(tid, rid)

        if self._roi:
            self._draw_marker()
        elif self._drag and self._drag["mode"] == "new":
            x0, y0 = self._to_screen(*self._drag["anchor"])
            x1, y1 = self._to_screen(*self._drag["cursor"])
            self.create_rectangle(x0, y0, x1, y1, outline=ui.ACCENT_FILL, width=2,
                                  dash=(4, 3))

        if self._hint:
            tid = self.create_text(cw // 2, ch - 12, text=self._hint, fill=TXT,
                                   font=(FONT, 11))
            bx0, by0, bx1, by1 = self.bbox(tid)
            rid = self.create_rectangle(bx0 - 6, by0 - 2, bx1 + 6, by1 + 2,
                                        fill=PANEL, outline=LINE)
            self.tag_raise(tid, rid)

    # How bright the picture stays outside the ROI being drawn
    DIM = 0.45

    def _draw_picture(self, s, ox, oy, dw, dh, cw, ch):
        """Draw the picture, outside the ROI darkened evenly so the ROI reads at
        a glance while every pixel stays as the camera saw it.

        A picture drawn once, such as a live view's frame, is darkened and
        scaled in one go. Drawn again in the same view, as on every mouse move
        of a drag, it is drawn from the scaled picture kept, bright and
        darkened, and only the bright patch inside the ROI is built anew.
        """
        img = self._shown
        key = (s, ox, oy, dw, dh, cw, ch, self._zoom <= 1.0)
        pic = self._pic
        fresh = pic is None or pic["img"] is not img or pic["key"] != key
        if fresh:
            pic = self._pic = self._view_patch(img, s, ox, oy, dw, dh, cw, ch, key)
        if pic is None:
            return
        # The ROI, cut to the part of the picture drawn, in that part's pixels
        if self._roi:
            x0, y0, x1, y1 = pic["region"]
            roi = (min(max(int(self._roi["x"]), x0), x1) - x0,
                   min(max(int(self._roi["y"]), y0), y1) - y0,
                   min(max(int(self._roi["x"] + self._roi["width"]), x0), x1) - x0,
                   min(max(int(self._roi["y"] + self._roi["height"]), y0), y1) - y0)
        if fresh:
            rgb = pic["rgb"]
            if self._roi:
                rx0, ry0, rx1, ry1 = roi
                out = (rgb * self.DIM).astype(rgb.dtype)
                out[ry0:ry1, rx0:rx1] = rgb[ry0:ry1, rx0:rx1]
                rgb = out
            self._photo = ImageTk.PhotoImage(
                Image.fromarray(rgb).resize(pic["size"], pic["resample"]))
            self.create_image(*pic["at"], image=self._photo, anchor="nw")
            return
        if pic["bright"] is None:
            pic["bright"] = Image.fromarray(pic["rgb"]).resize(pic["size"], pic["resample"])
        if not self._roi:
            if pic["bright_photo"] is None:
                pic["bright_photo"] = ImageTk.PhotoImage(pic["bright"])
            self.create_image(*pic["at"], image=pic["bright_photo"], anchor="nw")
            return
        if pic["dim_photo"] is None:
            pic["dim_photo"] = ImageTk.PhotoImage(Image.fromarray(
                (np.asarray(pic["bright"]) * self.DIM).astype(np.uint8)))
        self.create_image(*pic["at"], image=pic["dim_photo"], anchor="nw")
        fx, fy = pic["size"][0] / pic["rgb"].shape[1], pic["size"][1] / pic["rgb"].shape[0]
        box = (round(roi[0] * fx), round(roi[1] * fy), round(roi[2] * fx), round(roi[3] * fy))
        if box[2] > box[0] and box[3] > box[1]:
            self._photo = ImageTk.PhotoImage(pic["bright"].crop(box))
            self.create_image(pic["at"][0] + box[0], pic["at"][1] + box[1],
                              image=self._photo, anchor="nw")

    @staticmethod
    def _view_patch(img, s, ox, oy, dw, dh, cw, ch, key):
        """The part of `img` the view shows, and how it is scaled: all of it
        fitted into (dw, dh), or when zoomed in just the part in view --
        scaling the whole frame at 16x would build an image hundreds of
        megapixels big."""
        ih, iw = img.shape[:2]
        if key[-1]:                             # not zoomed in
            x0, y0, x1, y1 = 0, 0, iw, ih
            fit = min(dw / iw, dh / ih)
            w, h = max(1, int(iw * fit)), max(1, int(ih * fit))
            at = (ox, oy)
            resample = Image.Resampling.BILINEAR
        else:
            x0, y0 = max(0, int(-ox / s)), max(0, int(-oy / s))
            x1, y1 = min(iw, int((cw - ox) / s) + 2), min(ih, int((ch - oy) / s) + 2)
            if x1 <= x0 or y1 <= y0:
                return None
            w, h = max(1, round((x1 - x0) * s)), max(1, round((y1 - y0) * s))
            at = (ox + x0 * s, oy + y0 * s)
            # Close in, show the real pixels rather than a blur, so a stripe's
            # edge is where the camera saw it
            resample = Image.Resampling.NEAREST if s >= 2 else Image.Resampling.BILINEAR
        patch = img[y0:y1, x0:x1]
        rgb = cv2.cvtColor(patch, cv2.COLOR_GRAY2RGB if patch.ndim == 2 else cv2.COLOR_BGR2RGB)
        return {"img": img, "key": key, "at": at, "region": (x0, y0, x1, y1), "rgb": rgb,
                "size": (w, h), "resample": resample,
                "bright": None, "bright_photo": None, "dim_photo": None}

    def _draw_marker(self):
        s, ox, oy, dw, dh = self._view
        x0, y0, x1, y1 = self._roi_screen()

        self.create_rectangle(x0, y0, x1, y1, outline=self._accent, width=2)

        # Corner arms read as a machine-vision reticle rather than a plain box.
        arm = min(18, max(6, int((x1 - x0) // 4)), max(6, int((y1 - y0) // 4)))
        for cx, cy, sx, sy in ((x0, y0, 1, 1), (x1, y0, -1, 1),
                               (x0, y1, 1, -1), (x1, y1, -1, -1)):
            self.create_line(cx, cy, cx + arm * sx, cy, fill=self._accent, width=4)
            self.create_line(cx, cy, cx, cy + arm * sy, fill=self._accent, width=4)

        if self._editable and self._locked_size is None:
            for _, hx, hy in self._handles(x0, y0, x1, y1):
                self.create_rectangle(hx - self.HANDLE, hy - self.HANDLE,
                                      hx + self.HANDLE, hy + self.HANDLE,
                                      fill=self._accent, outline=PANEL)

        label = "%d x %d px" % (self._roi["width"], self._roi["height"])
        ly = y0 - 11 if y0 - 11 > oy + 8 else y1 + 12
        tid = self.create_text(x0 + 2, ly, text=label,
                               fill=ui.readable_on(self._accent), anchor="w",
                               font=(MONO, 11, "bold"))
        bx0, by0, bx1, by1 = self.bbox(tid)
        rid = self.create_rectangle(bx0 - 4, by0 - 2, bx1 + 4, by1 + 2,
                                    fill=self._accent, outline="")
        self.tag_raise(tid, rid)

    @staticmethod
    def _handles(x0, y0, x1, y1):
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        return (("nw", x0, y0), ("n", mx, y0), ("ne", x1, y0),
                ("w", x0, my), ("e", x1, my),
                ("sw", x0, y1), ("s", mx, y1), ("se", x1, y1))

    # -- hit testing --------------------------------------------------------

    def _hit(self, sx, sy):
        """'nw'..'se' for a handle, 'move' inside the box, or None."""
        if not self._roi or self._view is None:
            return None
        x0, y0, x1, y1 = self._roi_screen()
        if self._locked_size is None:
            for name, hx, hy in self._handles(x0, y0, x1, y1):
                if abs(sx - hx) <= self.GRAB and abs(sy - hy) <= self.GRAB:
                    return name
        if x0 <= sx <= x1 and y0 <= sy <= y1:
            return "move"
        return None

    def _on_hover(self, event):
        if not self._editable or self._drag:
            return
        self.config(cursor=self._CURSORS.get(self._hit(event.x, event.y), "crosshair"))

    # -- interaction --------------------------------------------------------

    def _on_press(self, event):
        if not self._editable or self._view is None:
            return
        self.focus_set()
        hit = self._hit(event.x, event.y)
        if hit:
            self._drag = {"mode": hit, "roi0": dict(self._roi),
                          "origin": self._to_image(event.x, event.y)}
        elif self._locked_size is not None:
            # Locked: drop the box where they pointed and let the same gesture
            # nudge it, rather than making them draw a box that cannot resize.
            pt = self._to_image(event.x, event.y)
            self._roi = self._place_locked(*pt)
            self._drag = {"mode": "move", "roi0": dict(self._roi), "origin": pt}
            self._redraw()
            self._notify()
        else:
            anchor = self._to_image(event.x, event.y)
            self._drag = {"mode": "new", "anchor": anchor, "cursor": anchor}
            self._roi = None
            self._redraw()

    def _on_drag(self, event):
        if not self._drag:
            return
        pt = self._to_image(event.x, event.y)
        mode = self._drag["mode"]

        if mode == "new":
            self._drag["cursor"] = pt
        elif mode == "move":
            r0 = self._drag["roi0"]
            ox_, oy_ = self._drag["origin"]
            ih, iw = self._image.shape[:2]
            nx = min(max(r0["x"] + pt[0] - ox_, 0), iw - r0["width"])
            ny = min(max(r0["y"] + pt[1] - oy_, 0), ih - r0["height"])
            self._roi = {"x": nx, "y": ny,
                         "width": r0["width"], "height": r0["height"]}
        else:
            self._roi = self._resized(self._drag["roi0"], mode, pt)

        self._redraw()
        if mode != "new":
            self._notify(final=False)

    def _resized(self, r0, mode, pt):
        left, top = r0["x"], r0["y"]
        right, bottom = r0["x"] + r0["width"], r0["y"] + r0["height"]
        px, py = pt
        if "n" in mode:
            top = min(py, bottom - self.MIN_ROI)
        if "s" in mode:
            bottom = max(py, top + self.MIN_ROI)
        if "w" in mode:
            left = min(px, right - self.MIN_ROI)
        if "e" in mode:
            right = max(px, left + self.MIN_ROI)
        return {"x": int(left), "y": int(top),
                "width": int(right - left), "height": int(bottom - top)}

    def _on_release(self, event):
        if not self._drag:
            return
        if self._drag["mode"] == "new":
            (ax, ay), (bx, by) = self._drag["anchor"], self._drag["cursor"]
            x, y = min(ax, bx), min(ay, by)
            w, h = abs(bx - ax), abs(by - ay)
            self._roi = ({"x": x, "y": y, "width": w, "height": h}
                         if w >= self.MIN_ROI and h >= self.MIN_ROI else None)
        self._drag = None
        self._redraw()
        self._notify()

    def _notify(self, final=True):
        """`final` is False for the intermediate states of a drag, so listeners
        can keep cheap readouts live but defer expensive redraws to the release."""
        if self._on_change:
            self._on_change(self.get_roi(), final)


# ═══════════════════════════════════════════════════════════════════════════════
# Page
# ═══════════════════════════════════════════════════════════════════════════════

_ORPHAN = "!unmapped:"

# The tabs: each camera's checks, each with its own taught parts.
# (tab, camera source, check, label)
_TABS = (("cam1_stripes", "cam1", "stripes", "CAM1 - STRIPES"),
         ("cam1_obj", "cam1", "object", "CAM1 - OBJ"),
         ("cam1_measure", "cam1", "measure", "CAM1 - MEASURE"),
         ("cam1_optical", "cam1", "optical", "CAM1 - OPTICAL"),
         ("cam2_stripes", "cam2", "stripes", "CAM2 - STRIPES"),
         ("cam2_obj", "cam2", "object", "CAM2 - OBJ"),
         ("cam2_optical", "cam2", "optical", "CAM2 - OPTICAL"))

# Each check's name on its tab, under its camera
_CHECK_TITLES = {"stripes": "Stripes", "object": "Object", "measure": "Cable Measurement",
                 "optical": "Optical Measurement"}

# The tab last open, so the page reopens on it
_last_tab = {"tab": _TABS[0][0]}

# Each camera's setting that turns its checks of the parts on or off
_CHECK_KEYS = {"cam1": "vision_enabled", "cam2": "cam2_enabled"}


class VisionSettings:
    """The page as a console: title bar, footer, and the page between them."""

    def __init__(self, root):
        self.root = root
        ui.apply(root)
        self.root.title("EOL Tester - Vision Settings")

        # The footer is packed before the body so it keeps the foot of the window.
        ui.page_header(root, "Vision Settings")
        ui.footer_bar(root)
        render(root)


def render(parent):
    """Render the Vision Settings page."""
    from vision_engine import VisionController, load_vision_config, save_vision_config
    from vision_engine import camera as cam_io
    from vision_engine.stripes import stripe_check
    from vision_engine.measurement import measure_check
    from vision_engine.optical import optical_check

    v_cfg = load_vision_config()
    alive = {"page": True}

    content = tk.Frame(parent, bg=BG)
    content.pack(fill="both", expand=True, padx=18, pady=14)
    content.columnconfigure(0, weight=1)
    content.rowconfigure(3, weight=1)

    # ── Top: the cameras, then the chosen camera's checks ──────────────────
    # A switch for each camera, with how it is, and beside it the chosen
    # camera's device, its buttons and whether it checks the parts. Under
    # it, a tab for each of that camera's checks.
    pages, tabs, cams = {}, {}, {}
    source_of = {tab: source for tab, source, _, _ in _TABS}
    # (state in words, colour) of each camera
    cam_states = {"cam1": ("Checking camera…", TXT_FAINT),
                  "cam2": ("Checking camera…", TXT_FAINT)}
    shown = {"tab": _last_tab["tab"] if _last_tab["tab"] in source_of else _TABS[0][0]}
    # The check last open on each camera, so switching camera comes back to it
    last_on = {source: next(t for t, s, _, _ in _TABS if s == source)
               for source in ("cam1", "cam2")}
    last_on[source_of[shown["tab"]]] = shown["tab"]

    cam_wrap = tk.Frame(content, bg=LINE)
    cam_wrap.grid(row=0, column=0, sticky="ew")
    cam_bar = tk.Frame(cam_wrap, bg=PANEL)
    cam_bar.pack(fill="x", padx=1, pady=1)
    switch = tk.Frame(cam_bar, bg=PANEL)
    switch.pack(side="left", padx=10, pady=10)
    # The chosen camera's own strip: device, buttons, on/off
    strips = tk.Frame(cam_bar, bg=PANEL)
    strips.pack(side="right", fill="y", padx=(0, 14))

    def _camera_button(source):
        number = source[-1]
        box = tk.Frame(switch, bg=PANEL, cursor="hand2", padx=16, pady=6,
                       highlightthickness=2, highlightbackground=LINE)
        box.pack(side="left", padx=(0, 10))
        top = tk.Frame(box, bg=PANEL)
        top.pack(anchor="w")
        dot = tk.Label(top, text="●", bg=PANEL, fg=TXT_FAINT, font=(FONT, 13))
        dot.pack(side="left", padx=(0, 8))
        name = tk.Label(top, text="Camera %s" % number, bg=PANEL, fg=TXT,
                        font=(FONT, 15, "bold"))
        name.pack(side="left")
        state = tk.Label(box, text="Checking camera…", bg=PANEL, fg=TXT_DIM,
                         font=(FONT, 10), anchor="w")
        state.pack(anchor="w", padx=(25, 0))
        cams[source] = {"box": box, "top": top, "dot": dot, "name": name,
                        "state": state, "hover": False}
        for w_ in (box, top, dot, name, state):
            w_.bind("<Button-1>", lambda e, s=source: _show_tab(last_on[s]))
            w_.bind("<Enter>", lambda e, s=source: _hover_camera(s, True))
            w_.bind("<Leave>", lambda e, s=source: _hover_camera(s, False))

    def _hover_camera(source, on):
        cams[source]["hover"] = on
        _paint_tabs()

    tab_wrap = tk.Frame(content, bg=BG)
    tab_wrap.grid(row=1, column=0, sticky="ew", pady=(6, 12))
    tab_bar = tk.Frame(tab_wrap, bg=BG)
    tab_bar.pack(fill="x")
    tk.Frame(tab_wrap, bg=LINE, height=1).pack(fill="x")

    def _tab(key, title):
        tab = tk.Frame(tab_bar, bg=BG, cursor="hand2")
        # The open tab is underlined
        mark = tk.Frame(tab, bg=BG, height=4)
        mark.pack(side="bottom", fill="x")
        name = tk.Label(tab, text=title, bg=BG, fg=TXT_DIM, font=(FONT, 13, "bold"),
                        padx=18, pady=8)
        name.pack(fill="both", expand=True)
        tabs[key] = {"frame": tab, "mark": mark, "name": name, "hover": False}
        for w_ in (tab, name):
            w_.bind("<Button-1>", lambda e, k=key: _show_tab(k))
            w_.bind("<Enter>", lambda e, k=key: _hover_tab(k, True))
            w_.bind("<Leave>", lambda e, k=key: _hover_tab(k, False))

    def _hover_tab(key, on):
        tabs[key]["hover"] = on
        _paint_tabs()

    def _paint_tabs():
        if not alive["page"]:
            return
        chosen = source_of[shown["tab"]]
        for source, c in cams.items():
            active = source == chosen
            fill = ui.ACCENT_SOFT if active or c["hover"] else PANEL
            for w_ in (c["box"], c["top"], c["dot"], c["name"], c["state"]):
                w_.config(bg=fill)
            c["box"].config(highlightbackground=ui.ACCENT_FILL if active else LINE)
            c["name"].config(fg=ACCENT if active else TXT)
            text, color = cam_states[source]
            c["dot"].config(fg=color)
            c["state"].config(text=text, fg=color if color != TXT_FAINT else TXT_DIM)
        for key, t in tabs.items():
            active = key == shown["tab"]
            fill = ui.ACCENT_SOFT if t["hover"] and not active else BG
            for w_ in (t["frame"], t["name"]):
                w_.config(bg=fill)
            t["mark"].config(bg=ui.ACCENT_FILL if active else fill)
            t["name"].config(fg=ACCENT if active else TXT_DIM)

    def _show_tab(key):
        shown["tab"] = _last_tab["tab"] = key
        source = source_of[key]
        last_on[source] = key
        # Only the chosen camera's checks, in their order, and its strip
        for t in tabs.values():
            t["frame"].pack_forget()
        for k, s, _, _ in _TABS:
            if s == source:
                tabs[k]["frame"].pack(side="left")
        for s, strip in cam_strips.items():
            if s == source:
                strip.pack(side="right", fill="y")
            else:
                strip.pack_forget()
        for k, page in pages.items():
            if k == key:
                page.grid()
            else:
                page.grid_remove()
        _paint_tabs()

    for source in ("cam1", "cam2"):
        _camera_button(source)
    for key, _, kind, _ in _TABS:
        _tab(key, _CHECK_TITLES[kind])

    if not _cv2_ok or not _pil_ok:
        missing = " and ".join(n for n, ok in
                               (("opencv-python", _cv2_ok), ("Pillow", _pil_ok)) if not ok)
        bar = tk.Frame(content, bg=ui.ROW_BAND)
        bar.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        tk.Label(bar, text="  %s is not installed — vision is unavailable until it is."
                           % missing, bg=ui.ROW_BAND, fg=TXT,
                 font=(FONT, 11, "bold"), pady=6).pack(anchor="w")

    def _page(key, about):
        """A tab's page: a line on what it checks, then its body."""
        page = tk.Frame(content, bg=BG)
        page.grid(row=3, column=0, sticky="nsew")
        page.columnconfigure(0, weight=1)
        page.rowconfigure(1, weight=1)
        tk.Label(page, text=about, bg=BG, fg=TXT_DIM, font=(FONT, 11),
                 anchor="w").grid(row=0, column=0, sticky="ew", pady=(0, 10))
        page_body = tk.Frame(page, bg=BG)
        page_body.grid(row=1, column=0, sticky="nsew")
        page_body.columnconfigure(0, weight=1)
        page_body.rowconfigure(0, weight=1)
        pages[key] = page
        return page_body

    def _rail(body):
        """The right-hand column of a page, scrolling when it runs long."""
        rail_scroll = ui.scrollable(body)
        rail_scroll.configure(width=340)
        rail_scroll.grid(row=0, column=1, sticky="ns")
        rail_scroll.grid_propagate(False)
        return rail_scroll.body

    # ── A camera's strip, in the top bar while it is chosen ────────────────
    # Each camera's device, its buttons and whether it checks the parts at
    # all, shown once for all of the camera's checks.
    cam_cards = {"cam1": [], "cam2": []}
    cam_strips = {}
    check_vars = {}
    # Called when a camera is set up afresh, by each of its pages
    on_camera_changed = {"cam1": [], "cam2": []}

    def _paint_camera(source, state_text, color):
        if not alive["page"]:
            return
        cam_states[source] = (state_text, color)
        for card in cam_cards[source]:
            card["state"].config(text=state_text, fg=color)
        _paint_tabs()

    def _refresh_camera(source):
        cam = _load_cam_cfg(source)
        idx, w, h = cam["index"], cam["width"], cam["height"]
        configured = cam["enabled"]
        for card in cam_cards[source]:
            card["device"].config(text=("Camera %d" % idx) if configured else "Not configured",
                                  fg=TXT if configured else TXT_FAINT)
            card["res"].config(text="%d x %d" % (w, h) if configured else "—",
                               fg=TXT if configured else TXT_FAINT)
        if not _cv2_ok:
            _paint_camera(source, "OpenCV missing", NG_RED)
            return
        if not configured:
            _paint_camera(source, "No camera configured", WARN)
            return
        _paint_camera(source, "Checking camera…", TXT_DIM)

        def _work():
            try:
                ok = cam_io.grab(idx, w, h, timeout=3.0) is not None
            except Exception:
                ok = False
            text, color = (("Camera %d ready" % idx, OK_GREEN) if ok else
                           ("Camera %d not responding" % idx, NG_RED))
            try:
                if alive["page"]:
                    parent.after(0, lambda: _paint_camera(source, text, color))
            except Exception:
                pass

        threading.Thread(target=_work, daemon=True).start()

    def _configure_camera(source):
        number = source[-1]
        if _open_camera_dialog(parent, source, "Camera %s" % number, picture=True):
            _refresh_camera(source)
            for refresh in on_camera_changed[source]:
                refresh()

    def _save_check_on(source):
        """Save the camera's on/off box as soon as it is clicked."""
        cfg = load_vision_config()
        cfg[_CHECK_KEYS[source]] = check_vars[source].get()
        try:
            save_vision_config(cfg)
        except OSError as e:
            messagebox.showerror("Vision Settings", "Could not save:\n\n%s" % e,
                                 parent=parent)
            return
        v_cfg.update(cfg)

    def _camera_strip(source):
        number = source[-1]
        strip = tk.Frame(strips, bg=PANEL)
        cam_strips[source] = strip
        info = tk.Frame(strip, bg=PANEL)
        info.pack(side="left", padx=(0, 16))
        widgets = {}
        for key, label in (("device", "Device"), ("res", "Resolution")):
            row = tk.Frame(info, bg=PANEL)
            row.pack(anchor="w")
            tk.Label(row, text=label, bg=PANEL, fg=TXT_DIM, font=(FONT, 10),
                     width=10, anchor="w").pack(side="left")
            widgets[key] = tk.Label(row, text="—", bg=PANEL, fg=TXT, font=(MONO, 11),
                                    anchor="w")
            widgets[key].pack(side="left")
        # The state is shown on the camera's switch; kept here for _paint_camera
        widgets["state"] = cams[source]["state"]
        cam_cards[source].append(widgets)
        _btn(strip, "Configure…", BTN_NEUTRAL, icon="gear",
             command=lambda: _configure_camera(source)).pack(side="left", pady=12)
        _btn(strip, "Re-check", BTN_NEUTRAL, icon="refresh",
             command=lambda: _refresh_camera(source)).pack(side="left", padx=(6, 16), pady=12)

        # Before each camera had its own setting, one turned both on or off
        key = _CHECK_KEYS[source]
        check_vars[source] = tk.BooleanVar(
            value=bool(v_cfg.get(key, v_cfg.get("vision_enabled", True))))
        check_vars[source].trace_add("write", lambda *_a: _save_check_on(source))
        on_box = tk.Frame(strip, bg=PANEL)
        on_box.pack(side="left")
        ttk.Checkbutton(on_box, text="Camera %s checks the parts" % number,
                        variable=check_vars[source]).pack(anchor="w")
        tk.Label(on_box, text="All its checks below. Saved as soon as it is clicked.",
                 bg=PANEL, fg=TXT_FAINT, font=(FONT, 9), anchor="w").pack(anchor="w")

    for source in ("cam1", "cam2"):
        _camera_strip(source)

    # ══ Object check: the right part is in the fixture ════════════════════
    def _object_page(key, source):
        number = source[-1]
        ctrl = VisionController(source)
        body = _page(key, "Camera %s checks that the right part is in the fixture, by "
                          "template matching (normalised cross-correlation)." % number)

        parts_card = _card(body, "Taught Parts",
                           "each part number maps to one template dataset", icon="list")
        parts_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        rail = _rail(body)

        # ── Parts table ────────────────────────────────────────────────────
        pb = parts_card.body
        toolbar = tk.Frame(pb, bg=PANEL)
        toolbar.pack(fill="x", pady=(0, 10))

        table_wrap = tk.Frame(pb, bg=PANEL)
        table_wrap.pack(fill="both", expand=True)

        cols = ("part", "file", "refs", "roi", "thresh", "taught", "status")
        heads = {"part": ("PART NUMBER", 150, "w"), "file": ("MODEL FILE", 150, "w"),
                 "refs": ("REFS", 60, "center"), "roi": ("TEMPLATE", 115, "center"),
                 "thresh": ("THRESHOLD", 115, "center"),
                 "taught": ("TAUGHT", 185, "center"), "status": ("STATUS", 150, "w")}

        tree = ttk.Treeview(table_wrap, columns=cols, show="headings", selectmode="browse")
        sb = ttk.Scrollbar(table_wrap, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        tree.pack(fill="both", expand=True)

        for c in cols:
            text, width, anchor = heads[c]
            tree.heading(c, text=text)
            tree.column(c, width=width, anchor=anchor,
                        stretch=(c in ("part", "file", "status")))

        tree.tag_configure("ready", foreground=TXT)
        tree.tag_configure("problem", foreground=WARN)
        tree.tag_configure("empty", foreground=TXT_FAINT)

        # Contextual strip under the table: explains the selected row and
        # carries the one action that only makes sense for unmapped files.
        detail = tk.Frame(pb, bg=PANEL, height=34)
        detail.pack(fill="x", pady=(8, 0))
        detail.pack_propagate(False)
        detail_lbl = tk.Label(detail, text="", bg=PANEL, fg=TXT_FAINT,
                              font=(FONT, 11), anchor="w")
        detail_lbl.pack(side="left", fill="x", expand=True)
        btn_map = _btn(detail, "Map to Part…", BTN_PRIMARY, pady=3, font_size=10)

        def _refresh_table(select=None):
            if not alive["page"]:
                return
            remembered = select or (tree.selection()[0] if tree.selection() else None)
            tree.delete(*tree.get_children())
            ctrl.reload_config()

            mapped_files = set()
            for pno, filename in sorted(ctrl.get_mapped_parts().items()):
                mapped_files.add(filename)
                info = ctrl.model_info(pno)
                if info is None:
                    tree.insert("", "end", iid=pno, tags=("problem",),
                                values=(pno, filename, "—", "—", "—", "—", "FILE MISSING"))
                else:
                    tw, th = info["template_size"]
                    sizes = ("%d x %d" % (tw, th) if info["uniform_templates"]
                             else "varied (%d)" % len(set(info["template_sizes"])))
                    # A threshold this low passes almost any frame, so the part
                    # looks guarded while nothing is really being checked. Say so.
                    weak = info["threshold"] < 0.55
                    tree.insert("", "end", iid=pno, tags=("problem" if weak else "ready",),
                                values=(pno, filename, info["references"],
                                        sizes,
                                        "%.2f" % info["threshold"],
                                        str(info["created"]).replace("T", "  "),
                                        "Threshold too low" if weak else "Ready"))

            # Files on disk that no part number resolves to. Production cannot
            # reach these, so surface them rather than letting them look installed.
            if os.path.isdir(ctrl.models_dir):
                for f in sorted(os.listdir(ctrl.models_dir)):
                    if f.endswith(".npz") and f not in mapped_files:
                        tree.insert("", "end", iid=_ORPHAN + f, tags=("problem",),
                                    values=("—", f, "—", "—", "—", "—", "NOT MAPPED"))

            if not tree.get_children():
                tree.insert("", "end", iid="!none", tags=("empty",),
                            values=("—", "No parts taught yet", "", "", "", "",
                                    "Start with “Teach New Part”"))

            if remembered and tree.exists(remembered):
                tree.selection_set(remembered)
                tree.see(remembered)
            _on_select()
            _refresh_coverage()

        def _selection():
            """(kind, value) where kind is 'part', 'orphan' or None."""
            sel = tree.selection()
            if not sel or sel[0] == "!none":
                return None, None
            if sel[0].startswith(_ORPHAN):
                return "orphan", sel[0][len(_ORPHAN):]
            return "part", sel[0]

        # ── Right rail: part coverage ──────────────────────────────────────
        # The parts table audits datasets — files that exist and whether
        # they're wired up. This audits the other direction: real parts in the
        # master that the line will build with no vision dataset at all, which
        # is the actual production exposure, not a stray file on disk.
        cov_card = _card(rail, "Part Coverage", icon="clipboard")
        cov_card.pack(fill="x", padx=(0, 6))
        cvb = cov_card.body
        tk.Label(cvb, text="Parts in the model master with no object check on camera %s."
                           % number,
                 bg=PANEL, fg=TXT_FAINT, font=(FONT, 10), anchor="w", justify="left",
                 wraplength=265).pack(fill="x")
        cov_summary = tk.Label(cvb, text="Checking…", bg=PANEL, fg=TXT_DIM,
                               font=(FONT, 11, "bold"), anchor="w")
        cov_summary.pack(fill="x", pady=(4, 0))
        cov_list = tk.Listbox(cvb, font=(MONO, 11), height=6,
                              selectmode="browse", activestyle="none")
        cov_list.pack(fill="x", pady=(6, 0))

        def _refresh_coverage():
            if not alive["page"]:
                return
            master_parts = _fetch_master_parts()
            cov_list.delete(0, "end")
            if master_parts is None:
                cov_summary.config(text="Model master unreachable", fg=WARN)
                cov_list.insert("end", "  Could not reach the database.")
                return
            if not master_parts:
                cov_summary.config(text="No parts in the master yet", fg=TXT_FAINT)
                return
            mapped = set(ctrl.get_mapped_parts())
            missing = [pno for pno, _ in master_parts if pno not in mapped]
            covered = len(master_parts) - len(missing)
            cov_summary.config(text="%d of %d parts have vision" % (covered, len(master_parts)),
                               fg=OK_GREEN if not missing else WARN)
            for pno in missing:
                cov_list.insert("end", "  " + pno)

        # ── Right rail: default threshold ──────────────────────────────────
        insp_card = _card(rail, "Inspection", icon="gear")
        insp_card.pack(fill="x", padx=(0, 6), pady=(12, 0))
        ib = insp_card.body

        thresh_var = tk.DoubleVar(value=float(ctrl.default_threshold))
        initial = {"value": round(thresh_var.get(), 2)}

        th_head = tk.Frame(ib, bg=PANEL)
        th_head.pack(fill="x")
        tk.Label(th_head, text="Default match threshold", bg=PANEL, fg=TXT,
                 font=(FONT, 11, "bold")).pack(side="left")
        th_val = tk.Label(th_head, text="0.75", bg=PANEL, fg=ACCENT,
                          font=(MONO, 14, "bold"))
        th_val.pack(side="right")

        scale = ttk.Scale(ib, from_=0.40, to=0.99, orient="horizontal",
                          variable=thresh_var)
        scale.pack(fill="x", pady=(6, 2))

        ticks = tk.Frame(ib, bg=PANEL)
        ticks.pack(fill="x")
        tk.Label(ticks, text="lenient", bg=PANEL, fg=TXT_FAINT,
                 font=(FONT, 10)).pack(side="left")
        tk.Label(ticks, text="strict", bg=PANEL, fg=TXT_FAINT,
                 font=(FONT, 10)).pack(side="right")

        th_caption = tk.Label(ib, text="", bg=PANEL, fg=TXT_DIM, font=(FONT, 10),
                              wraplength=265, justify="left", anchor="w")
        th_caption.pack(fill="x", pady=(8, 0))

        tk.Label(ib, text="Applies to parts taught from now on. Each taught part keeps "
                          "the threshold it was saved with — change one from the table.",
                 bg=PANEL, fg=TXT_FAINT, font=(FONT, 10), wraplength=265,
                 justify="left", anchor="w").pack(fill="x", pady=(8, 0))

        save_row = tk.Frame(ib, bg=PANEL)
        save_row.pack(fill="x", pady=(12, 0))
        btn_save = _btn(save_row, "Save Settings", BTN_PRIMARY, icon="check")
        btn_save.pack(side="right")
        dirty_lbl = tk.Label(save_row, text="", bg=PANEL, fg=WARN, font=(FONT, 11, "bold"))
        dirty_lbl.pack(side="left")

        tk.Frame(rail, bg=BG, height=12).pack(fill="x")

        def _on_settings_change(*_a):
            val = round(thresh_var.get(), 2)
            th_val.config(text="%.2f" % val)
            caption, color = _threshold_caption(val)
            th_caption.config(text=caption, fg=color)
            changed = val != initial["value"]
            dirty_lbl.config(text="Unsaved changes" if changed else "", fg=WARN)
            _set_btn_enabled(btn_save, changed)

        thresh_var.trace_add("write", _on_settings_change)

        def _save_settings():
            val = round(thresh_var.get(), 2)
            cfg = load_vision_config()      # keep what the dialogs saved
            cfg[ctrl.threshold_key] = val
            try:
                save_vision_config(cfg)
            except OSError as e:
                messagebox.showerror("Vision Settings", "Could not save:\n\n%s" % e,
                                     parent=parent)
                return
            v_cfg.update(cfg)
            ctrl.reload_config()
            initial["value"] = val
            _set_btn_enabled(btn_save, False)
            dirty_lbl.config(text="Saved", fg=OK_GREEN)
            parent.after(1800, lambda: dirty_lbl.config(text="", fg=WARN)
                         if alive["page"] else None)

        btn_save.configure(command=_save_settings)
        _on_settings_change()

        # ── Row actions ────────────────────────────────────────────────────

        def _teach(part_number=None):
            saved = _open_teach_wizard(parent, ctrl, part_number)
            if saved:
                _refresh_table(select=saved)

        def _reteach():
            kind, value = _selection()
            if kind == "part":
                _teach(value)

        def _run_test():
            kind, value = _selection()
            if kind == "part" and ctrl.model_info(value) is not None:
                _open_test_dialog(parent, ctrl, value, on_changed=_refresh_table)

        def _set_threshold():
            kind, value = _selection()
            if kind != "part":
                return
            info = ctrl.model_info(value)
            if info is None:
                return
            if _open_threshold_dialog(parent, ctrl, value, info["threshold"]):
                _refresh_table(select=value)

        def _map_orphan():
            kind, filename = _selection()
            if kind != "orphan":
                return
            pno = _prompt_part_number(
                parent, "Map Model File",
                "Part number that should use “%s”:" % filename,
                taken=set(ctrl.get_mapped_parts()))
            if not pno:
                return
            try:
                ctrl.map_model_file(pno, filename)
            except ValueError as e:
                messagebox.showerror("Map Model", str(e), parent=parent)
                return
            _refresh_table(select=pno)

        def _delete():
            kind, value = _selection()
            if kind == "orphan":
                if not messagebox.askyesno(
                        "Delete Model File",
                        "Permanently delete the unmapped file “%s”?" % value,
                        parent=parent):
                    return
                try:
                    os.remove(os.path.join(ctrl.models_dir, value))
                except OSError as e:
                    messagebox.showerror("Delete", str(e), parent=parent)
                    return
            elif kind == "part":
                if not messagebox.askyesno(
                        "Delete Dataset",
                        "Delete camera %s's object check for part “%s”?\n\n"
                        "Camera %s will no longer check this part for it on the line."
                        % (number, value, number), parent=parent):
                    return
                ctrl.delete_model(value)
            else:
                return
            _refresh_table()

        btn_teach = _btn(toolbar, "Teach New Part", BTN_SUCCESS, icon="box",
                         command=lambda: _teach(None), pady=7)
        btn_teach.pack(side="left")
        btn_reteach = _btn(toolbar, "Re-teach", BTN_NEUTRAL, icon="refresh",
                           command=_reteach, pady=7)
        btn_reteach.pack(side="left", padx=(8, 0))
        btn_test = _btn(toolbar, "Run Test", BTN_PRIMARY, icon="play",
                        command=_run_test, pady=7)
        btn_test.pack(side="left", padx=(8, 0))
        btn_thresh = _btn(toolbar, "Threshold…", BTN_NEUTRAL, icon="ruler",
                          command=_set_threshold, pady=7)
        btn_thresh.pack(side="left", padx=(8, 0))
        btn_del = _btn(toolbar, "Delete", BTN_DANGER, icon="alert",
                       command=_delete, pady=7)
        btn_del.pack(side="left", padx=(8, 0))
        btn_map.configure(command=_map_orphan)

        def _on_select(event=None):
            kind, value = _selection()
            is_part = kind == "part"
            info = ctrl.model_info(value) if is_part else None
            usable = info is not None
            for b, on in ((btn_reteach, is_part), (btn_test, usable),
                          (btn_thresh, usable), (btn_del, kind is not None)):
                _set_btn_enabled(b, on)

            if kind == "orphan":
                detail_lbl.config(
                    text="Not mapped to any part number — production cannot use this file.",
                    fg=WARN)
                btn_map.pack(side="right")
            else:
                btn_map.pack_forget()
                if is_part and not usable:
                    detail_lbl.config(
                        text="Mapped file is missing from %s — re-teach this part."
                             % os.path.relpath(ctrl.models_dir, os.path.dirname(
                                 os.path.abspath(__file__))),
                        fg=WARN)
                elif usable and info["threshold"] < 0.55:
                    detail_lbl.config(
                        text="This part passes at a %.2f match — near enough to accept any "
                             "frame. Raise it with “Threshold…”." % info["threshold"],
                        fg=WARN)
                elif is_part:
                    detail_lbl.config(
                        text="Run Test captures a live frame and judges it exactly as the "
                             "test cycle does.", fg=TXT_FAINT)
                else:
                    detail_lbl.config(text="", fg=TXT_FAINT)

        tree.bind("<<TreeviewSelect>>", _on_select)
        tree.bind("<Double-1>", lambda e: _run_test())
        tree.bind("<Delete>", lambda e: _delete())

        on_camera_changed[source].append(_refresh_table)
        return _refresh_table

    # ══ Stripe check: the painted stripes on the cable ════════════════════
    def _stripe_page(key, source):
        number = source[-1]
        check = stripe_check.for_camera(source)
        body = _page(key, "Camera %s checks the painted stripes on the cable: the cable's "
                          "colour, and each group's stripe count and colours." % number)

        s_card = _card(body, "Stripe Parts",
                       "each part number's stripe groups, taught on camera %s" % number,
                       icon="list")
        s_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        sp = s_card.body
        s_toolbar = tk.Frame(sp, bg=PANEL)
        s_toolbar.pack(fill="x", pady=(0, 10))

        s_wrap = tk.Frame(sp, bg=PANEL)
        s_wrap.pack(fill="both", expand=True)
        s_cols = ("part", "cable", "stripes", "groups", "size", "taught", "status")
        s_heads = {"part": ("PART NUMBER", 150, "w"), "cable": ("CABLE", 110, "center"),
                   "stripes": ("STRIPES", 200, "w"), "groups": ("GROUPS", 70, "center"),
                   "size": ("TAUGHT AT", 110, "center"), "taught": ("TAUGHT", 170, "center"),
                   "status": ("STATUS", 150, "w")}
        stripe_tree = ttk.Treeview(s_wrap, columns=s_cols, show="headings",
                                   selectmode="browse")
        s_sb = ttk.Scrollbar(s_wrap, orient="vertical", command=stripe_tree.yview)
        stripe_tree.configure(yscrollcommand=s_sb.set)
        s_sb.pack(side="right", fill="y")
        stripe_tree.pack(fill="both", expand=True)
        for c in s_cols:
            text, width, anchor = s_heads[c]
            stripe_tree.heading(c, text=text)
            stripe_tree.column(c, width=width, anchor=anchor,
                               stretch=(c in ("part", "stripes", "status")))
        stripe_tree.tag_configure("ready", foreground=TXT)
        stripe_tree.tag_configure("problem", foreground=WARN)
        stripe_tree.tag_configure("empty", foreground=TXT_FAINT)

        s_detail = tk.Frame(sp, bg=PANEL, height=34)
        s_detail.pack(fill="x", pady=(8, 0))
        s_detail.pack_propagate(False)
        s_detail_lbl = tk.Label(s_detail, text="", bg=PANEL, fg=TXT_FAINT,
                                font=(FONT, 11), anchor="w")
        s_detail_lbl.pack(side="left", fill="x", expand=True)

        rail = _rail(body)

        # ── Right rail: how it judges ──────────────────────────────────────
        how_card = _card(rail, "How It Judges", icon="info")
        how_card.pack(fill="x", padx=(0, 6))
        for line in ("Each group has a cable ROI along the cable and a stripes ROI inside it.",
                     "A part passes when every group's cable colour, stripe count and stripe "
                     "colours match the good part it was taught from.",
                     "With one group, its stripes may sit anywhere along the cable ROI: the "
                     "marking needn't be in the same place on every cable.",
                     "On the line it needs several steady camera frames that agree.",
                     "NG: a wrong part. ERROR: a picture it can't judge reliably — blur, "
                     "glare, something over the cable or light unlike when it was taught."):
            tk.Label(how_card.body, text="•  " + line, bg=PANEL, fg=TXT_DIM,
                     font=(FONT, 10), wraplength=265, justify="left",
                     anchor="w").pack(fill="x", pady=(0, 6))
        tk.Frame(rail, bg=BG, height=12).pack(fill="x")

        def _stripe_status(model, cam):
            """(status, tag, explanation) for one part's stripe check."""
            size = model.get("frame_size")
            if stripe_check.needs_reteach(model):
                return ("Re-teach needed", "problem",
                        "Taught with the earlier stripe check — re-teach it before it is "
                        "used on the line.")
            if cam["enabled"] and size and tuple(size) != (cam["width"], cam["height"]):
                return ("Size differs", "problem",
                        "Taught at %d x %d, but camera %s is set to %d x %d — re-teach it, "
                        "or set camera %s back." % (size[0], size[1], number, cam["width"],
                                                    cam["height"], number))
            return ("Ready", "ready",
                    "Run Test judges camera %s exactly as the test cycle does." % number)

        def _stripe_selection():
            sel = stripe_tree.selection()
            return sel[0] if sel and sel[0] != "!none" else None

        def _on_stripe_select(event=None):
            pno = _stripe_selection()
            for b in (btn_s_reteach, btn_s_test, btn_s_del):
                _set_btn_enabled(b, pno is not None)
            if pno is None:
                s_detail_lbl.config(text="", fg=TXT_FAINT)
                return
            _, tag, why = _stripe_status(check.load_model(pno) or {}, _load_cam_cfg(source))
            s_detail_lbl.config(text=why, fg=WARN if tag == "problem" else TXT_FAINT)

        def _refresh_stripes(select=None):
            if not alive["page"]:
                return
            cam = _load_cam_cfg(source)
            remembered = select or _stripe_selection()
            stripe_tree.delete(*stripe_tree.get_children())
            for pno in check.taught_parts():
                model = check.load_model(pno) or {}
                groups = stripe_check.groups_of(model)
                status, tag, _ = _stripe_status(model, cam)
                size = model.get("frame_size")
                stripe_tree.insert("", "end", iid=pno, tags=(tag,), values=(
                    pno,
                    ", ".join(sorted({g.get("body_colour", "?") for g in groups})) or "—",
                    " + ".join("%s × %s" % (g.get("stripe_colour", "?"),
                                            g.get("stripe_count", "?"))
                               for g in groups) or "—",
                    len(groups) or "—",
                    "%d x %d" % tuple(size) if size else "—",
                    str(model.get("created", "—")).replace("T", "  "),
                    status))
            if not stripe_tree.get_children():
                stripe_tree.insert("", "end", iid="!none", tags=("empty",),
                                   values=("—", "", "No parts taught yet", "", "", "",
                                           "Start with “Teach New Part”"))
            if remembered and stripe_tree.exists(remembered):
                stripe_tree.selection_set(remembered)
                stripe_tree.see(remembered)
            _on_stripe_select()

        def _stripe_teach(part_number=None):
            saved = _open_stripe_teach(parent, check, part_number)
            if saved:
                _refresh_stripes(select=saved)

        def _stripe_test():
            pno = _stripe_selection()
            if pno:
                _open_stripe_test(parent, check, pno)

        def _stripe_delete():
            pno = _stripe_selection()
            if not pno or not messagebox.askyesno(
                    "Delete Stripe Check",
                    "Delete camera %s's stripe check for part “%s”?\n\n"
                    "Camera %s will no longer check this part's stripes on the line."
                    % (number, pno, number),
                    parent=parent):
                return
            check.delete_model(pno)
            _refresh_stripes()

        btn_s_teach = _btn(s_toolbar, "Teach New Part", BTN_SUCCESS, icon="box",
                           command=lambda: _stripe_teach(None), pady=7)
        btn_s_teach.pack(side="left")
        btn_s_reteach = _btn(s_toolbar, "Re-teach", BTN_NEUTRAL, icon="refresh",
                             command=lambda: _stripe_teach(_stripe_selection()), pady=7)
        btn_s_reteach.pack(side="left", padx=(8, 0))
        btn_s_test = _btn(s_toolbar, "Run Test", BTN_PRIMARY, icon="play",
                          command=_stripe_test, pady=7)
        btn_s_test.pack(side="left", padx=(8, 0))
        btn_s_del = _btn(s_toolbar, "Delete", BTN_DANGER, icon="alert",
                         command=_stripe_delete, pady=7)
        btn_s_del.pack(side="left", padx=(8, 0))
        stripe_tree.bind("<<TreeviewSelect>>", _on_stripe_select)
        stripe_tree.bind("<Double-1>", lambda e: _stripe_test())
        stripe_tree.bind("<Delete>", lambda e: _stripe_delete())

        on_camera_changed[source].append(_refresh_stripes)
        return _refresh_stripes

    # ══ Measurement: the cable's A and B lengths, on camera 1 ═════════════
    def _measure_page(key, source):
        number = source[-1]
        check = measure_check.for_camera(source)
        body = _page(key, "Camera %s measures the cable: A, from the fitting to the foam pad, "
                          "and B, the foam pad's length, each against its tolerances." % number)

        m_card = _card(body, "Measured Parts",
                       "each part number's lengths and tolerances, taught on camera %s" % number,
                       icon="list")
        m_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        mp = m_card.body
        m_toolbar = tk.Frame(mp, bg=PANEL)
        m_toolbar.pack(fill="x", pady=(0, 10))

        m_wrap = tk.Frame(mp, bg=PANEL)
        m_wrap.pack(fill="both", expand=True)
        m_cols = ("part", "a", "b", "foam", "size", "taught", "status")
        m_heads = {"part": ("PART NUMBER", 150, "w"), "a": ("A (mm)", 150, "center"),
                   "b": ("B (mm)", 150, "center"), "foam": ("FOAM PAD", 80, "center"),
                   "size": ("TAUGHT AT", 110, "center"), "taught": ("TAUGHT", 170, "center"),
                   "status": ("STATUS", 150, "w")}
        m_tree = ttk.Treeview(m_wrap, columns=m_cols, show="headings", selectmode="browse")
        m_sb = ttk.Scrollbar(m_wrap, orient="vertical", command=m_tree.yview)
        m_tree.configure(yscrollcommand=m_sb.set)
        m_sb.pack(side="right", fill="y")
        m_tree.pack(fill="both", expand=True)
        for c in m_cols:
            text, width, anchor = m_heads[c]
            m_tree.heading(c, text=text)
            m_tree.column(c, width=width, anchor=anchor, stretch=(c in ("part", "status")))
        m_tree.tag_configure("ready", foreground=TXT)
        m_tree.tag_configure("problem", foreground=WARN)
        m_tree.tag_configure("empty", foreground=TXT_FAINT)

        m_detail = tk.Frame(mp, bg=PANEL, height=34)
        m_detail.pack(fill="x", pady=(8, 0))
        m_detail.pack_propagate(False)
        m_detail_lbl = tk.Label(m_detail, text="", bg=PANEL, fg=TXT_FAINT,
                                font=(FONT, 11), anchor="w")
        m_detail_lbl.pack(side="left", fill="x", expand=True)

        rail = _rail(body)

        # ── Right rail: scale ──────────────────────────────────────────────
        sc_card = _card(rail, "Scale", icon="gear")
        sc_card.pack(fill="x", padx=(0, 6))
        sc_value = _kv_row(sc_card.body, "mm per pixel", "—", mono=True)
        sc_size = _kv_row(sc_card.body, "Set at", "—", mono=True)
        sc_note = tk.Label(sc_card.body, text="", bg=PANEL, fg=TXT_FAINT, font=(FONT, 10),
                           wraplength=265, justify="left", anchor="w")
        sc_note.pack(fill="x", pady=(6, 0))
        _btn(sc_card.body, "Calibrate…", BTN_NEUTRAL, icon="gear",
             command=lambda: _calibrate()).pack(anchor="w", pady=(8, 0))

        # ── Right rail: how it judges ──────────────────────────────────────
        how_card = _card(rail, "How It Judges", icon="info")
        how_card.pack(fill="x", padx=(0, 6), pady=(12, 0))
        for line in ("Calibrate the scale once: mark a known length on the ruler lying "
                     "beside the cable, at the cable's height.",
                     "Each part has a cable box, from just before the fitting to past the "
                     "foam pad, and the end its fitting is at.",
                     "A runs from where the fitting starts to where the foam pad starts; "
                     "B is the foam pad's length.",
                     "OK when A and B are both within their tolerances. NG: either is out. "
                     "ERROR: the fitting or the foam pad couldn't be found.",
                     "Calibrate again after moving or refocusing the camera, or changing "
                     "its resolution."):
            tk.Label(how_card.body, text="•  " + line, bg=PANEL, fg=TXT_DIM,
                     font=(FONT, 10), wraplength=265, justify="left",
                     anchor="w").pack(fill="x", pady=(0, 6))
        tk.Frame(rail, bg=BG, height=12).pack(fill="x")

        def _paint_scale(cam):
            scale = check.load_scale()
            if scale is None:
                sc_value.config(text="Not calibrated", fg=WARN)
                sc_size.config(text="—", fg=TXT_FAINT)
                sc_note.config(text="Calibrate before teaching a part.", fg=WARN)
                return
            sc_value.config(text="%.4f" % scale["mm_per_px"], fg=TXT)
            sc_size.config(text="%d x %d" % tuple(scale["frame_size"]), fg=TXT)
            if cam["enabled"] and tuple(scale["frame_size"]) != (cam["width"], cam["height"]):
                sc_note.config(text="Camera %s is now set to %d x %d — calibrate again."
                                    % (number, cam["width"], cam["height"]), fg=WARN)
            else:
                sc_note.config(text="From %.1f mm over %d px, %s."
                                    % (scale["length_mm"], scale["length_px"],
                                       str(scale.get("created", "")).replace("T", " ")),
                               fg=TXT_FAINT)

        def _m_status(model, cam):
            """(status, tag, explanation) for one part's measurement."""
            size = tuple(model.get("frame_size") or ())
            scale = check.load_scale()
            if scale is None:
                return ("No scale", "problem",
                        "Camera %s has no scale — calibrate it before this part is "
                        "measured on the line." % number)
            if tuple(scale["frame_size"]) != size:
                return ("Scale differs", "problem",
                        "Taught at %d x %d, but the scale was set at %d x %d — calibrate "
                        "again at %d x %d, or re-teach." % (size + tuple(scale["frame_size"])
                                                           + size))
            if cam["enabled"] and size != (cam["width"], cam["height"]):
                return ("Size differs", "problem",
                        "Taught at %d x %d, but camera %s is set to %d x %d — re-teach it, "
                        "or set camera %s back." % (size[0], size[1], number, cam["width"],
                                                    cam["height"], number))
            return ("Ready", "ready",
                    "Run Test measures camera %s exactly as the test cycle does." % number)

        def _m_selection():
            sel = m_tree.selection()
            return sel[0] if sel and sel[0] != "!none" else None

        def _on_m_select(event=None):
            pno = _m_selection()
            for b in (btn_m_reteach, btn_m_test, btn_m_del):
                _set_btn_enabled(b, pno is not None)
            if pno is None:
                m_detail_lbl.config(text="", fg=TXT_FAINT)
                return
            _, tag, why = _m_status(check.load_model(pno) or {}, _load_cam_cfg(source))
            m_detail_lbl.config(text=why, fg=WARN if tag == "problem" else TXT_FAINT)

        def _refresh_measure(select=None):
            if not alive["page"]:
                return
            cam = _load_cam_cfg(source)
            _paint_scale(cam)
            remembered = select or _m_selection()
            m_tree.delete(*m_tree.get_children())
            for pno in check.taught_parts():
                model = check.load_model(pno)
                if model is None:
                    continue
                status, tag, _ = _m_status(model, cam)
                a, b = measure_check.describe(model)
                size = model.get("frame_size")
                m_tree.insert("", "end", iid=pno, tags=(tag,), values=(
                    pno, a, b, model["recipe"].get("foam_index", 1),
                    "%d x %d" % tuple(size) if size else "—",
                    str(model.get("created", "—")).replace("T", "  "),
                    status))
            if not m_tree.get_children():
                m_tree.insert("", "end", iid="!none", tags=("empty",),
                              values=("—", "", "No parts taught yet", "", "", "",
                                      "Start with “Teach New Part”"))
            if remembered and m_tree.exists(remembered):
                m_tree.selection_set(remembered)
                m_tree.see(remembered)
            _on_m_select()

        def _calibrate():
            if _open_measure_scale(parent, check):
                _refresh_measure()

        def _m_teach(part_number=None):
            saved = _open_measure_teach(parent, check, part_number)
            if saved:
                _refresh_measure(select=saved)

        def _m_test():
            pno = _m_selection()
            if pno:
                _open_measure_test(parent, check, pno)

        def _m_delete():
            pno = _m_selection()
            if not pno or not messagebox.askyesno(
                    "Delete Measurement",
                    "Delete camera %s's measurement for part “%s”?\n\n"
                    "Camera %s will no longer measure this part on the line."
                    % (number, pno, number),
                    parent=parent):
                return
            check.delete_model(pno)
            _refresh_measure()

        btn_m_teach = _btn(m_toolbar, "Teach New Part", BTN_SUCCESS, icon="box",
                           command=lambda: _m_teach(None), pady=7)
        btn_m_teach.pack(side="left")
        btn_m_reteach = _btn(m_toolbar, "Re-teach", BTN_NEUTRAL, icon="refresh",
                             command=lambda: _m_teach(_m_selection()), pady=7)
        btn_m_reteach.pack(side="left", padx=(8, 0))
        btn_m_test = _btn(m_toolbar, "Run Test", BTN_PRIMARY, icon="play",
                          command=_m_test, pady=7)
        btn_m_test.pack(side="left", padx=(8, 0))
        btn_m_del = _btn(m_toolbar, "Delete", BTN_DANGER, icon="alert",
                         command=_m_delete, pady=7)
        btn_m_del.pack(side="left", padx=(8, 0))
        m_tree.bind("<<TreeviewSelect>>", _on_m_select)
        m_tree.bind("<Double-1>", lambda e: _m_test())
        m_tree.bind("<Delete>", lambda e: _m_delete())

        on_camera_changed[source].append(_refresh_measure)
        return _refresh_measure

    # ══ Optical measurement: the cap (A) and the foam (B) ═════════════════
    def _optical_page(key, source):
        number = source[-1]
        check = optical_check.for_camera(source)
        body = _page(key, "Camera %s measures the cable optically: A, the cap from its tip to "
                          "the foam, and B, the foam's length, each against its limits." % number)

        o_card = _card(body, "Optically Measured Parts",
                       "each part number's cap, inspection area and limits, taught on camera %s"
                       % number, icon="list")
        o_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        op = o_card.body
        o_toolbar = tk.Frame(op, bg=PANEL)
        o_toolbar.pack(fill="x", pady=(0, 10))

        o_wrap = tk.Frame(op, bg=PANEL)
        o_wrap.pack(fill="both", expand=True)
        o_cols = ("part", "a", "b", "side", "size", "taught", "status")
        o_heads = {"part": ("PART NUMBER", 150, "w"), "a": ("A CAP (mm)", 140, "center"),
                   "b": ("B FOAM (mm)", 140, "center"), "side": ("CAP AT", 80, "center"),
                   "size": ("TAUGHT AT", 110, "center"), "taught": ("TAUGHT", 170, "center"),
                   "status": ("STATUS", 150, "w")}
        o_tree = ttk.Treeview(o_wrap, columns=o_cols, show="headings", selectmode="browse")
        o_sb = ttk.Scrollbar(o_wrap, orient="vertical", command=o_tree.yview)
        o_tree.configure(yscrollcommand=o_sb.set)
        o_sb.pack(side="right", fill="y")
        o_tree.pack(fill="both", expand=True)
        for c in o_cols:
            text, width, anchor = o_heads[c]
            o_tree.heading(c, text=text)
            o_tree.column(c, width=width, anchor=anchor, stretch=(c in ("part", "status")))
        o_tree.tag_configure("ready", foreground=TXT)
        o_tree.tag_configure("problem", foreground=WARN)
        o_tree.tag_configure("empty", foreground=TXT_FAINT)

        o_detail = tk.Frame(op, bg=PANEL, height=34)
        o_detail.pack(fill="x", pady=(8, 0))
        o_detail.pack_propagate(False)
        o_detail_lbl = tk.Label(o_detail, text="", bg=PANEL, fg=TXT_FAINT,
                                font=(FONT, 11), anchor="w")
        o_detail_lbl.pack(side="left", fill="x", expand=True)

        rail = _rail(body)

        # ── Right rail: calibration ────────────────────────────────────────
        oc_card = _card(rail, "Calibration", icon="gear")
        oc_card.pack(fill="x", padx=(0, 6))
        oc_value = _kv_row(oc_card.body, "mm per pixel", "—", mono=True)
        oc_size = _kv_row(oc_card.body, "Set at", "—", mono=True)
        oc_note = tk.Label(oc_card.body, text="", bg=PANEL, fg=TXT_FAINT, font=(FONT, 10),
                           wraplength=265, justify="left", anchor="w")
        oc_note.pack(fill="x", pady=(6, 0))
        _btn(oc_card.body, "Calibrate…", BTN_NEUTRAL, icon="gear",
             command=lambda: _o_calibrate()).pack(anchor="w", pady=(8, 0))

        # ── Right rail: how it judges ──────────────────────────────────────
        how_card = _card(rail, "How It Judges", icon="info")
        how_card.pack(fill="x", padx=(0, 6), pady=(12, 0))
        for line in ("Calibrate once: draw a box along the ruler lying beside the cable, at "
                     "the cable's height, and give the length it spans or its marks' spacing.",
                     "Each part has an inspection area around the whole cable, and a box "
                     "drawn tightly around its cap from the tip. The cap is found by its "
                     "shape, so the same cap in another colour is found too.",
                     "A runs from the cap's tip to where the foam starts; B is the foam's "
                     "length.",
                     "OK when A and B are both within their limits. NG: either is out. "
                     "ERROR: the cap or the foam couldn't be found or measured reliably.",
                     "Calibrate again after moving or refocusing the camera, or changing its "
                     "resolution; re-teach a part whose cap design changes."):
            tk.Label(how_card.body, text="•  " + line, bg=PANEL, fg=TXT_DIM,
                     font=(FONT, 10), wraplength=265, justify="left",
                     anchor="w").pack(fill="x", pady=(0, 6))
        tk.Frame(rail, bg=BG, height=12).pack(fill="x")

        def _paint_o_scale(cam):
            scale = check.load_scale()
            if scale is None:
                oc_value.config(text="Not calibrated", fg=WARN)
                oc_size.config(text="—", fg=TXT_FAINT)
                oc_note.config(text="Calibrate before teaching a part.", fg=WARN)
                return
            oc_value.config(text="%.4f" % scale["mm_per_px"], fg=TXT)
            oc_size.config(text="%d x %d" % tuple(scale["frame_size"]), fg=TXT)
            if cam["enabled"] and tuple(scale["frame_size"]) != (cam["width"], cam["height"]):
                oc_note.config(text="Camera %s is now set to %d x %d — calibrate again."
                                    % (number, cam["width"], cam["height"]), fg=WARN)
                return
            when = str(scale.get("created", "")).replace("T", " ")
            if scale.get("method") == "ruler":
                how = "From %d ruler marks %g mm apart" % (scale.get("ticks") or 0,
                                                           scale["value_mm"])
            else:
                how = "From %g mm over %d px" % (scale["value_mm"], scale["length_px"])
            oc_note.config(text="%s, %s." % (how, when), fg=TXT_FAINT)

        def _o_status(model, cam):
            """(status, tag, explanation) for one part's optical measurement."""
            size = tuple(model.get("frame_size") or ())
            scale = check.load_scale()
            if scale is None:
                return ("Not calibrated", "problem",
                        "Camera %s is not calibrated — calibrate it before this part is "
                        "measured on the line." % number)
            if tuple(scale["frame_size"]) != size:
                return ("Calibration differs", "problem",
                        "Taught at %d x %d, but the calibration was made at %d x %d — "
                        "calibrate again at %d x %d, or re-teach."
                        % (size + tuple(scale["frame_size"]) + size))
            if cam["enabled"] and size != (cam["width"], cam["height"]):
                return ("Size differs", "problem",
                        "Taught at %d x %d, but camera %s is set to %d x %d — re-teach it, "
                        "or set camera %s back." % (size[0], size[1], number, cam["width"],
                                                    cam["height"], number))
            return ("Ready", "ready",
                    "Run Test measures camera %s exactly as the test cycle does." % number)

        def _o_selection():
            sel = o_tree.selection()
            return sel[0] if sel and sel[0] != "!none" else None

        def _on_o_select(event=None):
            pno = _o_selection()
            for b in (btn_o_reteach, btn_o_test, btn_o_del):
                _set_btn_enabled(b, pno is not None)
            if pno is None:
                o_detail_lbl.config(text="", fg=TXT_FAINT)
                return
            _, tag, why = _o_status(check.load_model(pno) or {}, _load_cam_cfg(source))
            o_detail_lbl.config(text=why, fg=WARN if tag == "problem" else TXT_FAINT)

        def _refresh_optical(select=None):
            if not alive["page"]:
                return
            cam = _load_cam_cfg(source)
            _paint_o_scale(cam)
            remembered = select or _o_selection()
            o_tree.delete(*o_tree.get_children())
            for pno in check.taught_parts():
                model = check.load_model(pno)
                if model is None:
                    continue
                status, tag, _ = _o_status(model, cam)
                a, b = optical_check.describe(model)
                size = model.get("frame_size")
                o_tree.insert("", "end", iid=pno, tags=(tag,), values=(
                    pno, a, b, model.get("cap_side", "—"),
                    "%d x %d" % tuple(size) if size else "—",
                    str(model.get("created", "—")).replace("T", "  "),
                    status))
            if not o_tree.get_children():
                o_tree.insert("", "end", iid="!none", tags=("empty",),
                              values=("—", "", "No parts taught yet", "", "", "",
                                      "Start with “Teach New Part”"))
            if remembered and o_tree.exists(remembered):
                o_tree.selection_set(remembered)
                o_tree.see(remembered)
            _on_o_select()

        def _o_calibrate():
            if _open_optical_scale(parent, check):
                _refresh_optical()

        def _o_teach(part_number=None):
            saved = _open_optical_teach(parent, check, part_number)
            if saved:
                _refresh_optical(select=saved)

        def _o_test():
            pno = _o_selection()
            if pno:
                _open_optical_test(parent, check, pno)

        def _o_delete():
            pno = _o_selection()
            if not pno or not messagebox.askyesno(
                    "Delete Optical Measurement",
                    "Delete camera %s's optical measurement for part “%s”?\n\n"
                    "Camera %s will no longer measure this part's cap and foam on the line."
                    % (number, pno, number),
                    parent=parent):
                return
            check.delete_model(pno)
            _refresh_optical()

        btn_o_teach = _btn(o_toolbar, "Teach New Part", BTN_SUCCESS, icon="box",
                           command=lambda: _o_teach(None), pady=7)
        btn_o_teach.pack(side="left")
        btn_o_reteach = _btn(o_toolbar, "Re-teach", BTN_NEUTRAL, icon="refresh",
                             command=lambda: _o_teach(_o_selection()), pady=7)
        btn_o_reteach.pack(side="left", padx=(8, 0))
        btn_o_test = _btn(o_toolbar, "Run Test", BTN_PRIMARY, icon="play",
                          command=_o_test, pady=7)
        btn_o_test.pack(side="left", padx=(8, 0))
        btn_o_del = _btn(o_toolbar, "Delete", BTN_DANGER, icon="alert",
                         command=_o_delete, pady=7)
        btn_o_del.pack(side="left", padx=(8, 0))
        o_tree.bind("<<TreeviewSelect>>", _on_o_select)
        o_tree.bind("<Double-1>", lambda e: _o_test())
        o_tree.bind("<Delete>", lambda e: _o_delete())

        on_camera_changed[source].append(_refresh_optical)
        return _refresh_optical

    builders = {"object": _object_page, "stripes": _stripe_page, "measure": _measure_page,
                "optical": _optical_page}
    refreshes = [builders[kind](key, source) for key, source, kind, _ in _TABS]

    # ── Teardown ───────────────────────────────────────────────────────────
    def _on_destroy(event):
        if event.widget is content:
            alive["page"] = False

    content.bind("<Destroy>", _on_destroy)

    _show_tab(shown["tab"])
    for refresh in refreshes:
        refresh()
    for source in ("cam1", "cam2"):
        _refresh_camera(source)


# ═══════════════════════════════════════════════════════════════════════════════
# Teach wizard
# ═══════════════════════════════════════════════════════════════════════════════

MIN_REFS = 3
MAX_REFS = 12


def _dialog(parent, title, width, height):
    """Modal toplevel, centred on the app window, styled like the page.

    A teach, calibrate or test dialog (asked for at least 900 px wide) opens
    nearly as large as the screen, so the picture is as big as it can be and
    every step fits; smaller dialogs keep their size.
    """
    win = tk.Toplevel(parent)
    win.title(title)
    win.configure(bg=BG)
    win.transient(parent.winfo_toplevel())
    win.resizable(True, True)
    root = parent.winfo_toplevel()
    root.update_idletasks()
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    if width >= 900:
        width = max(width, int(sw * 0.94))
        height = max(height, int(sh * 0.88))
    # Never larger than the screen, or the footer buttons fall off it.
    width = min(width, sw - 40)
    height = min(height, sh - 80)
    if width >= 900:
        x, y = (sw - width) // 2, max((sh - 40 - height) // 2, 0)
    else:
        x = root.winfo_rootx() + (root.winfo_width() - width) // 2
        y = root.winfo_rooty() + (root.winfo_height() - height) // 3
    win.geometry("%dx%d+%d+%d" % (width, height, max(x, 0), max(y, 0)))
    win.grab_set()
    return win


def _dialog_header(win, title, subtitle):
    bar = tk.Frame(win, bg=ui.NAVY)
    bar.pack(fill="x")
    inner = tk.Frame(bar, bg=ui.NAVY)
    inner.pack(fill="x", padx=18, pady=10)
    tk.Label(inner, text=title, bg=ui.NAVY, fg=ui.TEXT_ON_DARK,
             font=(FONT, 15, "bold")).pack(anchor="w")
    tk.Label(inner, text=subtitle, bg=ui.NAVY, fg=ui.ACCENT_SOFT,
             font=(FONT, 11)).pack(anchor="w")
    return bar


def _dialog_footer(win):
    """The strip of action buttons along the foot of a dialog. Returns its body.

    Packed from the bottom before the body, so it keeps its height however much
    the body asks for.
    """
    foot = tk.Frame(win, bg=PANEL)
    foot.pack(side="bottom", fill="x")
    tk.Frame(win, bg=LINE, height=1).pack(side="bottom", fill="x")
    foot_in = tk.Frame(foot, bg=PANEL)
    foot_in.pack(fill="x", padx=18, pady=12)
    return foot_in


class _Checklist(tk.Frame):
    """What a dialog still needs before it can be saved, along its footer.

    Set like the label it replaces, with config(text=...): the items are
    written "✓ name" when done and "○ name" when not. Shown as "2 of 5 done"
    and a chip for each item, green with a tick once it is done.
    """

    _ITEM = re.compile(r"([✓○])\s+(.+?)(?=\s+[✓○]\s|\s*$)")

    def __init__(self, parent):
        super().__init__(parent, bg=PANEL)
        self._text = None
        self._count = tk.Label(self, text="", bg=PANEL, fg=TXT, font=(FONT, 11, "bold"))
        self._count.pack(side="left", padx=(0, 10))
        self._chips = tk.Frame(self, bg=PANEL)
        self._chips.pack(side="left")

    def configure(self, cnf=None, **kw):
        text = kw.pop("text", None)
        if cnf or kw:
            super().configure(cnf, **kw)
        if text is not None and text != self._text:
            self._text = text
            self._paint([(mark == "✓", name.strip()) for mark, name in self._ITEM.findall(text)])

    config = configure

    def _paint(self, items):
        for w_ in self._chips.winfo_children():
            w_.destroy()
        done = sum(ok for ok, _ in items)
        self._count.config(text="%d of %d done" % (done, len(items)) if items else "",
                           fg=OK_GREEN if items and done == len(items) else TXT)
        for ok, name in items:
            tk.Label(self._chips, text=("✓ " if ok else "") + name,
                     bg=ui.SUCCESS_SOFT if ok else ui.SUBTLE,
                     fg=OK_GREEN if ok else TXT_DIM,
                     font=(FONT, 10, "bold" if ok else "normal"),
                     padx=8, pady=3).pack(side="left", padx=(0, 6))


def _checklist(parent):
    return _Checklist(parent)


class _Badge(tk.Label):
    """A step's number. The dialogs colour it green once the step is done;
    the rail then shows a tick for it and marks the first step not yet done
    as the one to do next (see _paint_steps)."""

    def __init__(self, parent, number, rail):
        super().__init__(parent, text=str(number), bg=ui.SUBTLE, fg=TXT,
                         font=(FONT, 12, "bold"), width=3, pady=2)
        self.number = number
        self.rail = rail
        self.done = False

    def configure(self, cnf=None, **kw):
        if "bg" in kw:
            self.done = kw.pop("bg") == OK_GREEN
            kw.pop("fg", None)
            if cnf or kw:
                super().configure(cnf, **kw)
            _paint_steps(self.rail)
            return None
        return super().configure(cnf, **kw)

    config = configure


def _paint_steps(rail):
    """Done steps ticked, the first step not done highlighted, the rest dim."""
    current = next((s for s in rail._steps if not s["badge"].done), None)
    for s in rail._steps:
        badge = s["badge"]
        if badge.done:
            look = (OK_GREEN, ui.TEXT_ON_DARK, "✓", TXT, BG)
        elif s is current:
            look = (ui.ACCENT_FILL, ui.TEXT_ON_ACCENT, str(badge.number), ACCENT, ui.ACCENT_FILL)
        else:
            look = (ui.SUBTLE, TXT_DIM, str(badge.number), TXT_DIM, BG)
        fill, ink, text, title_ink, bar = look
        tk.Label.configure(badge, bg=fill, fg=ink, text=text)
        s["title"].config(fg=title_ink)
        s["bar"].config(bg=bar)


def _step(parent, number, title):
    """Numbered step block in the wizard rail. Returns its body frame and badge.

    A bar down its left side marks the step to do next.
    """
    wrap = tk.Frame(parent, bg=BG)
    wrap.pack(fill="x", pady=(0, 14))
    bar = tk.Frame(wrap, bg=BG, width=4)
    bar.pack(side="left", fill="y", padx=(0, 8))
    inner = tk.Frame(wrap, bg=BG)
    inner.pack(side="left", fill="x", expand=True)
    head = tk.Frame(inner, bg=BG)
    head.pack(fill="x")
    badge = _Badge(head, number, parent)
    badge.pack(side="left")
    name = tk.Label(head, text=title, bg=BG, fg=TXT, font=(FONT, 13, "bold"))
    name.pack(side="left", padx=(10, 0))
    body = tk.Frame(inner, bg=BG)
    body.pack(fill="x", padx=(38, 0), pady=(6, 0))
    wrap.badge = badge
    if not hasattr(parent, "_steps"):
        parent._steps = []
    parent._steps.append({"badge": badge, "title": name, "bar": bar})
    _paint_steps(parent)
    return body, badge


def _open_teach_wizard(parent, ctrl, part_number=None):
    """Teach or re-teach one part on ctrl's camera. Returns the saved part number, or None."""
    if not _cv2_ok or not _pil_ok:
        messagebox.showerror("Vision", "OpenCV and Pillow are required to teach a part.",
                             parent=parent)
        return None

    from vision_engine import camera

    cam = _load_cam_cfg(ctrl.source)
    existing_parts = set(ctrl.get_mapped_parts())
    reteach = part_number is not None
    # Re-teaching keeps whatever threshold the part was tuned to; only a brand
    # new part inherits the page default.
    info = ctrl.model_info(part_number) if reteach else None
    threshold = (info or {}).get("threshold", ctrl.default_threshold)

    win = _dialog(parent, "Teach Part", 1120, 720)
    _dialog_header(
        win,
        "Re-teach “%s”" % part_number if reteach else "Teach New Part",
        "Capture the good part a few times, then box it on every reference.")

    alive = {"v": True}
    refs = []                       # [{"img", "shown", "label", "thumb", "roi"}]
    sel = {"i": None}
    live = {"on": False}
    stream = {"s": None}
    ref_size = {"wh": None}

    # ── Footer: checklist + actions ────────────────────────────────────────
    # Packed before the body: the packer serves slaves in packing order, so a
    # body packed first claims the height it wants and leaves the footer with
    # the remainder — which collapsed these buttons to a sliver as soon as the
    # reference strip grew. Claiming the footer's space up front keeps them
    # whole no matter how many references are loaded.
    foot_in = _dialog_footer(win)

    checklist = _checklist(foot_in)
    checklist.pack(side="left")

    btn_save = _btn(foot_in, "Save Dataset", BTN_SUCCESS, font_size=12, pady=8,
                    icon="check")
    btn_save.pack(side="right")
    btn_cancel = _btn(foot_in, "Cancel", BTN_NEUTRAL, font_size=12, pady=8)
    btn_cancel.pack(side="right", padx=(0, 8))

    body = tk.Frame(win, bg=BG)
    body.pack(fill="both", expand=True, padx=14, pady=12)
    body.columnconfigure(0, weight=1)
    body.rowconfigure(0, weight=1)

    # ── Left: image view + view toolbar ────────────────────────────────────
    left = tk.Frame(body, bg=BG)
    left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
    left.rowconfigure(0, weight=1)
    left.columnconfigure(0, weight=1)

    view_wrap = tk.Frame(left, bg=LINE)
    view_wrap.grid(row=0, column=0, sticky="nsew")
    view = RoiView(view_wrap, on_change=lambda r, final: _roi_changed(r, final),
                   enhanced=True)
    view.pack(fill="both", expand=True, padx=1, pady=1)

    view_bar = tk.Frame(left, bg=BG)
    view_bar.grid(row=1, column=0, sticky="ew", pady=(8, 0))
    frame_lbl = tk.Label(view_bar, text="", bg=BG, fg=TXT_DIM, font=(MONO, 11))
    frame_lbl.pack(side="right")
    btn_live = _btn(view_bar, "Live View", BTN_NEUTRAL, icon="play")
    btn_capture = _btn(view_bar, "Capture Frame", BTN_SUCCESS, icon="camera")
    btn_import = _btn(view_bar, "Import Files…", BTN_NEUTRAL, icon="document")

    # ── Right: steps ───────────────────────────────────────────────────────
    # Scrollable: at a full dozen references the thumbnail and crop strips are
    # taller than the window, and the crops are the one place an operator can
    # see that a box missed the part — they have to stay reachable.
    # 356 = the 34px step indent + a 4-wide thumbnail strip (304px) + the
    # scrollbar, so the fourth column isn't sliced off.
    rail_wrap = tk.Frame(body, bg=BG, width=356)
    rail_wrap.grid(row=0, column=1, sticky="ns")
    rail_wrap.pack_propagate(False)

    rail_canvas = tk.Canvas(rail_wrap, bg=BG, highlightthickness=0, bd=0)
    rail_sb = ttk.Scrollbar(rail_wrap, orient="vertical", command=rail_canvas.yview)
    rail_canvas.configure(yscrollcommand=rail_sb.set)
    rail_sb.pack(side="right", fill="y")
    rail_canvas.pack(side="left", fill="both", expand=True)

    rail = tk.Frame(rail_canvas, bg=BG)
    rail_window = rail_canvas.create_window((0, 0), window=rail, anchor="nw")

    def _rail_resized(_event=None):
        rail_canvas.configure(scrollregion=rail_canvas.bbox("all"))
        rail_canvas.itemconfigure(rail_window, width=rail_canvas.winfo_width())

    rail.bind("<Configure>", _rail_resized)
    rail_canvas.bind("<Configure>", _rail_resized)

    def _rail_wheel(event):
        try:
            rail_canvas.yview_scroll(-1 * (event.delta // 120), "units")
        except Exception:
            pass

    # Bound while the pointer is over the rail rather than globally, so the
    # wheel keeps working normally everywhere else.
    rail_canvas.bind("<Enter>", lambda e: rail_canvas.bind_all("<MouseWheel>", _rail_wheel))
    rail_canvas.bind("<Leave>", lambda e: rail_canvas.unbind_all("<MouseWheel>"))

    s1, b1 = _step(rail, 1, "Part number")
    master_parts = _fetch_master_parts()
    ent_pno = _PnoField(s1, master_parts)
    ent_pno.pack(fill="x", ipady=5)
    pno_note = tk.Label(s1, text="", bg=BG, fg=TXT_FAINT, font=(FONT, 10),
                        anchor="w", wraplength=270, justify="left")
    pno_note.pack(fill="x", pady=(4, 0))
    if master_parts is None:
        tk.Label(s1, text="Could not reach the model master — a typed value won't "
                          "be checked against it.",
                 bg=BG, fg=WARN, font=(FONT, 10), wraplength=270,
                 justify="left", anchor="w").pack(fill="x", pady=(2, 0))
    if reteach:
        ent_pno.set(part_number)
        ent_pno.lock()
        pno_note.config(text="Saving replaces the existing dataset for this part.",
                        fg=WARN)
    else:
        ent_pno.focus_set()

    s2, b2 = _step(rail, 2, "Reference images")
    tk.Label(s2, text="Capture the same good part %d+ times — vary position and "
                      "lighting slightly, the way the line will." % MIN_REFS,
             bg=BG, fg=TXT_FAINT, font=(FONT, 10), wraplength=270,
             justify="left", anchor="w").pack(fill="x", pady=(0, 8))
    refs_count = tk.Label(s2, text="", bg=BG, fg=TXT_DIM, font=(FONT, 11, "bold"),
                          anchor="w")
    refs_count.pack(fill="x")
    thumbs = tk.Frame(s2, bg=BG)
    thumbs.pack(fill="x", pady=(6, 0))

    s3, b3 = _step(rail, 3, "Target box")
    tk.Label(s3, text="Box the part on every reference. The box carries over to the "
                      "next image — click to drop it on the part there.",
             bg=BG, fg=TXT_FAINT, font=(FONT, 10), wraplength=270,
             justify="left", anchor="w").pack(fill="x", pady=(0, 8))
    roi_row = tk.Frame(s3, bg=BG)
    roi_row.pack(fill="x")
    roi_lbl = tk.Label(roi_row, text="Not drawn", bg=BG, fg=WARN,
                       font=(MONO, 12, "bold"), anchor="w")
    roi_lbl.pack(side="left")
    btn_clear_roi = _btn(roi_row, "Clear", BTN_NEUTRAL, pady=3, font_size=10,
                         command=lambda: view.clear_roi())
    btn_clear_roi.pack(side="right")

    lock_var = tk.BooleanVar(value=True)
    ttk.Checkbutton(s3, text="Same size on every reference", variable=lock_var,
                    command=lambda: _apply_lock()).pack(fill="x", pady=(8, 0))
    tk.Label(s3, text="Matching is not scale-invariant, so crops of different sizes "
                      "are not directly comparable. Unlock only if the part changes "
                      "size between references.",
             bg=BG, fg=TXT_FAINT, font=(FONT, 10), wraplength=270,
             justify="left", anchor="w").pack(fill="x", pady=(2, 0))

    tk.Label(s3, text="TEMPLATES", bg=BG, fg=TXT_DIM,
             font=(FONT, 10, "bold"), anchor="w").pack(fill="x", pady=(10, 2))
    tk.Label(s3, text="The actual pixels each reference contributes — a crop showing "
                      "background means that box missed the part.",
             bg=BG, fg=TXT_FAINT, font=(FONT, 10), wraplength=270,
             justify="left", anchor="w").pack(fill="x", pady=(0, 6))
    crops = tk.Frame(s3, bg=BG)
    crops.pack(fill="x")

    result = {"saved": None}

    # ── Behaviour ──────────────────────────────────────────────────────────

    def _boxed():
        return [r for r in refs if r["roi"]]

    def _gates():
        pno = ent_pno.get().strip()
        return {
            "Part number": bool(pno),
            "%d+ references" % MIN_REFS: len(refs) >= MIN_REFS,
            "Box on every reference": bool(refs) and len(_boxed()) == len(refs),
        }

    def _refresh_gates(*_a):
        gates = _gates()
        checklist.config(text="   ".join(
            ("✓ " if ok else "○ ") + name for name, ok in gates.items()))
        _set_btn_enabled(btn_save, all(gates.values()))

        for badge, ok in zip((b1, b2, b3), gates.values()):
            badge.config(bg=OK_GREEN if ok else ui.SUBTLE,
                         fg=ui.TEXT_ON_DARK if ok else TXT)

        n = len(refs)
        refs_count.config(
            text="%d captured%s" % (n, "" if n >= MIN_REFS
                                    else "  ·  %d more needed" % (MIN_REFS - n)),
            fg=OK_GREEN if n >= MIN_REFS else WARN)

        if not reteach:
            pno = ent_pno.get().strip()
            if pno and pno in existing_parts:
                pno_note.config(text="“%s” is already taught — saving replaces it."
                                     % pno, fg=WARN)
            else:
                pno_note.config(text="", fg=TXT_FAINT)

    def _apply_lock():
        """Pin the box size to the first box drawn, unless the operator opts out."""
        first = next((r["roi"] for r in refs if r["roi"]), None)
        if lock_var.get() and first:
            view.lock_size((first["width"], first["height"]))
        else:
            view.lock_size(None)

    def _roi_changed(roi, final=True):
        i = sel["i"]
        if i is not None and 0 <= i < len(refs):
            refs[i]["roi"] = roi
        if roi:
            roi_lbl.config(text="%d × %d px" % (roi["width"], roi["height"]),
                           fg=OK_GREEN)
        else:
            roi_lbl.config(text="Not drawn", fg=WARN)
        _set_btn_enabled(btn_clear_roi, roi is not None)
        if not final:
            return          # mid-drag: the readout is live, the strips are not
        _apply_lock()
        _paint_thumbs()
        _paint_crops()
        _refresh_gates()

    def _set_live(on):
        live["on"] = on and stream["s"] is not None
        if live["on"]:
            sel["i"] = None
            view.set_roi(None, notify=False)
            view.set_editable(False)
            view.set_hint("Live view — capture a frame to draw the target box")
            frame_lbl.config(text="LIVE  ·  camera %d" % cam["index"])
        else:
            view.set_editable(True)
            view.set_hint("Drag to box the part")
        _paint_buttons()

    def _show_ref(i):
        if not (0 <= i < len(refs)):
            return
        live["on"] = False
        sel["i"] = i
        # Seed from the nearest reference that already has a box, in either
        # direction, so the operator nudges an existing box onto the part instead
        # of redrawing it — whatever order they work through the images in.
        if refs[i]["roi"] is None:
            near = min((j for j in range(len(refs)) if refs[j]["roi"]),
                       key=lambda j: abs(j - i), default=None)
            if near is not None:
                refs[i]["roi"] = dict(refs[near]["roi"])
        view.set_image(refs[i]["img"])
        _apply_lock()
        view.set_roi(refs[i]["roi"], notify=False)
        view.set_editable(True)
        view.set_hint("Click to place the box on the part"
                      if view._locked_size else "Drag to box the part")
        frame_lbl.config(text="REFERENCE %d of %d  ·  %s"
                              % (i + 1, len(refs), refs[i]["label"]))
        _roi_changed(refs[i]["roi"])
        _paint_thumbs()
        _paint_buttons()

    def _paint_buttons():
        has_cam = stream["s"] is not None
        btn_live.pack_forget(); btn_capture.pack_forget(); btn_import.pack_forget()
        if has_cam:
            btn_capture.pack(side="left")
            btn_live.pack(side="left", padx=(8, 0))
            _set_btn_enabled(btn_live, not live["on"])
            btn_import.pack(side="left", padx=(8, 0))
        else:
            btn_import.pack(side="left")

    def _paint_thumbs():
        for w in thumbs.winfo_children():
            w.destroy()
        for i, ref in enumerate(refs):
            r, c = divmod(i, 4)
            selected = (i == sel["i"])
            # An unboxed reference is the one thing that blocks saving, so it is
            # marked on the strip rather than only in the checklist.
            edge = OK_GREEN if selected else (LINE if ref["roi"] else ui.WARNING)
            cell = tk.Frame(thumbs, bg=edge, cursor="hand2")
            cell.grid(row=r, column=c, padx=(0, 6), pady=(0, 6))
            holder = tk.Frame(cell, bg=VIEW_BG)
            holder.pack(padx=2, pady=2)
            lbl = tk.Label(holder, image=ref["thumb"], bd=0, bg=VIEW_BG, cursor="hand2")
            lbl.pack()
            for w in (cell, holder, lbl):
                w.bind("<Button-1>", lambda e, i=i: _show_ref(i))
            x = tk.Label(cell, text="✕", bg=edge, fg=ui.readable_on(edge),
                         font=(FONT, 9, "bold"), cursor="hand2")
            x.place(relx=1.0, rely=0.0, anchor="ne")
            x.bind("<Button-1>", lambda e, i=i: _remove_ref(i))

    def _crop(ref):
        r = ref["roi"]
        if not r:
            return None
        return ref["shown"][r["y"]:r["y"] + r["height"], r["x"]:r["x"] + r["width"]]

    def _paint_crops():
        for w in crops.winfo_children():
            w.destroy()
        drawn = 0
        for i, ref in enumerate(refs):
            patch = _crop(ref)
            if patch is None or patch.size == 0:
                continue
            r, c = divmod(drawn, 4)
            drawn += 1
            cell = tk.Frame(crops, bg=OK_GREEN if i == sel["i"] else LINE,
                            cursor="hand2")
            cell.grid(row=r, column=c, padx=(0, 6), pady=(0, 6))
            holder = tk.Frame(cell, bg=VIEW_BG, width=66, height=50)
            holder.pack_propagate(False)
            holder.pack(padx=2, pady=2)
            photo, _ = _to_photo(patch, 62, 46)
            ref["crop_photo"] = photo          # keep a reference alive
            lbl = tk.Label(holder, image=photo, bd=0, bg=VIEW_BG, cursor="hand2")
            lbl.pack(expand=True)
            for w in (cell, holder, lbl):
                w.bind("<Button-1>", lambda e, i=i: _show_ref(i))

    def _add_ref(img, label):
        if len(refs) >= MAX_REFS:
            messagebox.showinfo("References",
                                "%d reference images is the maximum." % MAX_REFS,
                                parent=win)
            return False
        h, w = img.shape[:2]
        if ref_size["wh"] is None:
            ref_size["wh"] = (w, h)
        elif (w, h) != ref_size["wh"]:
            return False
        # Shown as the template will be cut from it
        shown = enhance(img)
        thumb, _ = _to_photo(shown, 66, 50)
        refs.append({"img": img, "shown": shown, "label": label, "thumb": thumb,
                     "roi": None})
        return True

    def _remove_ref(i):
        if not (0 <= i < len(refs)):
            return
        refs.pop(i)
        if not refs:
            ref_size["wh"] = None
            view.lock_size(None)
            view.set_image(None)
            view.set_placeholder("No reference images yet")
            sel["i"] = None
            _set_live(stream["s"] is not None)
            _roi_changed(None)
        else:
            _show_ref(min(i, len(refs) - 1))
        _paint_thumbs()
        _paint_crops()
        _refresh_gates()

    def _capture():
        s = stream["s"]
        if s is None:
            return
        frame = s.latest() if live["on"] else s.read(timeout=3.0)
        if frame is None:
            messagebox.showwarning("Capture", "No frame from the camera yet.",
                                   parent=win)
            return
        if not _add_ref(frame.copy(), "live"):
            messagebox.showwarning(
                "Capture",
                "The camera changed resolution mid-session.\n\n"
                "Remove the existing references and start again.", parent=win)
            return
        _show_ref(len(refs) - 1)
        _refresh_gates()

    def _import():
        paths = filedialog.askopenfilenames(
            parent=win, title="Select Reference Images",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")])
        if not paths:
            return
        skipped = []
        for p in paths:
            img = _read_image(p)
            if img is None:
                skipped.append((os.path.basename(p), "unreadable"))
                continue
            if not _add_ref(img, os.path.basename(p)):
                skipped.append((os.path.basename(p),
                                "%d×%d" % (img.shape[1], img.shape[0])))
        if refs:
            # Land on the first reference still needing a box, so the operator
            # works forward through them rather than starting at the end.
            _show_ref(next((i for i, r in enumerate(refs) if not r["roi"]), 0))
        _refresh_gates()
        if skipped:
            need = "%d×%d" % ref_size["wh"] if ref_size["wh"] else "the camera resolution"
            messagebox.showwarning(
                "Some files skipped",
                "Every reference must be %s so one template fits every frame:\n\n%s"
                % (need, "\n".join("  •  %s  (%s)" % s for s in skipped)),
                parent=win)

    btn_capture.configure(command=_capture)
    btn_import.configure(command=_import)
    btn_live.configure(command=lambda: _set_live(True))

    def _odd_crops():
        """Indices of crops that don't look like the others.

        A box left behind on background still produces a valid template, and
        max-of-N scoring means one background template is enough to pass an empty
        fixture. Correlating every crop against the first one catches that before
        it reaches the line.
        """
        patches = [_crop(r) for r in refs]
        if any(p is None or p.size == 0 for p in patches):
            return []
        grays = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) if len(p.shape) == 3 else p
                 for p in patches]
        h, w = grays[0].shape[:2]
        odd = []
        for i, g in enumerate(grays[1:], start=1):
            probe = cv2.resize(g, (w, h)) if g.shape[:2] != (h, w) else g
            score = cv2.matchTemplate(grays[0], probe, cv2.TM_CCOEFF_NORMED)[0][0]
            if score < 0.35:
                odd.append((i, score))
        return odd

    def _save():
        pno = ent_pno.get().strip()
        rois = [r["roi"] for r in refs]
        if not (pno and len(refs) >= MIN_REFS and all(rois)):
            return
        if any(r["width"] < RoiView.MIN_ROI or r["height"] < RoiView.MIN_ROI
               for r in rois):
            messagebox.showerror("Target Box",
                                 "One of the boxes is too small to match reliably.",
                                 parent=win)
            return

        odd = _odd_crops()
        if odd:
            listing = "\n".join("  •  Reference %d  (similarity %.2f)" % (i + 1, s)
                                for i, s in odd)
            if not messagebox.askyesno(
                    "Check the Boxes",
                    "These crops do not resemble the first one:\n\n%s\n\n"
                    "That usually means the box missed the part on those images. "
                    "A template of plain background will match the empty fixture "
                    "and pass it.\n\nSave anyway?" % listing, parent=win):
                return

        if not reteach and pno in existing_parts and not messagebox.askyesno(
                "Replace Dataset",
                "“%s” already has a vision dataset.\n\nReplace it?" % pno, parent=win):
            return
        cw, ch = cam["width"], cam["height"]
        rw, rh = ref_size["wh"]
        if cam["enabled"] and cam["index"] >= 0 and (rw, rh) != (cw, ch):
            if not messagebox.askyesno(
                    "Resolution Mismatch",
                    "References are %d×%d but the camera is configured for %d×%d.\n\n"
                    "Inspection will fail if the template does not fit a live frame.\n\n"
                    "Save anyway?" % (rw, rh, cw, ch), parent=win):
                return
        try:
            ctrl.build_and_save_model(
                part_number=pno, images=[r["img"] for r in refs],
                roi=rois, match_threshold=float(threshold))
        except Exception as e:
            messagebox.showerror("Save Failed", str(e), parent=win)
            return
        result["saved"] = pno
        _close()

    btn_save.configure(command=_save)

    def _close():
        alive["v"] = False
        if stream["s"] is not None:
            try:
                stream["s"].release()
            except Exception:
                pass
            stream["s"] = None
        try:
            # Closing with the pointer over the rail would otherwise leave the
            # wheel bound to a destroyed canvas.
            rail_canvas.unbind_all("<MouseWheel>")
        except Exception:
            pass
        try:
            win.grab_release()
        except Exception:
            pass
        win.destroy()

    btn_cancel.configure(command=_close)
    win.protocol("WM_DELETE_WINDOW", _close)
    win.bind("<Escape>", lambda e: _close())
    ent_pno.bind("<KeyRelease>", _refresh_gates)

    # ── Camera bring-up ────────────────────────────────────────────────────
    if cam["enabled"] and cam["index"] >= 0:
        stream["s"] = camera.acquire(cam["index"], cam["width"], cam["height"])
        view.set_placeholder("Starting camera %d…" % cam["index"])
        _set_live(True)
    else:
        view.set_placeholder("No camera configured\n\n"
                             "Import reference images, or set a camera up first.")
        _set_live(False)

    def _tick():
        if not alive["v"]:
            return
        s = stream["s"]
        if live["on"] and s is not None:
            frame = s.latest()
            if frame is not None:
                view.set_image(frame)
            elif not s.is_alive():
                live["on"] = False
                view.set_image(None)
                view.set_placeholder("Camera %d stopped responding" % cam["index"])
                frame_lbl.config(text="CAMERA UNAVAILABLE")
        try:
            win.after(60, _tick)
        except Exception:
            pass

    _paint_buttons()
    _roi_changed(None)
    _paint_crops()
    _refresh_gates()
    _tick()

    parent.wait_window(win)
    return result["saved"]


# ═══════════════════════════════════════════════════════════════════════════════
# Inspection test
# ═══════════════════════════════════════════════════════════════════════════════

_VERDICT_INK = {"OK": OK_GREEN, "NG": NG_RED, "ERROR": WARN}
_VERDICT_FILL = {"OK": ui.SUCCESS_SOFT, "NG": ui.DANGER_SOFT, "ERROR": ui.ROW_BAND}


def _draw_score_meter(canvas, score, threshold, verdict_color):
    """Horizontal 0–1 correlation bar with the threshold marked on it."""
    canvas.delete("all")
    w = max(canvas.winfo_width(), 1)
    h = canvas.winfo_height()
    top, bot = 8, h - 16

    canvas.create_rectangle(0, top, w, bot, fill=ui.SUBTLE, outline=LINE)
    if score is not None and score > 0:
        canvas.create_rectangle(0, top, w * min(max(score, 0.0), 1.0), bot,
                                fill=verdict_color, outline="")
    tx = w * min(max(threshold, 0.0), 1.0)
    canvas.create_line(tx, top - 4, tx, bot + 4, fill=TXT, width=2)
    canvas.create_text(tx, h - 5, text="threshold %.2f" % threshold,
                       fill=TXT_DIM, font=(MONO, 9),
                       anchor="e" if tx > w * 0.6 else "w")
    canvas.create_text(2, h - 5, text="0.0", fill=TXT_FAINT,
                       font=(MONO, 9), anchor="w")


def _open_test_dialog(parent, ctrl, part_number, on_changed=None):
    """Run the production inspect() path against the live camera, or a still image."""
    win = _dialog(parent, "Inspection Test", 900, 660)
    _dialog_header(win, "Inspection Test — %s" % part_number,
                   "Runs the same match path the test cycle uses — against the "
                   "live camera, or a still image you supply.")

    foot_in = _dialog_footer(win)

    verdict = tk.Frame(win, bg=ui.SUBTLE, height=54)
    verdict.pack(fill="x")
    verdict.pack_propagate(False)
    verdict_lbl = tk.Label(verdict, text="RUNNING…", bg=ui.SUBTLE, fg=TXT_DIM,
                           font=(FONT, 22, "bold"))
    verdict_lbl.pack(side="left", padx=18)
    verdict_note = tk.Label(verdict, text="", bg=ui.SUBTLE, fg=TXT_DIM,
                            font=(FONT, 11), anchor="e", justify="right")
    verdict_note.pack(side="right", padx=18)

    body = tk.Frame(win, bg=BG)
    body.pack(fill="both", expand=True, padx=14, pady=12)
    body.columnconfigure(0, weight=1)
    body.rowconfigure(0, weight=1)

    view_wrap = tk.Frame(body, bg=LINE)
    view_wrap.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
    view = RoiView(view_wrap, editable=False)
    view.pack(fill="both", expand=True, padx=1, pady=1)
    view.set_placeholder("Capturing…")

    rail = tk.Frame(body, bg=BG, width=260)
    rail.grid(row=0, column=1, sticky="ns")
    rail.pack_propagate(False)

    metrics = _card(rail, "Result", icon="chart")
    metrics.pack(fill="x")
    mb = metrics.body
    m_source = _kv_row(mb, "Source", "Live camera", mono=False)
    m_score = _kv_row(mb, "Score", "—", mono=True)
    m_thresh = _kv_row(mb, "Threshold", "—", mono=True)
    m_time = _kv_row(mb, "Time", "—", mono=True)
    m_refs = _kv_row(mb, "References", "—", mono=True)
    m_tmpl = _kv_row(mb, "Template", "—", mono=True)

    meter = tk.Canvas(mb, bg=PANEL, height=34, highlightthickness=0, bd=0)
    meter.pack(fill="x", pady=(10, 0))

    hint = tk.Label(rail, text="", bg=BG, fg=TXT_DIM, font=(FONT, 10),
                    wraplength=240, justify="left", anchor="w")
    hint.pack(fill="x", pady=(12, 0))

    btn_close = _btn(foot_in, "Close", BTN_NEUTRAL, font_size=12, pady=8)
    btn_close.pack(side="right")
    btn_rerun = _btn(foot_in, "Run Again", BTN_PRIMARY, font_size=12, pady=8,
                     icon="refresh")
    btn_rerun.pack(side="right", padx=(0, 8))
    btn_source = _btn(foot_in, "Test Image…", BTN_NEUTRAL, font_size=12, pady=8,
                      icon="document")
    btn_source.pack(side="right", padx=(0, 8))
    btn_tune = _btn(foot_in, "Adjust Threshold…", BTN_NEUTRAL, font_size=12, pady=8,
                    icon="ruler")
    btn_tune.pack(side="left")

    alive = {"v": True}
    last = {"result": None}
    source = {"kind": "camera", "image": None, "label": None}
    busy = {"v": False}
    # A run asked for while one is still judging: done straight after it,
    # so switching the source mid-run is not silently dropped.
    pending = {"v": False}
    meter_thr = {"v": 0.0}

    def _paint_verdict(fill):
        verdict.config(bg=fill)
        for w_ in (verdict_lbl, verdict_note):
            w_.config(bg=fill)

    def _run():
        """Judge in the background: a cold camera takes a second or more to settle,
        and the dialog must keep painting while it does."""
        if not alive["v"]:
            return
        if busy["v"]:
            pending["v"] = True
            return
        busy["v"] = True
        verdict_lbl.config(text="RUNNING…", fg=TXT_DIM)
        verdict_note.config(text="")
        _paint_verdict(ui.SUBTLE)
        _set_btn_enabled(btn_rerun, False)

        ctrl.reload_config()
        frame = source["image"] if source["kind"] == "image" else None
        out = {}

        def _work():
            try:
                out["result"] = ctrl.inspect(part_number, frame=frame)
            except Exception as e:
                out["error"] = e

        worker = threading.Thread(target=_work, daemon=True)
        worker.start()

        def _wait():
            if not alive["v"]:
                return
            if worker.is_alive():
                win.after(80, _wait)
                return
            busy["v"] = False
            if pending["v"]:
                pending["v"] = False
                _run()
                return
            if "error" in out:
                _set_btn_enabled(btn_rerun, True)
                verdict_lbl.config(text="ERROR", fg=WARN)
                verdict_note.config(text=str(out["error"]), fg=WARN)
                _paint_verdict(ui.ROW_BAND)
                return
            _show(out["result"])

        _wait()

    def _show(result):
        last["result"] = result
        color = _VERDICT_INK.get(result.judgement, TXT_DIM)
        _paint_verdict(_VERDICT_FILL.get(result.judgement, ui.SUBTLE))
        # A good part reads PASS, as on the test console
        verdict_lbl.config(text="PASS" if result.judgement == "OK" else result.judgement,
                           fg=color)
        verdict_note.config(text=result.error or "Part found", fg=color)

        info = ctrl.model_info(part_number) or {}
        m_source.config(text="Live camera" if source["kind"] == "camera" else source["label"])
        m_score.config(text="%.4f" % result.match_score if result.match_score > 0 else "—",
                       fg=color)
        m_thresh.config(text="%.2f" % result.threshold if result.threshold else
                        "%.2f" % info.get("threshold", 0.0), fg=TXT)
        m_time.config(text="%d ms" % result.processing_time_ms, fg=TXT)
        m_refs.config(text=str(info.get("references", "—")), fg=TXT)
        tw, th = info.get("template_size", (0, 0))
        m_tmpl.config(text="%d x %d" % (tw, th) if tw else "—", fg=TXT)

        if result.frame is not None:
            view.set_image(result.frame)
            view.set_accent(color)
            if result.match_box:
                x, y, bw, bh = result.match_box
                view.set_roi({"x": x, "y": y, "width": bw, "height": bh}, notify=False)
            view.set_hint("Best match found in this " +
                          ("image" if source["kind"] == "image" else "frame"))
        else:
            view.set_image(None)
            view.set_placeholder(result.error or "No frame captured")

        thr = result.threshold or info.get("threshold", 0.0)
        meter_thr["v"] = thr
        _draw_score_meter(meter, result.match_score, thr, color)

        if result.judgement == "NG":
            hint.config(
                text="The best match scored %.2f against a %.2f threshold. If the part "
                     "is genuinely present and correct, either re-teach it with more "
                     "reference images or lower this part's threshold."
                     % (result.match_score, thr), fg=WARN)
        elif result.judgement == "ERROR":
            hint.config(text="Nothing was judged — fix the error above and run again.",
                        fg=WARN)
        else:
            hint.config(text="Headroom above threshold: %+.2f."
                             % (result.match_score - thr), fg=TXT_DIM)
        _set_btn_enabled(btn_rerun, True)
        _set_btn_enabled(btn_tune, bool(info))

    def _pick_image():
        if source["kind"] == "image":
            # Already testing an image — the button toggles back to the camera.
            source["kind"], source["image"], source["label"] = "camera", None, None
            btn_source.configure(text="Test Image…")
            _run()
            return

        path = filedialog.askopenfilename(
            parent=win, title="Select Test Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")])
        if not path:
            return
        img = _read_image(path)
        if img is None:
            messagebox.showerror("Test Image", "Could not read that image file.", parent=win)
            return
        source["kind"] = "image"
        source["image"] = img
        source["label"] = os.path.basename(path)
        btn_source.configure(text="Use Live Camera")
        _run()

    def _tune():
        info = ctrl.model_info(part_number)
        if info and _open_threshold_dialog(parent, ctrl, part_number,
                                           info["threshold"], anchor=win):
            if on_changed:
                on_changed()
            _run()

    def _close():
        alive["v"] = False
        try:
            win.grab_release()
        except Exception:
            pass
        win.destroy()

    btn_rerun.configure(command=_run)
    btn_source.configure(command=_pick_image)
    btn_tune.configure(command=_tune)
    btn_close.configure(command=_close)
    win.protocol("WM_DELETE_WINDOW", _close)
    win.bind("<Escape>", lambda e: _close())
    meter.bind("<Configure>", lambda e: last["result"] and _draw_score_meter(
        meter, last["result"].match_score,
        meter_thr["v"],
        _VERDICT_INK.get(last["result"].judgement, WARN)))

    win.after(120, _run)
    parent.wait_window(win)


# ═══════════════════════════════════════════════════════════════════════════════
# Small dialogs
# ═══════════════════════════════════════════════════════════════════════════════

def _open_threshold_dialog(parent, ctrl, part_number, current, anchor=None):
    """Edit one taught part's own threshold. Returns True if it was saved."""
    host = anchor or parent
    win = _dialog(host, "Match Threshold", 460, 330)
    _dialog_header(win, "Threshold — %s" % part_number,
                   "Only this part is affected.")

    saved = {"v": False}
    var = tk.DoubleVar(value=float(current))

    def _save():
        try:
            ctrl.set_model_threshold(part_number, round(var.get(), 2))
        except Exception as e:
            messagebox.showerror("Threshold", str(e), parent=win)
            return
        saved["v"] = True
        win.destroy()

    foot_in = _dialog_footer(win)
    _btn(foot_in, "Save", BTN_PRIMARY, command=_save, font_size=11,
         pady=8, icon="check").pack(side="right")
    _btn(foot_in, "Cancel", BTN_NEUTRAL, command=win.destroy, font_size=11,
         pady=8).pack(side="right", padx=(0, 8))

    body = tk.Frame(win, bg=BG)
    body.pack(fill="both", expand=True, padx=20, pady=16)

    row = tk.Frame(body, bg=BG)
    row.pack(fill="x")
    tk.Label(row, text="Match threshold", bg=BG, fg=TXT,
             font=(FONT, 12, "bold")).pack(side="left")
    val = tk.Label(row, text="%.2f" % current, bg=BG, fg=ACCENT,
                   font=(MONO, 17, "bold"))
    val.pack(side="right")

    ttk.Scale(body, from_=0.40, to=0.99, orient="horizontal",
              variable=var).pack(fill="x", pady=(8, 4))

    caption = tk.Label(body, text="", bg=BG, fg=TXT_DIM, font=(FONT, 11),
                       wraplength=400, justify="left", anchor="w")
    caption.pack(fill="x", pady=(6, 0))
    tk.Label(body, text="Lower it if good parts are being rejected; raise it if a "
                        "wrong or missing part still passes.",
             bg=BG, fg=TXT_FAINT, font=(FONT, 10), wraplength=400,
             justify="left", anchor="w").pack(fill="x", pady=(10, 0))

    def _upd(*_a):
        v = round(var.get(), 2)
        val.config(text="%.2f" % v)
        text, color = _threshold_caption(v)
        caption.config(text=text, fg=color)

    var.trace_add("write", _upd)
    _upd()

    win.bind("<Escape>", lambda e: win.destroy())

    host.wait_window(win)
    return saved["v"]


def _prompt_part_number(parent, title, prompt, taken=()):
    """Ask for a part number, backed by the part master when it's reachable.

    Returns the chosen value, or None.
    """
    win = _dialog(parent, title, 460, 270)
    _dialog_header(win, title, prompt)

    out = {"v": None}
    foot_in = _dialog_footer(win)

    body = tk.Frame(win, bg=BG)
    body.pack(fill="both", expand=True, padx=20, pady=18)
    master_parts = _fetch_master_parts()
    field = _PnoField(body, master_parts, font_size=14)
    field.pack(fill="x", ipady=6)
    field.focus_set()
    note = tk.Label(body, text="", bg=BG, fg=WARN, font=(FONT, 10), anchor="w",
                    wraplength=400, justify="left")
    note.pack(fill="x", pady=(6, 0))
    if master_parts is None:
        note.config(text="Could not reach the model master — a typed value won't "
                         "be checked against it.")

    def _check(*_a):
        v = field.get()
        if v and v in taken:
            note.config(text="“%s” is already mapped — saving will re-point it." % v)
        elif master_parts is None:
            note.config(text="Could not reach the model master — a typed value "
                             "won't be checked against it.")
        else:
            note.config(text="")

    def _ok(event=None):
        v = field.get()
        if not v:
            note.config(text="Enter a part number.")
            return
        out["v"] = v
        win.destroy()

    field.bind("<KeyRelease>", _check)
    field.bind("<Return>", _ok)
    win.bind("<Escape>", lambda e: win.destroy())

    _btn(foot_in, "OK", BTN_PRIMARY, command=_ok, font_size=11, pady=8).pack(side="right")
    _btn(foot_in, "Cancel", BTN_NEUTRAL, command=win.destroy, font_size=11,
         pady=8).pack(side="right", padx=(0, 8))

    parent.wait_window(win)
    return out["v"]


# ═══════════════════════════════════════════════════════════════════════════════
# Camera configuration
# ═══════════════════════════════════════════════════════════════════════════════

def _open_camera_dialog(parent, source=None, title="Inspection Camera", picture=False):
    """Pick and verify a camera. Returns True if the config changed.

    `source` names the camera in camera_cfg.ini; by default it is the one
    template matching uses. With `picture`, a camera that has picture
    controls gets them here, and the Test console's cameras open with them.
    """
    if not _cv2_ok or not _pil_ok:
        messagebox.showerror("Camera", "OpenCV and Pillow are required.", parent=parent)
        return False

    from vision_engine import camera

    cam = _load_cam_cfg(source)

    win = _dialog(parent, "Camera Configuration", 820, 580)
    _dialog_header(win, title, "The preview is the exact feed inspection will use.")

    alive = {"v": True}
    stream = {"s": None, "index": None}
    found = {"cams": []}
    changed = {"v": False}

    foot_in = _dialog_footer(win)
    btn_save = _btn(foot_in, "Save", BTN_PRIMARY, font_size=12, pady=8, icon="check")
    btn_save.pack(side="right")
    btn_cancel = _btn(foot_in, "Cancel", BTN_NEUTRAL, font_size=12, pady=8)
    btn_cancel.pack(side="right", padx=(0, 8))

    body = tk.Frame(win, bg=BG)
    body.pack(fill="both", expand=True, padx=14, pady=12)
    body.columnconfigure(0, weight=1)
    body.rowconfigure(0, weight=1)

    prev_wrap = tk.Frame(body, bg=LINE)
    prev_wrap.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
    preview = RoiView(prev_wrap, editable=False)
    preview.pack(fill="both", expand=True, padx=1, pady=1)
    preview.set_placeholder("Scanning for cameras…")

    rail_scroll = ui.scrollable(body, bg=BG)
    rail_scroll.configure(width=290)
    rail_scroll.grid(row=0, column=1, sticky="ns")
    rail_scroll.grid_propagate(False)
    rail = rail_scroll.body

    card = _card(rail, "Device", icon="camera")
    card.pack(fill="x")
    cb_body = card.body

    tk.Label(cb_body, text="Camera", bg=PANEL, fg=TXT_DIM, font=(FONT, 11),
             anchor="w").pack(fill="x")
    dev_var = tk.StringVar()
    cmb_dev = ttk.Combobox(cb_body, textvariable=dev_var, state="readonly",
                           values=["Scanning…"], font=(FONT, 11))
    cmb_dev.pack(fill="x", pady=(3, 10))

    tk.Label(cb_body, text="Resolution", bg=PANEL, fg=TXT_DIM, font=(FONT, 11),
             anchor="w").pack(fill="x")
    res_var = tk.StringVar()
    # The sizes the chosen camera delivers, once the scan has found them
    cmb_res = ttk.Combobox(cb_body, textvariable=res_var, state="readonly",
                           values=["%dx%d" % (cam["width"], cam["height"])],
                           font=(FONT, 11))
    cmb_res.pack(fill="x", pady=(3, 10))
    res_var.set("%dx%d" % (cam["width"], cam["height"]))

    tk.Label(cb_body, text="Reference images are captured at this resolution and "
                           "must keep matching it, so changing it later means "
                           "re-teaching every part.",
             bg=PANEL, fg=TXT_FAINT, font=(FONT, 10), wraplength=215,
             justify="left", anchor="w").pack(fill="x")

    btn_rescan = _btn(cb_body, "Re-scan", BTN_NEUTRAL, pady=5, icon="refresh")
    btn_rescan.pack(fill="x", pady=(10, 0))

    # The camera's own saturation, exposure and white balance (see
    # vision_engine/config.py), tried out on the live preview. The device
    # keeps what is set after it closes, so a cancel puts the old ones back.
    from vision_engine.config import (TUNED_SOURCES, load_picture_controls,
                                      save_picture_controls)
    tuned = picture and source in TUNED_SOURCES
    saved_controls = load_picture_controls(source) if tuned else {}
    # "shown" once the sliders start from what the camera has; "kept" on Save
    pic = {"touched": False, "shown": saved_controls.get("saturation") is not None,
           "kept": False}
    sat_var = tk.DoubleVar(value=saved_controls.get("saturation") or 128)
    exp_auto = tk.BooleanVar(value=saved_controls.get("exposure") is None)
    exp_var = tk.DoubleVar(value=saved_controls.get("exposure") or -6)
    wb_auto = tk.BooleanVar(value=saved_controls.get("white_balance") is None)
    wb_var = tk.DoubleVar(value=saved_controls.get("white_balance") or 4600)
    pic_rows = {}

    def _controls_now():
        return {"saturation": round(sat_var.get()) if pic["shown"] else None,
                "exposure": None if exp_auto.get() else round(exp_var.get()),
                "white_balance": None if wb_auto.get() else round(wb_var.get() / 100) * 100}

    def _show_controls():
        c = _controls_now()
        pic_rows["saturation"][0].config(text="%d" % round(sat_var.get()))
        e = c["exposure"]
        pic_rows["exposure"][0].config(
            text="Auto" if e is None else ("1/%d s" % 2 ** -e if e < 0 else "%d s" % 2 ** e))
        wb = c["white_balance"]
        pic_rows["white_balance"][0].config(text="Auto" if wb is None else "%d K" % wb)
        for name, auto in (("exposure", exp_auto), ("white_balance", wb_auto)):
            pic_rows[name][1].state(["disabled" if auto.get() else "!disabled"])

    def _on_picture(*_a):
        pic["touched"] = True
        _show_controls()
        if stream["s"] is not None:
            stream["s"].set_controls(_controls_now())

    def _picture_from_camera(s):
        """Start the sliders from what the camera has, unless saved ones are."""
        seen = s.controls()
        if pic["shown"] or pic["touched"] or not seen:
            return
        pic["shown"] = True
        if seen.get("saturation") is not None:
            sat_var.set(seen["saturation"])
            pic_rows["saturation"][1].config(to=max(255, seen["saturation"]))
        if saved_controls.get("exposure") is None and -13 <= seen.get("exposure", 1) <= 0:
            exp_var.set(seen["exposure"])
        if saved_controls.get("white_balance") is None and \
                2800 <= seen.get("white_balance", 0) <= 6500:
            wb_var.set(seen["white_balance"])
        _show_controls()

    if tuned:
        pc = _card(rail, "Picture")
        pc.pack(fill="x", pady=(12, 0))
        pb = pc.body

        def _slider(name, label, var, lo, hi, auto_var=None):
            head = tk.Frame(pb, bg=PANEL)
            head.pack(fill="x")
            tk.Label(head, text=label, bg=PANEL, fg=TXT_DIM, font=(FONT, 11)).pack(side="left")
            value = tk.Label(head, text="", bg=PANEL, fg=ACCENT, font=(MONO, 11, "bold"))
            value.pack(side="right")
            if auto_var is not None:
                ctk.CTkCheckBox(head, text="Auto", variable=auto_var, command=_on_picture,
                                bg_color=PANEL, fg_color=ui.NAVY,
                                hover_color=ui.ACCENT_ACTIVE, border_color=ui.BORDER_STRONG,
                                text_color=TXT, checkbox_width=18, checkbox_height=18,
                                corner_radius=4, width=60,
                                font=(FONT, 10)).pack(side="right", padx=(0, 8))
            scale = ttk.Scale(pb, from_=lo, to=hi, orient="horizontal", variable=var,
                              command=_on_picture)
            scale.pack(fill="x", pady=(3, 10))
            pic_rows[name] = (value, scale)

        _slider("saturation", "Saturation", sat_var, 0, 255)
        _slider("exposure", "Exposure", exp_var, -13, 0, exp_auto)
        _slider("white_balance", "White balance", wb_var, 2800, 6500, wb_auto)
        _show_controls()
        tk.Label(pb, text="Raise saturation until the stripes look clearly coloured, "
                          "not further. Fix exposure and white balance so the picture "
                          "doesn't change from part to part. Changes show in the "
                          "preview at once and are kept on Save; re-teach the parts "
                          "after changing them.",
                 bg=PANEL, fg=TXT_FAINT, font=(FONT, 10), wraplength=215,
                 justify="left", anchor="w").pack(fill="x")
        pic_seen = tk.Label(pb, text="", bg=PANEL, fg=TXT_DIM, font=(MONO, 9),
                            wraplength=215, justify="left", anchor="w")
        pic_seen.pack(fill="x", pady=(8, 0))

    status = tk.Label(rail, text="", bg=BG, fg=TXT_DIM, font=(FONT, 11),
                      wraplength=250, justify="left", anchor="w")
    status.pack(fill="x", pady=(12, 0))

    DISABLED = "Disabled (no vision capture)"

    def _stop_stream():
        if stream["s"] is not None:
            if pic["touched"] and not pic["kept"]:
                s = stream["s"]
                if s.index == cam["index"] and saved_controls:
                    s.set_controls(saved_controls)
                else:
                    s.set_controls({"saturation": s.controls_at_open().get("saturation"),
                                    "exposure": None, "white_balance": None})
            try:
                stream["s"].release()
            except Exception:
                pass
            stream["s"] = None
            stream["index"] = None

    def _selected_index():
        label = dev_var.get()
        for c in found["cams"]:
            if label == _cam_label(c):
                return c["index"]
        return -1

    def _fit_sizes():
        """Offer the chosen camera's own sizes. The camera already set up
        keeps its size, as its parts were taught at it; another starts at
        its largest, for the sharpest picture."""
        idx = _selected_index()
        c = next((c for c in found["cams"] if c["index"] == idx), None)
        if c is None:
            return
        sizes = ["%dx%d" % s for s in c["sizes"]]
        saved = "%dx%d" % (cam["width"], cam["height"])
        cmb_res.config(values=sizes)
        if idx == cam["index"] and cam["enabled"] and saved in sizes:
            res_var.set(saved)
        else:
            res_var.set("%dx%d" % (c["width"], c["height"]))

    def _on_device_pick(*_a):
        _fit_sizes()
        _on_res_change()

    def _first_free(cams):
        """The first of `cams` no other camera is set up on, else the first."""
        from vision_engine import load_camera_config
        mine = source or _camera_source()
        taken = {load_camera_config(other)[0] for other in ("cam1", "cam2") if other != mine}
        return next((c for c in cams if c["index"] not in taken), cams[0])

    def _on_device_change(*_a):
        idx = _selected_index()
        _stop_stream()
        preview.set_image(None)
        if idx < 0:
            # Disabled picked: say so, and that cameras are there to choose
            n = len(found["cams"])
            if n:
                preview.set_placeholder("Camera disabled — vision will not run.\n\n"
                                        "%d camera(s) found: choose one in the Camera "
                                        "list." % n)
                status.config(text="%d camera(s) detected. Choose one in the Camera list, "
                                   "then Save." % n, fg=WARN)
            else:
                preview.set_placeholder("No camera detected.\n\n"
                                        "Check the USB connection and re-scan.")
            return
        w, h = [int(v) for v in res_var.get().split("x")]
        preview.set_placeholder("Opening camera %d…" % idx)
        status.config(text="", fg=TXT_DIM)
        stream["s"] = camera.acquire(idx, w, h)
        stream["index"] = idx
        if pic["touched"]:
            stream["s"].set_controls(_controls_now())

    def _on_res_change(*_a):
        _on_device_change()

    cmb_dev.bind("<<ComboboxSelected>>", _on_device_pick)
    cmb_res.bind("<<ComboboxSelected>>", _on_res_change)

    def _scan(keep_saved=False):
        """Look for the cameras and list them.

        Finding a camera's sizes takes up to 20 s, as each size it refuses
        means opening it afresh. With `keep_saved` the camera already set up
        is listed and shown at once, at its saved size, and only the other
        devices are looked for; Re-scan finds its other sizes as well.
        """
        saved = []
        if keep_saved:
            size = (cam["width"], cam["height"])
            saved = [{"index": cam["index"], "sizes": [size], "width": size[0],
                      "height": size[1], "saved": True}]
            found["cams"] = saved
            cmb_dev.config(values=[DISABLED, _cam_label(saved[0])], state="disabled")
            dev_var.set(_cam_label(saved[0]))
            _on_device_pick()
            status.config(text="Looking for other cameras…", fg=TXT_DIM)
        else:
            _stop_stream()
            preview.set_image(None)
            preview.set_placeholder("Scanning for cameras…")
            cmb_dev.config(values=["Scanning…"], state="disabled")
            dev_var.set("Scanning…")
        _set_btn_enabled(btn_rescan, False)

        def _work():
            cams = sorted(saved + _probe_cameras(skip=cam["index"] if keep_saved else -1),
                          key=lambda c: c["index"])

            def _apply():
                if not alive["v"]:
                    return
                found["cams"] = cams
                labels = [DISABLED] + [_cam_label(c) for c in cams]
                cmb_dev.config(values=labels, state="readonly")
                pick = DISABLED
                for lab, c in zip(labels[1:], cams):
                    if c["index"] == cam["index"] and cam["enabled"]:
                        pick = lab
                if pick == DISABLED and not cam["enabled"] and cams:
                    # None set up yet: show a camera found, rather than leave
                    # it hidden in the list; nothing is kept until Save
                    pick = labels[1 + cams.index(_first_free(cams))]
                dev_var.set(pick)
                _set_btn_enabled(btn_rescan, True)
                if not cams:
                    preview.set_placeholder("No camera detected.\n\n"
                                            "Check the USB connection and re-scan.")
                    status.config(text="Nothing responded on indexes 0–5. What was tried "
                                       "is in logs/camera_scan.log.", fg=NG_RED)
                if keep_saved:
                    status.config(text="%d camera(s) detected. Re-scan to list every size "
                                       "the camera set up offers." % len(cams), fg=TXT_DIM)
                    # The camera set up is still the one picked, and showing
                    return
                _on_device_pick()
                if cams and _selected_index() >= 0:
                    status.config(
                        text="%d camera(s) detected. Camera %d is shown%s." % (
                            len(cams), _selected_index(),
                            "" if cam["enabled"] else " — Save to use it"),
                        fg=TXT_DIM)

            try:
                win.after(0, _apply)
            except Exception:
                pass

        threading.Thread(target=_work, daemon=True).start()

    btn_rescan.configure(command=_scan)

    def _tick():
        if not alive["v"]:
            return
        s = stream["s"]
        if s is not None:
            frame = s.latest()
            if frame is not None:
                preview.set_image(frame)
                preview.set_hint("%d x %d" % (frame.shape[1], frame.shape[0]))
                if tuned:
                    _picture_from_camera(s)
                    # A camera may refuse or round a setting
                    seen = s.controls()
                    pic_seen.config(text="Camera reports: " + ", ".join(
                        "%s %g" % (name.replace("_", " "), v) for name, v in seen.items()))
            elif not s.is_alive():
                preview.set_image(None)
                preview.set_placeholder("Camera %d is not delivering frames."
                                        % stream["index"])
                status.config(text="The device opened but produced no video. It may be "
                                   "in use by another program.", fg=NG_RED)
                _stop_stream()
        try:
            win.after(60, _tick)
        except Exception:
            pass

    def _save():
        idx = _selected_index()
        w, h = [int(v) for v in res_var.get().split("x")]
        if idx >= 0 and stream["s"] is not None and stream["s"].latest() is None:
            if not messagebox.askyesno(
                    "No Preview",
                    "No frames have arrived from camera %d yet.\n\nSave anyway?" % idx,
                    parent=win):
                return
        try:
            _save_cam_cfg(idx, w, h, idx >= 0, source)
            if tuned and idx >= 0 and pic["touched"]:
                save_picture_controls(source, _controls_now())
                pic["kept"] = True
        except OSError as e:
            messagebox.showerror("Camera", "Could not save the camera:\n\n%s" % e,
                                 parent=win)
            return
        changed["v"] = True
        _close()

    def _close():
        alive["v"] = False
        _stop_stream()
        try:
            win.grab_release()
        except Exception:
            pass
        win.destroy()

    btn_save.configure(command=_save)
    btn_cancel.configure(command=_close)
    win.protocol("WM_DELETE_WINDOW", _close)
    win.bind("<Escape>", lambda e: _close())

    _scan(keep_saved=cam["enabled"])
    _tick()
    parent.wait_window(win)
    return changed["v"]


# ═══════════════════════════════════════════════════════════════════════════════
# Stripe check (either camera)
# ═══════════════════════════════════════════════════════════════════════════════


def _open_stripe_teach(parent, check, part_number=None):
    """Teach or re-teach one part's stripes on `check`'s camera (a
    stripe_check.StripeCheck). Returns the saved part number, or None."""
    if not _cv2_ok or not _pil_ok:
        messagebox.showerror("Vision", "OpenCV and Pillow are required to teach a part.",
                             parent=parent)
        return None

    from vision_engine import camera
    from vision_engine.stripes import stripe_check

    cam = _load_cam_cfg(check.source)
    existing_parts = set(check.taught_parts())
    reteach = part_number is not None
    previous = check.load_model(part_number) if reteach else None
    cam_name = check.name.lower()       # "camera 2"

    def _as_box(rect):
        # A saved group's boxes are (x, y, w, h)
        return None if rect is None else dict(zip(("x", "y", "width", "height"), rect))

    win = _dialog(parent, "Teach Stripes", 1120, 720)
    _dialog_header(
        win,
        "Re-teach stripes — “%s”" % part_number if reteach else "Teach Stripes",
        "Capture a good part on %s, then draw each group's cable ROI and stripes ROI."
        % cam_name)

    alive = {"v": True}
    live = {"on": False}
    stream = {"s": None}
    # The frame being taught from
    state = {"frame": None, "label": "", "loading": False}

    def _new_group(roi=None, area=None, body=None, colour=None, count=None):
        # "area" is the cable ROI and "roi" the stripes ROI inside it;
        # "body", "colour" and "count" are what the check will expect, kept
        # when an ROI is redrawn. The colours are only ever the operator's
        # choice, never filled in from what the camera sees. "model" and
        # "outlines" are what was read from the ROIs
        return {"roi": roi, "area": area, "body": body, "colour": colour,
                "count": count, "model": None, "outlines": [], "error": None}

    groups = [_new_group()]
    # The group being filled in, or None when none is
    active = {"i": 0}
    # What dragging on the picture draws for that group: "area" (the cable
    # ROI) or "box" (the stripes ROI)
    draw = {"mode": "area"}
    result = {"saved": None}

    foot_in = _dialog_footer(win)
    checklist = _checklist(foot_in)
    checklist.pack(side="left")
    btn_save = _btn(foot_in, "Save", BTN_SUCCESS, font_size=12, pady=8, icon="check")
    btn_save.pack(side="right")
    btn_cancel = _btn(foot_in, "Cancel", BTN_NEUTRAL, font_size=12, pady=8)
    btn_cancel.pack(side="right", padx=(0, 8))

    body = tk.Frame(win, bg=BG)
    body.pack(fill="both", expand=True, padx=14, pady=12)
    body.columnconfigure(0, weight=1)
    body.rowconfigure(0, weight=1)

    # ── Left: image view + view toolbar ────────────────────────────────────
    left = tk.Frame(body, bg=BG)
    left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
    left.rowconfigure(0, weight=1)
    left.columnconfigure(0, weight=1)

    view_wrap = tk.Frame(left, bg=LINE)
    view_wrap.grid(row=0, column=0, sticky="nsew")
    # Zoomable: stripes are often only a few pixels wide in the frame, too
    # small to box accurately at the size that fits the whole picture
    # Shown as captured: the stripes are judged on the colours as they are
    view = RoiView(view_wrap, on_change=lambda r, final: _roi_changed(r, final),
                   zoomable=True, on_zoom=lambda z: _paint_zoom())
    # What to do next, in words, right above where it is done
    banner = tk.Label(view_wrap, text="", bg=ui.SUBTLE, fg=TXT, anchor="w",
                      font=(FONT, 13, "bold"), padx=12, pady=8)
    banner.pack(fill="x", padx=1, pady=(1, 0))
    view.pack(fill="both", expand=True, padx=1, pady=1)

    view_bar = tk.Frame(left, bg=BG)
    view_bar.grid(row=1, column=0, sticky="ew", pady=(8, 0))
    btn_capture = _btn(view_bar, "Capture Frame", BTN_SUCCESS, icon="camera")
    btn_live = _btn(view_bar, "Live View", BTN_NEUTRAL, icon="play")
    btn_import = _btn(view_bar, "Import Image…", BTN_NEUTRAL, icon="document")

    zoom_bar = tk.Frame(left, bg=BG)
    zoom_bar.grid(row=2, column=0, sticky="ew", pady=(6, 0))
    tk.Label(zoom_bar, text="Zoom", bg=BG, fg=TXT_DIM, font=(FONT, 11)).pack(side="left")
    btn_zoom_out = _btn(zoom_bar, "−", BTN_NEUTRAL, width=34, pady=2,
                        command=lambda: view.zoom_by(1 / RoiView.ZOOM_STEP))
    btn_zoom_out.pack(side="left", padx=(8, 0))
    zoom_lbl = tk.Label(zoom_bar, text="1.0×", bg=BG, fg=TXT, width=6,
                        font=(MONO, 11, "bold"))
    zoom_lbl.pack(side="left", padx=4)
    btn_zoom_in = _btn(zoom_bar, "+", BTN_NEUTRAL, width=34, pady=2,
                       command=lambda: view.zoom_by(RoiView.ZOOM_STEP))
    btn_zoom_in.pack(side="left")
    btn_zoom_fit = _btn(zoom_bar, "Fit", BTN_NEUTRAL, pady=2, command=lambda: view.zoom_fit())
    btn_zoom_fit.pack(side="left", padx=(8, 0))
    frame_lbl = tk.Label(zoom_bar, text="", bg=BG, fg=TXT_DIM, font=(MONO, 11))
    frame_lbl.pack(side="right")

    def _paint_zoom():
        z = view.get_zoom()
        # Relative to the whole picture fitted in the view, not camera pixels
        zoom_lbl.config(text="%.1f×" % z)
        _set_btn_enabled(btn_zoom_out, z > 1.0)
        _set_btn_enabled(btn_zoom_in, z < RoiView.MAX_ZOOM)
        _set_btn_enabled(btn_zoom_fit, z > 1.0)

    # ── Right: steps ───────────────────────────────────────────────────────
    # Scrolls, so the colour and count stay reachable on a short screen
    rail_scroll = ui.scrollable(body, bg=BG)
    rail_scroll.configure(width=340)
    rail_scroll.grid(row=0, column=1, sticky="ns")
    rail_scroll.grid_propagate(False)
    rail = rail_scroll.body

    def _note(parent_, text, fg=TXT_FAINT):
        lbl = tk.Label(parent_, text=text, bg=BG, fg=fg, font=(FONT, 10),
                       wraplength=270, justify="left", anchor="w")
        lbl.pack(fill="x")
        return lbl

    s1, b1 = _step(rail, 1, "Part number")
    master_parts = _fetch_master_parts()
    ent_pno = _PnoField(s1, master_parts)
    ent_pno.pack(fill="x", ipady=5)
    pno_note = _note(s1, "")
    if master_parts is None:
        _note(s1, "Could not reach the model master — a typed value won't be "
                  "checked against it.", WARN)
    if reteach:
        ent_pno.set(part_number)
        ent_pno.lock()
        pno_note.config(text="Saving replaces this part's stripe check.", fg=WARN)
    else:
        ent_pno.focus_set()

    s2, b2 = _step(rail, 2, "Good part")
    _note(s2, "Put a good part in the fixture and capture it, or import a photo "
              "taken by %s." % cam_name)
    frame_note = tk.Label(s2, text="", bg=BG, fg=TXT_DIM, font=(FONT, 11, "bold"),
                          anchor="w", justify="left", wraplength=270)
    frame_note.pack(fill="x", pady=(4, 0))

    s3, b3 = _step(rail, 3, "Stripe groups")
    _note(s3, "A group is one band of stripes of one colour, such as 3 yellow. "
              "Add a group for each band on the part and fill each one in. The "
              "cable must lie in the same place on every part, give or take a little.")
    group_rows = tk.Frame(s3, bg=BG)
    group_rows.pack(fill="x", pady=(6, 0))
    btn_add_grp = _btn(s3, "+ Add Group", BTN_NEUTRAL, pady=3,
                       command=lambda: _add_group())
    btn_add_grp.pack(anchor="w", pady=(6, 0))

    s4, b4 = _step(rail, 4, "Group")
    # _step doesn't hand back its title; it is the second thing in its head
    s4_title = s4.master.winfo_children()[0].winfo_children()[1]
    idle_note = _note(s4, "")

    editor = tk.Frame(s4, bg=BG)

    def _sub_head(text):
        tk.Label(editor, text=text, bg=BG, fg=TXT, font=(FONT, 11, "bold"),
                 anchor="w").pack(fill="x", pady=(8, 2))

    _sub_head("A   Cable ROI")
    area_note = _note(editor, "")
    btn_area = _btn(editor, "Redraw Cable ROI", BTN_NEUTRAL, pady=3,
                    command=lambda: _set_mode("area"))
    btn_area.pack(anchor="w", pady=(4, 0))

    _sub_head("B   Stripes ROI")
    box_note = _note(editor, "")
    btn_box = _btn(editor, "Redraw Stripes ROI", BTN_NEUTRAL, pady=3,
                   command=lambda: _set_mode("box"))
    btn_box.pack(anchor="w", pady=(4, 0))

    _sub_head("C   What the check expects")
    found_lbl = tk.Label(editor, text="—", bg=BG, fg=TXT_DIM, font=(FONT, 18, "bold"),
                         anchor="w")
    found_lbl.pack(fill="x")

    def _pick_row(label):
        row = tk.Frame(editor, bg=BG)
        row.pack(fill="x", pady=(4, 0))
        tk.Label(row, text=label, bg=BG, fg=TXT_DIM, font=(FONT, 11),
                 width=7, anchor="w").pack(side="left")
        return row

    body_var = tk.StringVar()
    cmb_body = ttk.Combobox(_pick_row("Cable"), textvariable=body_var, state="readonly",
                            values=list(stripe_check.CABLE_COLOURS), width=12,
                            font=(FONT, 11))
    cmb_body.pack(side="left")
    pick_row = _pick_row("Stripes")
    colour_var = tk.StringVar()
    cmb_colour = ttk.Combobox(pick_row, textvariable=colour_var, state="readonly",
                              values=list(stripe_check.COLOURS), width=12,
                              font=(FONT, 11))
    cmb_colour.pack(side="left")
    tk.Label(pick_row, text="×", bg=BG, fg=TXT_DIM, font=(FONT, 11)).pack(
        side="left", padx=(8, 6))
    count_var = tk.StringVar()
    spn_count = ttk.Spinbox(pick_row, from_=1, to=9, width=4, textvariable=count_var,
                            font=(FONT, 11), state="readonly")
    spn_count.pack(side="left")
    count_note = _note(editor, "")
    found_note = _note(editor, "")

    btn_done = _btn(editor, "Done With This Group", BTN_PRIMARY, pady=5, icon="check",
                    command=lambda: _done_group())
    btn_done.pack(fill="x", pady=(14, 0))

    # ── Behaviour ──────────────────────────────────────────────────────────

    BOX_INK = ui.ACCENT_FILL
    AREA_INK = "#1E78C8"

    def _group():
        i = active["i"]
        return groups[i] if i is not None else None

    def _ready(g):
        return (g["model"] is not None and g["count"] == g["model"]["count"]
                and bool(g["body"]) and bool(g["colour"]))

    def _what(g):
        return "%s × %d on %s" % (g["colour"] or "?", g["count"] or g["model"]["count"],
                                  g["body"] or "?")

    def _seen(g):
        """What the part shows, e.g. "yellow × 3 on grey"."""
        m = g["model"]
        return "%s × %d on %s" % (m["seen_colour"], m["count"], m["seen_body"])

    def _differs(g):
        """The colours chosen that the part doesn't show, as
        [(what, chosen, seen)], e.g. [("stripes", "black", "yellow")]."""
        m = g["model"]
        return [(what, g[key], m["seen_" + key])
                for what, key in (("cable", "body"), ("stripes", "colour"))
                if g[key] and g[key] != m["seen_" + key]]

    def _status(g):
        """(text, colour) saying how far a group has got."""
        if g["area"] is None:
            return "cable ROI not drawn yet", WARN
        if g["roi"] is None:
            return "stripes ROI not drawn yet", WARN
        if g["model"] is None:
            return g["error"] or "no stripes read", WARN
        if not g["body"] or not g["colour"]:
            return _what(g) + "  ·  choose the colours", WARN
        if not _ready(g):
            return _what(g) + "  ·  count doesn't match", WARN
        if _differs(g):
            return _what(g) + "  ·  the part shows " + _seen(g), WARN
        return _what(g), OK_GREEN

    def _count():
        try:
            return int(count_var.get())
        except ValueError:
            return None

    def _gates():
        return {
            "Part number": bool(ent_pno.get().strip()),
            "Good part": state["frame"] is not None,
            "ROIs": all(g["roi"] is not None and g["area"] is not None for g in groups),
            "Groups ready": all(_ready(g) for g in groups),
        }

    def _refresh_gates(*_a):
        gates = _gates()
        checklist.config(text="   ".join(
            ("✓ " if ok else "○ ") + name for name, ok in gates.items()))
        _set_btn_enabled(btn_save, all(gates.values()))
        for badge, ok in zip((b1, b2, b3, b4), gates.values()):
            badge.config(bg=OK_GREEN if ok else ui.SUBTLE,
                         fg=ui.TEXT_ON_DARK if ok else TXT)
        if not reteach:
            pno = ent_pno.get().strip()
            if pno and pno in existing_parts:
                pno_note.config(text="“%s” already has a stripe check — saving "
                                     "replaces it." % pno, fg=WARN)
            else:
                pno_note.config(text="", fg=TXT_FAINT)

    def _paint_groups():
        for w_ in group_rows.winfo_children():
            w_.destroy()
        for n, g in enumerate(groups, start=1):
            editing = n - 1 == active["i"]
            row = tk.Frame(group_rows, bg=PANEL if editing else BG,
                           highlightthickness=1,
                           highlightbackground=ui.ACCENT_FILL if editing else LINE)
            row.pack(fill="x", pady=(0, 4))
            text_col = tk.Frame(row, bg=row["bg"])
            text_col.pack(side="left", fill="x", expand=True, padx=8, pady=4)
            tk.Label(text_col, text="Group %d%s" % (n, "  (editing)" if editing else ""),
                     bg=row["bg"], fg=TXT, font=(FONT, 11, "bold"),
                     anchor="w").pack(fill="x")
            status, ink = _status(g)
            tk.Label(text_col, text=("✓ " if _ready(g) else "") + status, bg=row["bg"],
                     fg=ink, font=(FONT, 10), anchor="w", justify="left",
                     wraplength=170).pack(fill="x")
            if len(groups) > 1:
                _btn(row, "Remove", BTN_NEUTRAL, pady=2,
                     command=lambda i=n - 1: _remove_group(i)).pack(side="right", padx=(0, 6))
            if not editing:
                _btn(row, "Edit", BTN_NEUTRAL, pady=2,
                     command=lambda i=n - 1: _edit_group(i)).pack(side="right", padx=(0, 4))

    def _paint_editor():
        g = _group()
        if g is None:
            editor.pack_forget()
            s4_title.config(text="Group")
            idle_note.pack(fill="x")
            idle_note.config(
                text="Every group is ready. Save, or add another group." if
                all(_ready(x) for x in groups) else
                "Click Edit on a group that isn't ready.",
                fg=OK_GREEN if all(_ready(x) for x in groups) else WARN)
            return
        idle_note.pack_forget()
        editor.pack(fill="x")
        s4_title.config(text="Group %d" % (active["i"] + 1))

        if g["area"] is None:
            area_note.config(text="Drag a box along the cable over everywhere this group's "
                                  "stripes can be, clear of clamps, with some of the bench "
                                  "above and below it. The cable must run along its long "
                                  "side.", fg=TXT_FAINT)
        else:
            area_note.config(text="Cable ROI %d × %d px. Only the cable inside it is "
                                  "looked at. Drag its edges on the picture to adjust it."
                                  % (g["area"]["width"], g["area"]["height"]),
                             fg=TXT_FAINT)
        if g["roi"] is None:
            box_note.config(text="Inside the cable ROI, drag a box round this group's "
                                 "stripes, with a little cable either side.", fg=TXT_FAINT)
        else:
            box_note.config(text="Stripes ROI %d × %d px. The good part's stripes are taught "
                                 "from inside it; with one group, they are looked for along "
                                 "the whole cable ROI on the line. Drag its edges on the "
                                 "picture to adjust it."
                                 % (g["roi"]["width"], g["roi"]["height"]),
                            fg=TXT_FAINT)

        model = g["model"]
        state["loading"] = True
        body_var.set(g["body"] or "")
        colour_var.set(g["colour"] or "")
        if model is not None:
            count_var.set(str(g["count"] or model["count"]))
            differs = _differs(g)
            found_lbl.config(text="%s × %d" % (g["colour"] or "?", model["count"]),
                             fg=WARN if differs else OK_GREEN)
            unchosen = [what for what, key in (("cable", "body"), ("stripe", "colour"))
                        if not g[key]]
            if differs:
                found_note.config(
                    text=" ".join("The %s look%s %s, not %s." % (
                        what, "" if what == "stripes" else "s", seen, chosen)
                        for what, chosen, seen in differs) +
                    " Check the colour chosen; the check keeps it.", fg=WARN)
            elif unchosen:
                found_note.config(
                    text="Choose the %s colour. The camera sees %s; the check is "
                         "taught the shade this part shows."
                         % (" and ".join(unchosen), _seen(g)), fg=WARN)
            else:
                found_note.config(
                    text="Each stripe is about %.0f px wide; the group is %.0f px long. "
                         "If a colour is named wrongly, correct it here."
                         % (model["stripe_width"], model["span"]), fg=TXT_FAINT)
        else:
            count_var.set("")
            found_lbl.config(text="—", fg=TXT_DIM)
            found_note.config(text=g["error"] or "", fg=WARN)
        state["loading"] = False
        _check_count()

        _set_btn_enabled(btn_area, draw["mode"] != "area")
        _set_btn_enabled(btn_box, g["area"] is not None and draw["mode"] != "box")
        _set_btn_enabled(btn_done, _ready(g))

    def _paint_banner():
        g = _group()
        n = (active["i"] or 0) + 1
        if live["on"]:
            text, fill = "Live view — put a good part in the fixture and press Capture Frame", ui.SUBTLE
        elif state["frame"] is None:
            text, fill = "Capture a good part, or import a photo of one", ui.SUBTLE
        elif g is None:
            if all(_ready(x) for x in groups):
                text, fill = "Every group is ready — press Save", ui.SUCCESS_SOFT
            else:
                text, fill = "Click Edit on the group that isn't ready", ui.ROW_BAND
        elif draw["mode"] == "area" and g["area"] is None:
            text, fill = "GROUP %d — draw the cable ROI along the cable" % n, ui.ROW_BAND
        elif draw["mode"] == "box" and g["roi"] is None:
            text, fill = "GROUP %d — draw the stripes ROI round its stripes" % n, ui.ROW_BAND
        elif g["model"] is None:
            text, fill = "GROUP %d — %s" % (n, g["error"] or "no stripes found"), ui.DANGER_SOFT
        elif not g["body"] or not g["colour"]:
            text, fill = "GROUP %d — %d stripes found. Choose the colours (C)." % (
                n, g["model"]["count"]), ui.ROW_BAND
        elif not _ready(g):
            text, fill = "GROUP %d — %d stripes found, %s expected" % (
                n, g["model"]["count"], g["count"]), ui.DANGER_SOFT
        elif _differs(g):
            text, fill = ("GROUP %d — %s found, but %s is chosen. Check the colours (C)."
                          % (n, _seen(g), _what(g)), ui.DANGER_SOFT)
        else:
            text, fill = ("GROUP %d — %s found. Press Done, or adjust the %s ROI."
                          % (n, _seen(g), "stripes" if draw["mode"] == "box" else "cable"),
                          ui.SUCCESS_SOFT)
        banner.config(text=text, bg=fill)

    def _show_frame():
        """The taught frame: the ROI being drawn, everything else dashed and
        labelled, and every group's stripes outlined."""
        if state["frame"] is None or live["on"]:
            return
        view.set_image(state["frame"])
        g = _group()
        editing_key = "roi" if draw["mode"] == "box" else "area"
        view.set_editable(g is not None)
        view.set_accent(BOX_INK if draw["mode"] == "box" else AREA_INK)
        view.set_roi(g[editing_key] if g is not None else None, notify=False)
        frames = []
        for n, other in enumerate(groups, start=1):
            for key, ink, name in (("area", AREA_INK, "cable ROI"),
                                   ("roi", BOX_INK, "stripes ROI")):
                if other[key] and not (other is g and key == editing_key):
                    frames.append((other[key], ink, "G%d %s" % (n, name)))
        view.set_frames(frames)
        view.set_outlines([o for other in groups for o in other["outlines"]])
        view.set_hint("Scroll to zoom  ·  right-drag to move")

    def _analyse(g):
        """Read the group inside its ROIs, as saving would."""
        g["model"], g["outlines"], g["error"] = None, [], None
        if state["frame"] is None or g["roi"] is None or g["area"] is None:
            return
        try:
            g["model"], g["outlines"] = check.read_group(
                state["frame"], g["roi"], g["area"], body=g["body"], colour=g["colour"])
        except ValueError as e:
            g["error"] = str(e)
            return
        # The colours are left to the operator; only the count is filled in
        g["count"] = g["count"] or g["model"]["count"]

    def _refresh_all():
        _paint_groups()
        _paint_editor()
        _paint_banner()
        _show_frame()
        _refresh_gates()

    def _check_count(*_a):
        g = _group()
        if g is None:
            return
        model = g["model"]
        n = _count()
        if not state["loading"] and model is not None and n is not None and n != g["count"]:
            g["count"] = n
            _set_btn_enabled(btn_done, _ready(g))
            _paint_groups()
            _paint_banner()
            _refresh_gates()
        if model is not None and n is not None and n != model["count"]:
            count_note.config(
                text="%d were found, but the check would expect %d, so every good part "
                     "would fail. Check the ROIs and the lighting; stripes that touch "
                     "can't be told apart." % (model["count"], n),
                fg=WARN)
        else:
            count_note.config(text="", fg=TXT_FAINT)

    def _roi_changed(roi, final=True):
        g = _group()
        if g is None:
            return
        g["roi" if draw["mode"] == "box" else "area"] = roi
        if final:
            # Cable ROI drawn: on to the stripes ROI inside it
            if draw["mode"] == "area" and roi is not None and g["roi"] is None:
                draw["mode"] = "box"
            # Counted afresh from the new ROIs
            g["count"] = None
            _analyse(g)
            _refresh_all()

    def _set_mode(mode):
        draw["mode"] = mode
        _refresh_all()

    def _scroll_to(step_body):
        """Scroll the rail so a step's heading is at the top of it."""
        canvas = rail_scroll.winfo_children()[0]
        win.update_idletasks()
        height = rail.winfo_height()
        if height > 0:
            top = step_body.master.winfo_rooty() - rail.winfo_rooty()
            canvas.yview_moveto(max(0.0, top - 4) / height)

    def _first_unready():
        for i, g in enumerate(groups):
            if not _ready(g):
                return i
        return None

    def _start_mode(g):
        """The cable ROI first, then the stripes ROI."""
        return "area" if g is None or g["area"] is None else "box"

    def _edit_group(i):
        active["i"] = i
        draw["mode"] = _start_mode(groups[i])
        _refresh_all()
        # The group's controls, not the steps already done
        _scroll_to(s4)

    def _done_group():
        active["i"] = _first_unready()
        draw["mode"] = _start_mode(_group())
        _refresh_all()
        # Back to the list of groups, with Add Group and the next to do
        _scroll_to(s3 if active["i"] is None else s4)

    def _add_group():
        groups.append(_new_group())
        _edit_group(len(groups) - 1)

    def _remove_group(i):
        if len(groups) > 1 and messagebox.askyesno(
                "Remove Group", "Remove group %d?" % (i + 1), parent=win):
            groups.pop(i)
            if active["i"] is not None:
                active["i"] = None if active["i"] == i else \
                    active["i"] - (1 if active["i"] > i else 0)
            _refresh_all()

    def _on_colour(event=None):
        g = _group()
        if g is None:
            return
        for key, var in (("body", body_var), ("colour", colour_var)):
            g[key] = var.get() or None
        _refresh_all()

    def _set_live(on):
        live["on"] = on and stream["s"] is not None
        if live["on"]:
            view.set_editable(False)
            view.set_hint("")
            # They belong to the captured frame
            view.set_outlines([])
            view.set_frames([])
            view.set_roi(None, notify=False)
            frame_lbl.config(text="LIVE  ·  camera %d" % cam["index"])
        _refresh_all()
        _paint_buttons()

    def _paint_buttons():
        has_cam = stream["s"] is not None
        for b in (btn_capture, btn_live, btn_import):
            b.pack_forget()
        if has_cam:
            btn_capture.pack(side="left")
            btn_live.pack(side="left", padx=(8, 0))
            _set_btn_enabled(btn_live, not live["on"])
            btn_import.pack(side="left", padx=(8, 0))
        else:
            btn_import.pack(side="left")

    def _use_frame(img, label, frames=None):
        # `frames` are all the pictures taken for this capture; the ROIs are
        # drawn on the first, and every one of them is taught from
        size_was = None if state["frame"] is None else state["frame"].shape[:2]
        state["frame"], state["label"] = img, label
        state["frames"] = frames or [img]
        live["on"] = False
        # Keep the boxes across captures of the same size; on a re-teach
        # start from the groups the part was taught with
        if size_was is not None and size_was != img.shape[:2]:
            groups[:] = [_new_group()]
        reloaded = False
        if (all(g["roi"] is None for g in groups) and previous
                and previous.get("frame_size") == [img.shape[1], img.shape[0]]):
            # The colours are not carried over: the operator chooses them
            # again, so a colour named wrongly before is not taught again
            groups[:] = [_new_group(_as_box(g.get("inspection_region")), _as_box(g.get("roi")),
                                    count=g.get("stripe_count"))
                         for g in stripe_check.groups_of(previous)] or [_new_group()]
            reloaded = True
        for g in groups:
            _analyse(g)
        # A re-teach opens on group 1, so its ROIs can be checked against the
        # new picture; otherwise straight on to the first group still to do
        active["i"] = 0 if reloaded else _first_unready()
        draw["mode"] = _start_mode(_group())
        view.set_image(img, keep_roi=False)
        short = label if len(label) <= 24 else label[:21] + "…"
        frame_lbl.config(text="%s  ·  %d x %d" % (short, img.shape[1], img.shape[0]))
        frame_note.config(text="Captured (%s)" % short, fg=OK_GREEN)
        _set_live(False)
        _scroll_to(s3)

    def _capture():
        s = stream["s"]
        if s is None:
            return
        # Several frames in a row, as the marker app teaches from several
        # auto samples
        win.config(cursor="watch")
        win.update_idletasks()
        try:
            frames = stripe_check.capture_frames(s)
        finally:
            win.config(cursor="")
        if not frames:
            messagebox.showwarning("Capture", "No frame from %s yet." % cam_name,
                                   parent=win)
            return
        _use_frame(frames[0], "camera %d" % cam["index"], frames)

    def _import():
        path = filedialog.askopenfilename(
            parent=win, title="Select Image of a Good Part",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")])
        if not path:
            return
        img = _read_image(path)
        if img is None:
            messagebox.showerror("Import", "Could not read that image file.", parent=win)
            return
        _use_frame(img, os.path.basename(path))

    def _save():
        pno = ent_pno.get().strip()
        if not all(_gates().values()):
            return
        if not reteach and pno in existing_parts and not messagebox.askyesno(
                "Replace Stripe Check",
                "“%s” already has a stripe check.\n\nReplace it?" % pno, parent=win):
            return
        fh, fw = state["frame"].shape[:2]
        if cam["enabled"] and (fw, fh) != (cam["width"], cam["height"]):
            if not messagebox.askyesno(
                    "Resolution Mismatch",
                    "This image is %d×%d but " + cam_name + " is set to %d×%d.\n\n"
                    "The check will refuse frames of a different size, so this part "
                    "will fail on the line until it is re-taught.\n\nSave anyway?"
                    % (fw, fh, cam["width"], cam["height"]), parent=win):
                return
        try:
            check.teach(pno, state["frames"], [
                {"roi": g["roi"], "area": g["area"], "body": g["body"],
                 "colour": g["colour"], "count": g["count"]} for g in groups])
        except (ValueError, OSError) as e:
            messagebox.showerror("Save Failed", str(e), parent=win)
            return
        result["saved"] = pno
        _close()

    def _close():
        alive["v"] = False
        if stream["s"] is not None:
            try:
                stream["s"].release()
            except Exception:
                pass
            stream["s"] = None
        try:
            win.grab_release()
        except Exception:
            pass
        win.destroy()

    btn_capture.configure(command=_capture)
    btn_import.configure(command=_import)
    btn_live.configure(command=lambda: _set_live(True))
    btn_save.configure(command=_save)
    btn_cancel.configure(command=_close)
    cmb_body.bind("<<ComboboxSelected>>", _on_colour)
    cmb_colour.bind("<<ComboboxSelected>>", _on_colour)
    count_var.trace_add("write", _check_count)
    win.protocol("WM_DELETE_WINDOW", _close)
    win.bind("<Escape>", lambda e: _close())
    ent_pno.bind("<KeyRelease>", _refresh_gates)

    # ── Camera bring-up ────────────────────────────────────────────────────
    if cam["enabled"]:
        stream["s"] = camera.acquire(cam["index"], cam["width"], cam["height"])
        view.set_placeholder("Starting camera %d…" % cam["index"])
        _set_live(True)
    else:
        view.set_placeholder("%s is not configured\n\n"
                             "Import a photo of a good part, or set %s up first."
                             % (check.name, cam_name))
        _set_live(False)

    def _tick():
        if not alive["v"]:
            return
        s = stream["s"]
        if live["on"] and s is not None:
            frame = s.latest()
            if frame is not None:
                view.set_image(frame)
            elif not s.is_alive():
                live["on"] = False
                view.set_image(None)
                view.set_placeholder("Camera %d stopped responding" % cam["index"])
                frame_lbl.config(text="CAMERA UNAVAILABLE")
        try:
            win.after(60, _tick)
        except Exception:
            pass

    _paint_buttons()
    _paint_zoom()
    _refresh_all()
    _tick()

    parent.wait_window(win)
    return result["saved"]


def _open_stripe_test(parent, check, part_number):
    """Run the production stripe check on `check`'s camera, or on a still image."""
    from vision_engine.stripes import stripe_check

    win = _dialog(parent, "Stripe Test", 900, 660)
    _dialog_header(win, "Stripe Test — %s" % part_number,
                   "Runs the same check the test cycle uses — on %s, or a "
                   "still image you supply." % check.name.lower())

    foot_in = _dialog_footer(win)

    verdict = tk.Frame(win, bg=ui.SUBTLE, height=54)
    verdict.pack(fill="x")
    verdict.pack_propagate(False)
    verdict_lbl = tk.Label(verdict, text="RUNNING…", bg=ui.SUBTLE, fg=TXT_DIM,
                           font=(FONT, 22, "bold"))
    verdict_lbl.pack(side="left", padx=18)
    verdict_note = tk.Label(verdict, text="", bg=ui.SUBTLE, fg=TXT_DIM,
                            font=(FONT, 11), anchor="e", justify="right")
    verdict_note.pack(side="right", padx=18)

    body = tk.Frame(win, bg=BG)
    body.pack(fill="both", expand=True, padx=14, pady=12)
    body.columnconfigure(0, weight=1)
    body.rowconfigure(0, weight=1)

    view_wrap = tk.Frame(body, bg=LINE)
    view_wrap.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
    view = RoiView(view_wrap, editable=False)
    view.pack(fill="both", expand=True, padx=1, pady=1)
    view.set_placeholder("Capturing…")

    rail = tk.Frame(body, bg=BG, width=260)
    rail.grid(row=0, column=1, sticky="ns")
    rail.pack_propagate(False)

    metrics = _card(rail, "Result", icon="chart")
    metrics.pack(fill="x")
    mb = metrics.body
    m_source = _kv_row(mb, "Source", check.name)
    m_expected = _kv_row(mb, "Expected", "—", mono=True)
    m_found = _kv_row(mb, "Found", "—", mono=True)
    # Several groups make these long, so they wrap rather than run off the card
    for value in (m_expected, m_found):
        value.config(wraplength=140, justify="left")
    m_time = _kv_row(mb, "Time", "—", mono=True)

    hint = tk.Label(rail, text="", bg=BG, fg=TXT_DIM, font=(FONT, 10),
                    wraplength=240, justify="left", anchor="w")
    hint.pack(fill="x", pady=(12, 0))

    btn_close = _btn(foot_in, "Close", BTN_NEUTRAL, font_size=12, pady=8)
    btn_close.pack(side="right")
    btn_rerun = _btn(foot_in, "Run Again", BTN_PRIMARY, font_size=12, pady=8,
                     icon="refresh")
    btn_rerun.pack(side="right", padx=(0, 8))
    btn_source = _btn(foot_in, "Test Image…", BTN_NEUTRAL, font_size=12, pady=8,
                      icon="document")
    btn_source.pack(side="right", padx=(0, 8))

    alive = {"v": True}
    source = {"kind": "camera", "image": None, "label": None}
    busy = {"v": False}
    pending = {"v": False}

    def _paint_verdict(fill):
        verdict.config(bg=fill)
        for w_ in (verdict_lbl, verdict_note):
            w_.config(bg=fill)

    def _run():
        if not alive["v"]:
            return
        if busy["v"]:
            pending["v"] = True
            return
        busy["v"] = True
        verdict_lbl.config(text="RUNNING…", fg=TXT_DIM)
        verdict_note.config(text="")
        _paint_verdict(ui.SUBTLE)
        _set_btn_enabled(btn_rerun, False)

        frame = source["image"] if source["kind"] == "image" else None
        out = {}

        def _work():
            try:
                out["result"] = check.inspect(part_number, frame=frame)
            except Exception as e:
                out["error"] = e

        worker = threading.Thread(target=_work, daemon=True)
        worker.start()

        def _wait():
            if not alive["v"]:
                return
            if worker.is_alive():
                win.after(80, _wait)
                return
            busy["v"] = False
            if pending["v"]:
                pending["v"] = False
                _run()
                return
            _set_btn_enabled(btn_rerun, True)
            if "error" in out:
                verdict_lbl.config(text="ERROR", fg=WARN)
                verdict_note.config(text=str(out["error"]), fg=WARN)
                _paint_verdict(ui.ROW_BAND)
                return
            _show(out["result"])

        _wait()

    def _show(result):
        color = _VERDICT_INK.get(result.judgement, TXT_DIM)
        _paint_verdict(_VERDICT_FILL.get(result.judgement, ui.SUBTLE))
        # A good part reads PASS, as on the test console
        verdict_lbl.config(text="PASS" if result.judgement == "OK" else result.judgement,
                           fg=color)
        verdict_note.config(text=result.error or "Stripes match", fg=color)

        m_source.config(text=check.name if source["kind"] == "camera" else source["label"])
        model = check.load_model(part_number)
        # One group to a line
        m_expected.config(text=stripe_check.describe(model).replace(" + ", " +\n")
                          if model else "—", fg=TXT)
        m_found.config(text=result.seen.replace(" x", " × ").replace(" + ", " +\n")
                       if result.seen else "—", fg=color)
        m_time.config(text="%d ms" % result.processing_time_ms, fg=TXT)

        if result.frame is not None:
            view.set_image(result.frame)
            view.set_outlines(result.stripe_boxes)
            view.set_accent(color)
            view.set_roi(None, notify=False)
            # Each group's cable ROI, in its own verdict's colour
            several = len(result.groups) > 1
            view.set_frames([
                ({"x": g.region[0], "y": g.region[1], "width": g.region[2],
                  "height": g.region[3]},
                 _VERDICT_INK[g.judgement],
                 ("G%d " % n if several else "") + g.seen.replace(" x", " × "))
                for n, g in enumerate(result.groups, start=1) if g.region])
            view.set_hint("Each group was judged in its own cable ROI")
        else:
            view.set_frames([])
            view.set_image(None)
            view.set_placeholder(result.error or "No frame captured")

        if result.judgement == "NG":
            hint.config(
                text="If this part is good, check the lighting and that %s sees "
                     "it from the same distance as when it was taught, then re-teach it "
                     "if it still fails." % check.name.lower(),
                fg=WARN)
        elif result.no_cable:
            hint.config(text="No cable was found in the fixture — place one and run again.",
                        fg=WARN)
        elif result.judgement == "ERROR":
            hint.config(text="The picture couldn't be judged reliably — fix the cause "
                             "above and run again. A part taught with the earlier stripe "
                             "check must be re-taught.",
                        fg=WARN)
        else:
            hint.config(text="", fg=TXT_DIM)

    def _pick_image():
        if source["kind"] == "image":
            # Already testing an image — the button toggles back to the camera.
            source["kind"], source["image"], source["label"] = "camera", None, None
            btn_source.configure(text="Test Image…")
            _run()
            return
        path = filedialog.askopenfilename(
            parent=win, title="Select Test Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")])
        if not path:
            return
        img = _read_image(path)
        if img is None:
            messagebox.showerror("Test Image", "Could not read that image file.", parent=win)
            return
        source["kind"], source["image"], source["label"] = "image", img, os.path.basename(path)
        btn_source.configure(text="Use " + check.name)
        _run()

    def _close():
        alive["v"] = False
        try:
            win.grab_release()
        except Exception:
            pass
        win.destroy()

    btn_rerun.configure(command=_run)
    btn_source.configure(command=_pick_image)
    btn_close.configure(command=_close)
    win.protocol("WM_DELETE_WINDOW", _close)
    win.bind("<Escape>", lambda e: _close())

    _run()
    parent.wait_window(win)


# ═══════════════════════════════════════════════════════════════════════════════
# Measurement: scale, teach and test
# ═══════════════════════════════════════════════════════════════════════════════

class _FrameSource:
    """A dialog's picture: camera live view, Capture and Import.

    `on_frame(frames, label)` gets each picture taken: `frames` captured one
    after another (one for an imported image), the first of them shown.
    """

    def __init__(self, win, view, bar, frame_lbl, cam, cam_name, on_frame, frames=1):
        from vision_engine import camera
        from vision_engine.measurement import measure_check
        self._capture_frames = measure_check.capture_frames
        self.win, self.view, self.frame_lbl = win, view, frame_lbl
        self.cam, self.cam_name, self.on_frame, self.n = cam, cam_name, on_frame, frames
        self.alive = True
        self.live = False
        self.capturing = False
        self.stream = None
        self.btn_capture = _btn(bar, "Capture Frame", BTN_SUCCESS, icon="camera",
                                command=self.capture)
        self.btn_live = _btn(bar, "Live View", BTN_NEUTRAL, icon="play",
                             command=lambda: self.set_live(True))
        self.btn_import = _btn(bar, "Import Image…", BTN_NEUTRAL, icon="document",
                               command=self.import_image)
        if cam["enabled"]:
            self.stream = camera.acquire(cam["index"], cam["width"], cam["height"])
            view.set_placeholder("Starting camera %d…" % cam["index"])
        else:
            view.set_placeholder("%s is not configured\n\nImport a photo it took, or set "
                                 "it up first." % cam_name.capitalize())
        self.set_live(self.stream is not None)
        self._tick()

    def set_live(self, on):
        self.live = on and self.stream is not None
        if self.live:
            self.view.set_editable(False)
            self.view.set_hint("")
            self.frame_lbl.config(text="LIVE  ·  camera %d" % self.cam["index"])
        for b in (self.btn_capture, self.btn_live, self.btn_import):
            b.pack_forget()
        if self.stream is not None:
            self.btn_capture.pack(side="left")
            self.btn_live.pack(side="left", padx=(8, 0))
            _set_btn_enabled(self.btn_live, not self.live)
            self.btn_import.pack(side="left", padx=(8, 0))
        else:
            self.btn_import.pack(side="left")

    def _use(self, frames, label):
        self.set_live(False)
        img = frames[0]
        self.view.set_image(img)
        self.view.set_editable(True)
        short = label if len(label) <= 24 else label[:21] + "…"
        self.frame_lbl.config(text="%s  ·  %d x %d" % (short, img.shape[1], img.shape[0]))
        self.on_frame(frames, label)

    def capture(self):
        """Take the frames on a worker thread: a camera just opened waits for
        its exposure to settle first, and the live view keeps running meanwhile."""
        if self.stream is None or self.capturing:
            return
        self.capturing = True
        stream, result = self.stream, {}
        worker = threading.Thread(
            target=lambda: result.update(frames=self._capture_frames(stream, self.n)),
            daemon=True)
        worker.start()
        self.win.config(cursor="watch")
        self.btn_capture.configure(text="Capturing…")
        for b in (self.btn_capture, self.btn_live, self.btn_import):
            _set_btn_enabled(b, False)

        def _wait():
            if not self.alive:
                return
            if worker.is_alive():
                self.win.after(30, _wait)
                return
            self.capturing = False
            self.win.config(cursor="")
            self.btn_capture.configure(text="Capture Frame")
            _set_btn_enabled(self.btn_capture, True)
            _set_btn_enabled(self.btn_import, True)
            self.set_live(self.live)
            frames = result.get("frames")
            if not frames:
                messagebox.showwarning("Capture", "No frame from %s yet." % self.cam_name,
                                       parent=self.win)
                return
            self._use(frames, "camera %d" % self.cam["index"])

        _wait()

    def import_image(self):
        path = filedialog.askopenfilename(
            parent=self.win, title="Select Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")])
        if not path:
            return
        img = _read_image(path)
        if img is None:
            messagebox.showerror("Import", "Could not read that image file.", parent=self.win)
            return
        self._use([img], os.path.basename(path))

    def _tick(self):
        if not self.alive:
            return
        s = self.stream
        if self.live and s is not None:
            frame = s.latest()
            if frame is not None:
                self.view.set_image(frame)
            elif not s.is_alive():
                self.live = False
                self.view.set_image(None)
                self.view.set_placeholder("Camera %d stopped responding" % self.cam["index"])
                self.frame_lbl.config(text="CAMERA UNAVAILABLE")
        try:
            self.win.after(60, self._tick)
        except Exception:
            pass

    def close(self):
        self.alive = False
        if self.stream is not None:
            try:
                self.stream.release()
            except Exception:
                pass
            self.stream = None


def _zoomable_view(left, on_change):
    """A zoomable RoiView with a banner above it, a bar for the picture's
    buttons and a zoom bar below. Returns (view, banner, bar, frame_lbl)."""
    left.rowconfigure(0, weight=1)
    left.columnconfigure(0, weight=1)
    view_wrap = tk.Frame(left, bg=LINE)
    view_wrap.grid(row=0, column=0, sticky="nsew")
    view = RoiView(view_wrap, on_change=on_change, zoomable=True,
                   on_zoom=lambda z: _paint_zoom())
    banner = tk.Label(view_wrap, text="", bg=ui.SUBTLE, fg=TXT, anchor="w",
                      font=(FONT, 13, "bold"), padx=12, pady=8)
    banner.pack(fill="x", padx=1, pady=(1, 0))
    view.pack(fill="both", expand=True, padx=1, pady=1)

    bar = tk.Frame(left, bg=BG)
    bar.grid(row=1, column=0, sticky="ew", pady=(8, 0))
    zoom_bar = tk.Frame(left, bg=BG)
    zoom_bar.grid(row=2, column=0, sticky="ew", pady=(6, 0))
    tk.Label(zoom_bar, text="Zoom", bg=BG, fg=TXT_DIM, font=(FONT, 11)).pack(side="left")
    btn_out = _btn(zoom_bar, "−", BTN_NEUTRAL, width=34, pady=2,
                   command=lambda: view.zoom_by(1 / RoiView.ZOOM_STEP))
    btn_out.pack(side="left", padx=(8, 0))
    zoom_lbl = tk.Label(zoom_bar, text="1.0×", bg=BG, fg=TXT, width=6,
                        font=(MONO, 11, "bold"))
    zoom_lbl.pack(side="left", padx=4)
    btn_in = _btn(zoom_bar, "+", BTN_NEUTRAL, width=34, pady=2,
                  command=lambda: view.zoom_by(RoiView.ZOOM_STEP))
    btn_in.pack(side="left")
    btn_fit = _btn(zoom_bar, "Fit", BTN_NEUTRAL, pady=2, command=lambda: view.zoom_fit())
    btn_fit.pack(side="left", padx=(8, 0))
    frame_lbl = tk.Label(zoom_bar, text="", bg=BG, fg=TXT_DIM, font=(MONO, 11))
    frame_lbl.pack(side="right")

    def _paint_zoom():
        z = view.get_zoom()
        zoom_lbl.config(text="%.1f×" % z)
        _set_btn_enabled(btn_out, z > 1.0)
        _set_btn_enabled(btn_in, z < RoiView.MAX_ZOOM)
        _set_btn_enabled(btn_fit, z > 1.0)

    _paint_zoom()
    return view, banner, bar, frame_lbl


def _rail_note(parent_, text, fg=TXT_FAINT):
    lbl = tk.Label(parent_, text=text, bg=BG, fg=fg, font=(FONT, 10),
                   wraplength=270, justify="left", anchor="w")
    lbl.pack(fill="x")
    return lbl


def _size_mismatch_ok(win, cam, cam_name, frame):
    """True unless the picture's size differs from the camera's and the
    operator declines to go on."""
    fh, fw = frame.shape[:2]
    if not cam["enabled"] or (fw, fh) == (cam["width"], cam["height"]):
        return True
    return messagebox.askyesno(
        "Resolution Mismatch",
        "This image is %d×%d but %s is set to %d×%d.\n\nThe measurement will refuse "
        "frames of a different size until this is done again at %d×%d.\n\nSave anyway?"
        % (fw, fh, cam_name, cam["width"], cam["height"], cam["width"], cam["height"]),
        parent=win)


def _open_measure_scale(parent, check):
    """Set `check`'s camera scale from a known length on a ruler in the
    picture (a measure_check.MeasureCheck). Returns True if it was saved."""
    if not _cv2_ok or not _pil_ok:
        messagebox.showerror("Vision", "OpenCV and Pillow are required.", parent=parent)
        return False

    cam = _load_cam_cfg(check.source)
    cam_name = check.name.lower()
    previous = check.load_scale()

    win = _dialog(parent, "Calibrate Scale", 1120, 720)
    _dialog_header(win, "Calibrate Scale — %s" % check.name,
                   "Mark a known length on the ruler lying beside the cable, at the "
                   "cable's height.")
    state = {"frame": None, "box": None}
    result = {"saved": False}

    foot_in = _dialog_footer(win)
    checklist = _checklist(foot_in)
    checklist.pack(side="left")
    btn_save = _btn(foot_in, "Save", BTN_SUCCESS, font_size=12, pady=8, icon="check")
    btn_save.pack(side="right")
    btn_cancel = _btn(foot_in, "Cancel", BTN_NEUTRAL, font_size=12, pady=8)
    btn_cancel.pack(side="right", padx=(0, 8))

    body = tk.Frame(win, bg=BG)
    body.pack(fill="both", expand=True, padx=14, pady=12)
    body.columnconfigure(0, weight=1)
    body.rowconfigure(0, weight=1)
    left = tk.Frame(body, bg=BG)
    left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
    view, banner, bar, frame_lbl = _zoomable_view(left, lambda r, final: _box_changed(r, final))

    rail_scroll = ui.scrollable(body, bg=BG)
    rail_scroll.configure(width=340)
    rail_scroll.grid(row=0, column=1, sticky="ns")
    rail_scroll.grid_propagate(False)
    rail = rail_scroll.body

    s1, b1 = _step(rail, 1, "Ruler in view")
    _rail_note(s1, "Lay the ruler flat beside the cable, at the same height as the cable, "
                   "and capture it. A ruler higher or lower than the cable gives a wrong "
                   "scale.")
    s2, b2 = _step(rail, 2, "Mark the length")
    _rail_note(s2, "Draw a box along the ruler whose long side runs from one mark to "
                   "another, e.g. 0 to 100 mm. Zoom in with the mouse wheel to put both "
                   "ends exactly on the marks; the longer the stretch, the better.")
    px_lbl = tk.Label(s2, text="—", bg=BG, fg=TXT_DIM, font=(MONO, 12, "bold"), anchor="w")
    px_lbl.pack(fill="x", pady=(6, 0))
    s3, b3 = _step(rail, 3, "Its length")
    row = tk.Frame(s3, bg=BG)
    row.pack(fill="x")
    mm_var = tk.StringVar(value=("%g" % previous["length_mm"]) if previous else "100")
    ttk.Entry(row, textvariable=mm_var, width=10, font=(FONT, 12)).pack(side="left")
    tk.Label(row, text="mm", bg=BG, fg=TXT_DIM, font=(FONT, 11)).pack(side="left", padx=6)
    scale_lbl = tk.Label(s3, text="—", bg=BG, fg=TXT, font=(FONT, 16, "bold"), anchor="w")
    scale_lbl.pack(fill="x", pady=(8, 0))
    if previous:
        _rail_note(s3, "Now %.4f mm per pixel, set at %d x %d. Parts taught already keep "
                       "their tolerances; check them with Run Test afterwards."
                   % ((previous["mm_per_px"],) + tuple(previous["frame_size"])), WARN)

    def _mm():
        try:
            v = float(mm_var.get().replace(",", "."))
        except ValueError:
            return None
        return v if v > 0 else None

    def _refresh(*_a):
        box, mm = state["box"], _mm()
        length = max(box["width"], box["height"]) if box else None
        px_lbl.config(text="%d px long" % length if box else "—")
        if box and mm:
            scale_lbl.config(text="%.4f mm / px" % (mm / length),
                             fg=WARN if length < 50 else TXT)
        else:
            scale_lbl.config(text="—", fg=TXT)
        gates = {"Ruler": state["frame"] is not None, "Length marked": box is not None,
                 "Length in mm": mm is not None}
        checklist.config(text="   ".join(("✓ " if ok else "○ ") + n for n, ok in gates.items()))
        _set_btn_enabled(btn_save, all(gates.values()))
        for badge, ok in zip((b1, b2, b3), gates.values()):
            badge.config(bg=OK_GREEN if ok else ui.SUBTLE, fg=ui.TEXT_ON_DARK if ok else TXT)
        if state["frame"] is None:
            banner.config(text="Capture the ruler beside the cable")
        elif box is None:
            banner.config(text="Draw a box from one ruler mark to another")
        elif mm is None:
            banner.config(text="Type the length the box spans, in mm")
        else:
            banner.config(text="Check the ends are on the marks, then Save")

    def _box_changed(roi, final=True):
        state["box"] = roi
        if final:
            _refresh()

    def _on_frame(frames, label):
        state["frame"] = frames[0]
        h, w = frames[0].shape[:2]
        if state["box"] is None and previous and tuple(previous["frame_size"]) == (w, h):
            view.set_roi(previous["box"])
        _refresh()

    source = _FrameSource(win, view, bar, frame_lbl, cam, cam_name, _on_frame)

    def _save():
        if state["frame"] is None or state["box"] is None or _mm() is None:
            return
        if not _size_mismatch_ok(win, cam, cam_name, state["frame"]):
            return
        h, w = state["frame"].shape[:2]
        try:
            check.save_scale(state["box"], _mm(), (w, h))
        except (ValueError, OSError) as e:
            messagebox.showerror("Save Failed", str(e), parent=win)
            return
        result["saved"] = True
        _close()

    def _close():
        source.close()
        try:
            win.grab_release()
        except Exception:
            pass
        win.destroy()

    mm_var.trace_add("write", _refresh)
    btn_save.configure(command=_save)
    btn_cancel.configure(command=_close)
    win.protocol("WM_DELETE_WINDOW", _close)
    win.bind("<Escape>", lambda e: _close())
    _refresh()
    parent.wait_window(win)
    return result["saved"]


def _open_measure_teach(parent, check, part_number=None):
    """Teach or re-teach one part's measurement on `check`'s camera (a
    measure_check.MeasureCheck). Returns the saved part number, or None."""
    if not _cv2_ok or not _pil_ok:
        messagebox.showerror("Vision", "OpenCV and Pillow are required to teach a part.",
                             parent=parent)
        return None
    from engine import Recipe
    from vision_engine.measurement import measure_check

    if check.load_scale() is None:
        messagebox.showinfo("Teach Measurement",
                            "%s has no scale yet.\n\nCalibrate it first, with the ruler "
                            "beside the cable." % check.name, parent=parent)
        return None

    cam = _load_cam_cfg(check.source)
    cam_name = check.name.lower()
    existing_parts = set(check.taught_parts())
    reteach = part_number is not None
    previous = check.load_model(part_number) if reteach else None
    prev_recipe = measure_check.recipe_of(previous) if previous else None

    win = _dialog(parent, "Teach Measurement", 1120, 760)
    _dialog_header(
        win, "Re-teach measurement — “%s”" % part_number if reteach else "Teach Measurement",
        "Capture a good part on %s, draw its cable box and type the tolerances from the "
        "drawing." % cam_name)

    alive = {"v": True}
    # The frames being taught from, the cable box, and the last measurement
    state = {"frames": None, "box": None, "result": None, "busy": False, "seq": 0}
    out = {"saved": None}

    foot_in = _dialog_footer(win)
    checklist = _checklist(foot_in)
    checklist.pack(side="left")
    btn_save = _btn(foot_in, "Save", BTN_SUCCESS, font_size=12, pady=8, icon="check")
    btn_save.pack(side="right")
    btn_cancel = _btn(foot_in, "Cancel", BTN_NEUTRAL, font_size=12, pady=8)
    btn_cancel.pack(side="right", padx=(0, 8))

    body = tk.Frame(win, bg=BG)
    body.pack(fill="both", expand=True, padx=14, pady=12)
    body.columnconfigure(0, weight=1)
    body.rowconfigure(0, weight=1)
    left = tk.Frame(body, bg=BG)
    left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
    view, banner, bar, frame_lbl = _zoomable_view(left, lambda r, final: _box_changed(r, final))

    rail_scroll = ui.scrollable(body, bg=BG)
    rail_scroll.configure(width=360)
    rail_scroll.grid(row=0, column=1, sticky="ns")
    rail_scroll.grid_propagate(False)
    rail = rail_scroll.body

    s1, b1 = _step(rail, 1, "Part number")
    # The model master is fetched while the dialog is already open (see the end)
    ent_pno = _PnoField(s1, None, loading=True)
    ent_pno.pack(fill="x", ipady=5)
    pno_note = _rail_note(s1, "")
    master_note = _rail_note(s1, "Loading part numbers from the model master…")
    if reteach:
        ent_pno.set(part_number)
        ent_pno.lock()
        pno_note.config(text="Saving replaces this part's measurement.", fg=WARN)
    else:
        ent_pno.focus_set()

    def _master_loaded(master_parts):
        if not alive["v"]:
            return
        if master_parts is None:
            master_note.config(text="Could not reach the model master — a typed value "
                                    "won't be checked against it.", fg=WARN)
        else:
            master_note.pack_forget()
        _refresh()

    s2, b2 = _step(rail, 2, "Good part")
    _rail_note(s2, "Put a good part in the fixture and capture it, or import a photo "
                   "taken by %s." % cam_name)

    s3, b3 = _step(rail, 3, "Cable box")
    _rail_note(s3, "Draw a box along the cable from a little before the fitting to past "
                   "the foam pad. The cable must lie in the same place on every part, "
                   "give or take a little.")
    side_row = tk.Frame(s3, bg=BG)
    side_row.pack(fill="x", pady=(6, 0))
    tk.Label(side_row, text="Fitting at the", bg=BG, fg=TXT_DIM,
             font=(FONT, 11)).pack(side="left")
    side_var = tk.StringVar(value=previous["fitting_side"] if previous else "left")
    ttk.Combobox(side_row, textvariable=side_var, state="readonly",
                 values=list(measure_check.SIDES), width=8,
                 font=(FONT, 11)).pack(side="left", padx=6)
    tk.Label(side_row, text="end", bg=BG, fg=TXT_DIM, font=(FONT, 11)).pack(side="left")

    s4, b4 = _step(rail, 4, "Tolerances (mm)")
    _rail_note(s4, "From the part's drawing, not from what the camera measures.")
    grid = tk.Frame(s4, bg=BG)
    grid.pack(fill="x", pady=(6, 0))
    for c, text in enumerate(("", "Nominal", "− tol", "+ tol")):
        tk.Label(grid, text=text, bg=BG, fg=TXT_DIM, font=(FONT, 10)).grid(
            row=0, column=c, sticky="w", padx=(0, 6))
    tol_vars = {}
    defaults = {"a": ("", "0.5", "0.5"), "b": ("", "0.5", "0.5")}
    for r, (key, label) in enumerate((("a", "A"), ("b", "B")), start=1):
        if prev_recipe:
            vals = tuple("%g" % getattr(prev_recipe, "%s_%s" % (key, f))
                         for f in ("nominal", "tol_minus", "tol_plus"))
        else:
            vals = defaults[key]
        tk.Label(grid, text=label, bg=BG, fg=TXT, font=(FONT, 12, "bold")).grid(
            row=r, column=0, sticky="w", padx=(0, 6), pady=2)
        for c, (field, val) in enumerate(zip(("nominal", "tol_minus", "tol_plus"), vals),
                                         start=1):
            var = tk.StringVar(value=val)
            ttk.Entry(grid, textvariable=var, width=8 if c == 1 else 6,
                      font=(FONT, 11)).grid(row=r, column=c, sticky="w", padx=(0, 6), pady=2)
            tol_vars["%s_%s" % (key, field)] = var
    foam_row = tk.Frame(s4, bg=BG)
    foam_row.pack(fill="x", pady=(8, 0))
    tk.Label(foam_row, text="Foam pad", bg=BG, fg=TXT_DIM, font=(FONT, 11)).pack(side="left")
    foam_var = tk.StringVar(value=str(prev_recipe.foam_index if prev_recipe else 1))
    ttk.Spinbox(foam_row, from_=1, to=5, width=4, textvariable=foam_var, state="readonly",
                font=(FONT, 11)).pack(side="left", padx=6)
    tk.Label(foam_row, text="counted from the fitting", bg=BG, fg=TXT_DIM,
             font=(FONT, 10)).pack(side="left")

    s5, b5 = _step(rail, 5, "Measured on this part")
    meas_a = tk.Label(s5, text="A  —", bg=BG, fg=TXT_DIM, font=(MONO, 16, "bold"), anchor="w")
    meas_a.pack(fill="x")
    meas_b = tk.Label(s5, text="B  —", bg=BG, fg=TXT_DIM, font=(MONO, 16, "bold"), anchor="w")
    meas_b.pack(fill="x")
    meas_note = _rail_note(s5, "")

    # ── Behaviour ──────────────────────────────────────────────────────────

    def _float(var):
        try:
            return float(var.get().replace(",", "."))
        except ValueError:
            return None

    def _limits():
        """The tolerances typed, as a dict of floats, or None if any is missing."""
        vals = {k: _float(v) for k, v in tol_vars.items()}
        if any(v is None for v in vals.values()):
            return None
        if vals["a_nominal"] <= 0 or vals["b_nominal"] <= 0 or any(
                vals[k] < 0 for k in vals if "tol" in k):
            return None
        return vals

    def _recipe():
        r = Recipe(ent_pno.get().strip() or "?", foam_index=int(foam_var.get() or 1))
        for k, v in (_limits() or {}).items():
            setattr(r, k, v)
        return r

    def _within(value, nominal, minus, plus):
        return nominal - minus <= value <= nominal + plus

    def _paint_measured():
        res = state["result"]
        lim = _limits()
        if state["busy"]:
            meas_note.config(text="Measuring…", fg=TXT_DIM)
            return
        if res is None:
            for lbl, n in ((meas_a, "A"), (meas_b, "B")):
                lbl.config(text="%s  —" % n, fg=TXT_DIM)
            meas_note.config(text="Measured as soon as the cable box is drawn.", fg=TXT_FAINT)
            return
        if res.judgement == "ERROR":
            for lbl, n in ((meas_a, "A"), (meas_b, "B")):
                lbl.config(text="%s  —" % n, fg=WARN)
            meas_note.config(text=res.error or "Could not measure", fg=WARN)
            return
        bad = []
        for lbl, n, value in ((meas_a, "A", res.a_mm), (meas_b, "B", res.b_mm)):
            k = n.lower()
            ok = None if lim is None else _within(
                value, lim[k + "_nominal"], lim[k + "_tol_minus"], lim[k + "_tol_plus"])
            lbl.config(text="%s  %.2f mm" % (n, value),
                       fg=TXT if ok is None else OK_GREEN if ok else NG_RED)
            if ok is False:
                bad.append(n)
        if lim is None:
            meas_note.config(text="Type the tolerances to judge it.", fg=TXT_FAINT)
        elif bad:
            meas_note.config(text="%s outside the tolerances: this good part would fail. "
                                  "Check the cable box, the foam pad number and the scale."
                                  % " and ".join(bad), fg=NG_RED)
        else:
            meas_note.config(text="Within the tolerances (%d ms)." % res.processing_time_ms,
                             fg=OK_GREEN)

    def _gates():
        res = state["result"]
        return {
            "Part number": bool(ent_pno.get().strip()),
            "Good part": state["frames"] is not None,
            "Cable box": state["box"] is not None,
            "Tolerances": _limits() is not None,
            "Measured": res is not None and res.judgement != "ERROR" and not state["busy"],
        }

    def _refresh(*_a):
        if not alive["v"]:
            return
        gates = _gates()
        checklist.config(text="   ".join(("✓ " if ok else "○ ") + n for n, ok in gates.items()))
        _set_btn_enabled(btn_save, all(gates.values()))
        for badge, ok in zip((b1, b2, b3, b4, b5), gates.values()):
            badge.config(bg=OK_GREEN if ok else ui.SUBTLE, fg=ui.TEXT_ON_DARK if ok else TXT)
        if not reteach:
            pno = ent_pno.get().strip()
            if pno and pno in existing_parts:
                pno_note.config(text="“%s” already has a measurement — saving replaces it."
                                     % pno, fg=WARN)
            else:
                pno_note.config(text="", fg=TXT_FAINT)
        if state["frames"] is None:
            banner.config(text="Capture a good part")
        elif state["box"] is None:
            banner.config(text="Draw the cable box: from before the fitting to past the foam")
        elif not gates["Tolerances"]:
            banner.config(text="Type A's and B's nominal and tolerances")
        elif not gates["Measured"]:
            banner.config(text="Measuring…" if state["busy"] else
                          "Not measured — adjust the cable box or the fitting end")
        else:
            banner.config(text="Check the edges found on the picture, then Save")
        _paint_measured()

    def _show_measured(result):
        state["result"] = result
        frame = state["frames"][0] if state["frames"] else None
        if frame is not None:
            view.set_image(result.draw(frame) if result is not None else frame)
        _refresh()

    def _measure():
        """Measure the frames along the cable box, on a worker thread."""
        state["seq"] += 1
        seq = state["seq"]
        if state["frames"] is None or state["box"] is None:
            state["busy"] = False
            _show_measured(None)
            return
        state["busy"] = True
        state["result"] = None
        frames, box, side, recipe = state["frames"], dict(state["box"]), side_var.get(), _recipe()
        res = {}

        def _work():
            res["r"] = check.measure(frames, box, side, recipe)

        worker = threading.Thread(target=_work, daemon=True)
        worker.start()

        def _wait():
            if not alive["v"]:
                return
            if worker.is_alive():
                win.after(60, _wait)
                return
            if seq != state["seq"]:
                return      # a newer measurement is on its way
            state["busy"] = False
            _show_measured(res.get("r"))

        _refresh()
        _wait()

    def _box_changed(roi, final=True):
        state["box"] = roi
        if final:
            _measure()

    def _on_frame(frames, label):
        state["frames"] = frames
        h, w = frames[0].shape[:2]
        if (state["box"] is None and previous
                and tuple(previous["frame_size"]) == (w, h)):
            view.set_roi(previous["box"], notify=False)
            state["box"] = dict(previous["box"])
        _measure()

    source = _FrameSource(win, view, bar, frame_lbl, cam, cam_name, _on_frame,
                          frames=measure_check.FRAMES)

    def _save():
        if not all(_gates().values()):
            return
        pno = ent_pno.get().strip()
        if not reteach and pno in existing_parts and not messagebox.askyesno(
                "Replace Measurement",
                "“%s” already has a measurement.\n\nReplace it?" % pno, parent=win):
            return
        lim = _limits()
        res = state["result"]
        out_of = [n for n, v in (("A", res.a_mm), ("B", res.b_mm))
                  if not _within(v, lim[n.lower() + "_nominal"], lim[n.lower() + "_tol_minus"],
                                 lim[n.lower() + "_tol_plus"])]
        if out_of and not messagebox.askyesno(
                "Outside Tolerance",
                "This good part measures %s outside the tolerances typed.\n\nEvery part "
                "like it will fail on the line. Save anyway?" % " and ".join(out_of),
                parent=win):
            return
        if not _size_mismatch_ok(win, cam, cam_name, state["frames"][0]):
            return
        try:
            check.teach(pno, state["frames"], state["box"], side_var.get(), _recipe())
        except (ValueError, OSError) as e:
            messagebox.showerror("Save Failed", str(e), parent=win)
            return
        out["saved"] = pno
        _close()

    def _close():
        alive["v"] = False
        source.close()
        try:
            win.grab_release()
        except Exception:
            pass
        win.destroy()

    for var in tol_vars.values():
        var.trace_add("write", _refresh)
    side_var.trace_add("write", lambda *_a: _measure())
    foam_var.trace_add("write", lambda *_a: _measure())
    ent_pno.bind("<KeyRelease>", _refresh)
    btn_save.configure(command=_save)
    btn_cancel.configure(command=_close)
    win.protocol("WM_DELETE_WINDOW", _close)
    win.bind("<Escape>", lambda e: _close())
    _refresh()
    ent_pno.load_in_background(win, _master_loaded)
    parent.wait_window(win)
    return out["saved"]


def _open_measure_test(parent, check, part_number):
    """Run the production measurement on `check`'s camera, or on a still image."""
    win = _dialog(parent, "Measurement Test", 900, 660)
    _dialog_header(win, "Measurement Test — %s" % part_number,
                   "Runs the same measurement the test cycle uses — on %s, or a "
                   "still image you supply." % check.name.lower())
    foot_in = _dialog_footer(win)

    verdict = tk.Frame(win, bg=ui.SUBTLE, height=54)
    verdict.pack(fill="x")
    verdict.pack_propagate(False)
    verdict_lbl = tk.Label(verdict, text="RUNNING…", bg=ui.SUBTLE, fg=TXT_DIM,
                           font=(FONT, 22, "bold"))
    verdict_lbl.pack(side="left", padx=18)
    verdict_note = tk.Label(verdict, text="", bg=ui.SUBTLE, fg=TXT_DIM,
                            font=(FONT, 11), anchor="e", justify="right", wraplength=520)
    verdict_note.pack(side="right", padx=18)

    body = tk.Frame(win, bg=BG)
    body.pack(fill="both", expand=True, padx=14, pady=12)
    body.columnconfigure(0, weight=1)
    body.rowconfigure(0, weight=1)
    view_wrap = tk.Frame(body, bg=LINE)
    view_wrap.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
    view = RoiView(view_wrap, editable=False, zoomable=True)
    view.pack(fill="both", expand=True, padx=1, pady=1)
    view.set_placeholder("Capturing…")

    rail = tk.Frame(body, bg=BG, width=260)
    rail.grid(row=0, column=1, sticky="ns")
    rail.pack_propagate(False)
    metrics = _card(rail, "Result", icon="chart")
    metrics.pack(fill="x")
    mb = metrics.body
    m_source = _kv_row(mb, "Source", check.name)
    m_a = _kv_row(mb, "A", "—", mono=True)
    m_a_lim = _kv_row(mb, "A limits", "—", mono=True)
    m_b = _kv_row(mb, "B", "—", mono=True)
    m_b_lim = _kv_row(mb, "B limits", "—", mono=True)
    m_time = _kv_row(mb, "Time", "—", mono=True)
    hint = tk.Label(rail, text="", bg=BG, fg=TXT_DIM, font=(FONT, 10),
                    wraplength=240, justify="left", anchor="w")
    hint.pack(fill="x", pady=(12, 0))

    btn_close = _btn(foot_in, "Close", BTN_NEUTRAL, font_size=12, pady=8)
    btn_close.pack(side="right")
    btn_rerun = _btn(foot_in, "Run Again", BTN_PRIMARY, font_size=12, pady=8, icon="refresh")
    btn_rerun.pack(side="right", padx=(0, 8))
    btn_source = _btn(foot_in, "Test Image…", BTN_NEUTRAL, font_size=12, pady=8,
                      icon="document")
    btn_source.pack(side="right", padx=(0, 8))

    alive = {"v": True}
    source = {"kind": "camera", "image": None, "label": None}
    busy = {"v": False}
    pending = {"v": False}

    def _paint_verdict(fill):
        verdict.config(bg=fill)
        for w_ in (verdict_lbl, verdict_note):
            w_.config(bg=fill)

    def _run():
        if not alive["v"]:
            return
        if busy["v"]:
            pending["v"] = True
            return
        busy["v"] = True
        verdict_lbl.config(text="RUNNING…", fg=TXT_DIM)
        verdict_note.config(text="")
        _paint_verdict(ui.SUBTLE)
        _set_btn_enabled(btn_rerun, False)
        frame = source["image"] if source["kind"] == "image" else None
        out = {}

        def _work():
            try:
                out["result"] = check.inspect(part_number, frame=frame)
            except Exception as e:
                out["error"] = e

        worker = threading.Thread(target=_work, daemon=True)
        worker.start()

        def _wait():
            if not alive["v"]:
                return
            if worker.is_alive():
                win.after(80, _wait)
                return
            busy["v"] = False
            if pending["v"]:
                pending["v"] = False
                _run()
                return
            _set_btn_enabled(btn_rerun, True)
            if "error" in out:
                verdict_lbl.config(text="ERROR", fg=WARN)
                verdict_note.config(text=str(out["error"]), fg=WARN)
                _paint_verdict(ui.ROW_BAND)
                return
            _show(out["result"])

        _wait()

    def _show(result):
        color = _VERDICT_INK.get(result.judgement, TXT_DIM)
        _paint_verdict(_VERDICT_FILL.get(result.judgement, ui.SUBTLE))
        verdict_lbl.config(text="PASS" if result.judgement == "OK" else result.judgement,
                           fg=color)
        verdict_note.config(text=result.error or "A and B within tolerance", fg=color)
        m_source.config(text=check.name if source["kind"] == "camera" else source["label"])
        for lbl, value, ok in ((m_a, result.a_mm, result.a_ok), (m_b, result.b_mm, result.b_ok)):
            lbl.config(text="—" if value is None else "%.2f mm" % value,
                       fg=TXT if ok is None else OK_GREEN if ok else NG_RED)
        for lbl, lim in ((m_a_lim, result.a_limits), (m_b_lim, result.b_limits)):
            lbl.config(text="—" if lim is None else "%.2f – %.2f" % lim, fg=TXT)
        m_time.config(text="%d ms" % result.processing_time_ms, fg=TXT)
        drawn = result.draw()
        if drawn is not None:
            view.set_image(drawn)
            view.set_hint("A: fitting start to foam start  ·  B: foam pad length")
        else:
            view.set_image(None)
            view.set_placeholder(result.error or "No frame captured")
        if result.judgement == "NG":
            hint.config(text="If this part is good, check that it lies where it was taught "
                             "and that the camera hasn't moved, then calibrate the scale "
                             "again or re-teach it.", fg=WARN)
        elif result.judgement == "ERROR":
            hint.config(text="The cable couldn't be measured — check it lies inside its "
                             "cable box, with the fitting at the taught end, and that the "
                             "light shows the foam pad clearly.", fg=WARN)
        else:
            hint.config(text="", fg=TXT_DIM)

    def _pick_image():
        if source["kind"] == "image":
            source["kind"], source["image"], source["label"] = "camera", None, None
            btn_source.configure(text="Test Image…")
            _run()
            return
        path = filedialog.askopenfilename(
            parent=win, title="Select Test Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")])
        if not path:
            return
        img = _read_image(path)
        if img is None:
            messagebox.showerror("Test Image", "Could not read that image file.", parent=win)
            return
        source["kind"], source["image"], source["label"] = "image", img, os.path.basename(path)
        btn_source.configure(text="Use " + check.name)
        _run()

    def _close():
        alive["v"] = False
        try:
            win.grab_release()
        except Exception:
            pass
        win.destroy()

    btn_rerun.configure(command=_run)
    btn_source.configure(command=_pick_image)
    btn_close.configure(command=_close)
    win.protocol("WM_DELETE_WINDOW", _close)
    win.bind("<Escape>", lambda e: _close())
    _run()
    parent.wait_window(win)


# ═══════════════════════════════════════════════════════════════════════════════
# Optical measurement: calibration, teach and test
# ═══════════════════════════════════════════════════════════════════════════════

# The two boxes of an optical teach, and how each is drawn while the other is edited
_OPTICAL_BOXES = {"area": ("Inspection area", "AREA", OK_GREEN),
                  "cap": ("Cap", "CAP", ui.ACCENT_FILL)}


def _open_optical_scale(parent, check):
    """Calibrate `check`'s camera (an optical_check.OpticalCheck) from a ruler
    in the picture. Returns True if it was saved."""
    if not _cv2_ok or not _pil_ok:
        messagebox.showerror("Vision", "OpenCV and Pillow are required.", parent=parent)
        return False
    from vision_engine.optical import optical_check

    cam = _load_cam_cfg(check.source)
    cam_name = check.name.lower()
    previous = check.load_scale()

    win = _dialog(parent, "Calibrate Optical Measurement", 1120, 720)
    _dialog_header(win, "Calibrate Optical Measurement — %s" % check.name,
                   "Draw a box along the ruler lying beside the cable, at the cable's height.")
    state = {"frame": None, "box": None, "found": None, "why": None}
    result = {"saved": False}

    foot_in = _dialog_footer(win)
    checklist = _checklist(foot_in)
    checklist.pack(side="left")
    btn_save = _btn(foot_in, "Save", BTN_SUCCESS, font_size=12, pady=8, icon="check")
    btn_save.pack(side="right")
    btn_cancel = _btn(foot_in, "Cancel", BTN_NEUTRAL, font_size=12, pady=8)
    btn_cancel.pack(side="right", padx=(0, 8))

    body = tk.Frame(win, bg=BG)
    body.pack(fill="both", expand=True, padx=14, pady=12)
    body.columnconfigure(0, weight=1)
    body.rowconfigure(0, weight=1)
    left = tk.Frame(body, bg=BG)
    left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
    view, banner, bar, frame_lbl = _zoomable_view(left, lambda r, final: _box_changed(r, final))

    rail_scroll = ui.scrollable(body, bg=BG)
    rail_scroll.configure(width=340)
    rail_scroll.grid(row=0, column=1, sticky="ns")
    rail_scroll.grid_propagate(False)
    rail = rail_scroll.body

    s1, b1 = _step(rail, 1, "Ruler in view")
    _rail_note(s1, "Lay the ruler flat beside the cable, at the same height as the cable, "
                   "and capture it. A ruler higher or lower than the cable gives a wrong "
                   "scale.")
    s2, b2 = _step(rail, 2, "Mark the ruler")
    method_var = tk.StringVar(value=previous["method"] if previous else "length")
    ttk.Radiobutton(s2, text="Known length",
                    variable=method_var, value="length").pack(anchor="w")
    ttk.Radiobutton(s2, text="Find the ruler marks",
                    variable=method_var, value="ruler").pack(anchor="w", pady=(2, 6))
    method_note = _rail_note(s2, "")
    px_lbl = tk.Label(s2, text="—", bg=BG, fg=TXT_DIM, font=(MONO, 12, "bold"), anchor="w")
    px_lbl.pack(fill="x", pady=(6, 0))
    s3, b3 = _step(rail, 3, "Millimetres")
    row = tk.Frame(s3, bg=BG)
    row.pack(fill="x")
    value_lbl = tk.Label(row, text="", bg=BG, fg=TXT_DIM, font=(FONT, 11))
    value_lbl.pack(side="left")
    mm_var = tk.StringVar(value=("%g" % previous["value_mm"]) if previous else "100")
    ttk.Entry(row, textvariable=mm_var, width=8, font=(FONT, 12)).pack(side="left", padx=6)
    tk.Label(row, text="mm", bg=BG, fg=TXT_DIM, font=(FONT, 11)).pack(side="left")
    scale_lbl = tk.Label(s3, text="—", bg=BG, fg=TXT, font=(FONT, 16, "bold"), anchor="w")
    scale_lbl.pack(fill="x", pady=(8, 0))
    scale_note = _rail_note(s3, "")
    if previous:
        _rail_note(s3, "Now %.4f mm per pixel, set at %d x %d. Parts taught already keep "
                       "their limits; check them with Run Test afterwards."
                   % ((previous["mm_per_px"],) + tuple(previous["frame_size"])), WARN)

    def _mm():
        try:
            v = float(mm_var.get().replace(",", "."))
        except ValueError:
            return None
        return v if v > 0 else None

    def _compute():
        """Work out the scale from the box, as Save will."""
        state["found"], state["why"] = None, None
        view.set_outlines([])
        if state["frame"] is None or state["box"] is None or _mm() is None:
            return
        try:
            state["found"] = optical_check.compute_scale(state["frame"], state["box"],
                                                         method_var.get(), _mm())
        except ValueError as e:
            state["why"] = str(e)
            return
        ticks = state["found"].get("tick_points")
        if ticks:
            (x0, y0), (x1, y1) = state["found"]["points"]
            horizontal = abs(x1 - x0) >= abs(y1 - y0)
            view.set_outlines([[(x, y - 6), (x, y + 6)] if horizontal else [(x - 6, y), (x + 6, y)]
                               for x, y in ticks], OK_GREEN)

    def _refresh(*_a):
        ruler = method_var.get() == "ruler"
        method_note.config(text=(
            "Draw the box along the ruler's marks, over at least ten of them; give the "
            "spacing of the finest marks, e.g. 1 mm. The marks found are shown."
            if ruler else
            "Draw a box whose long side runs from one ruler mark to another, e.g. 0 to "
            "100 mm. Zoom in with the mouse wheel to put both ends exactly on the marks; "
            "the longer the stretch, the better."))
        value_lbl.config(text="Marks every" if ruler else "The box spans")
        box, mm = state["box"], _mm()
        length = max(box["width"], box["height"]) if box else None
        px_lbl.config(text="%d px long" % length if box else "—")
        found = state["found"]
        if found:
            scale_lbl.config(text="%.4f mm / px" % found["mm_per_px"], fg=TXT)
            if found["ticks"]:
                scale_note.config(text="%d marks found, %.2f px from even spacing."
                                       % (found["ticks"], found["residual_px"]),
                                  fg=WARN if found["residual_px"] > 0.5 else TXT_FAINT)
            else:
                scale_note.config(text="", fg=TXT_FAINT)
        else:
            scale_lbl.config(text="—", fg=TXT)
            scale_note.config(text=state["why"] or "", fg=WARN)
        gates = {"Ruler": state["frame"] is not None, "Box": box is not None,
                 "Millimetres": mm is not None, "Scale": found is not None}
        checklist.config(text="   ".join(("✓ " if ok else "○ ") + n for n, ok in gates.items()))
        _set_btn_enabled(btn_save, all(gates.values()))
        for badge, ok in zip((b1, b2, b3), (gates["Ruler"], gates["Box"],
                                            gates["Millimetres"] and gates["Scale"])):
            badge.config(bg=OK_GREEN if ok else ui.SUBTLE, fg=ui.TEXT_ON_DARK if ok else TXT)
        if state["frame"] is None:
            banner.config(text="Capture the ruler beside the cable")
        elif box is None:
            banner.config(text="Draw a box along the ruler")
        elif mm is None:
            banner.config(text="Type the millimetres")
        elif found is None:
            banner.config(text="No scale from this box — see the note on the right")
        else:
            banner.config(text="Check the box on the ruler, then Save")

    def _update(*_a):
        _compute()
        _refresh()

    def _box_changed(roi, final=True):
        state["box"] = roi
        if final:
            _update()

    def _on_frame(frames, label):
        state["frame"] = frames[0]
        h, w = frames[0].shape[:2]
        if state["box"] is None and previous and tuple(previous["frame_size"]) == (w, h):
            view.set_roi(previous["box"], notify=False)
            state["box"] = dict(previous["box"])
        _update()

    source = _FrameSource(win, view, bar, frame_lbl, cam, cam_name, _on_frame)

    def _save():
        if state["frame"] is None or state["box"] is None or _mm() is None or not state["found"]:
            return
        if not _size_mismatch_ok(win, cam, cam_name, state["frame"]):
            return
        try:
            check.save_scale(state["frame"], state["box"], method_var.get(), _mm())
        except (ValueError, OSError) as e:
            messagebox.showerror("Save Failed", str(e), parent=win)
            return
        result["saved"] = True
        _close()

    def _close():
        source.close()
        try:
            win.grab_release()
        except Exception:
            pass
        win.destroy()

    mm_var.trace_add("write", _update)
    method_var.trace_add("write", _update)
    btn_save.configure(command=_save)
    btn_cancel.configure(command=_close)
    win.protocol("WM_DELETE_WINDOW", _close)
    win.bind("<Escape>", lambda e: _close())
    _refresh()
    parent.wait_window(win)
    return result["saved"]


def _open_optical_teach(parent, check, part_number=None):
    """Teach or re-teach one part's optical measurement on `check`'s camera
    (an optical_check.OpticalCheck). Returns the saved part number, or None."""
    if not _cv2_ok or not _pil_ok:
        messagebox.showerror("Vision", "OpenCV and Pillow are required to teach a part.",
                             parent=parent)
        return None
    from vision_engine.optical import optical_check
    if check.load_scale() is None:
        messagebox.showinfo("Teach Optical Measurement",
                            "%s is not calibrated yet.\n\nCalibrate it first, with the ruler "
                            "beside the cable." % check.name, parent=parent)
        return None

    cam = _load_cam_cfg(check.source)
    cam_name = check.name.lower()
    existing_parts = set(check.taught_parts())
    reteach = part_number is not None
    previous = check.load_model(part_number) if reteach else None

    win = _dialog(parent, "Teach Optical Measurement", 1180, 800)
    _dialog_header(
        win, "Re-teach optical measurement — “%s”" % part_number if reteach
        else "Teach Optical Measurement",
        "Capture a good part on %s, draw its inspection area and its cap, and type the "
        "limits from the drawing." % cam_name)

    alive = {"v": True}
    # The frames being taught from, the two boxes, which is being drawn, and
    # the last measurement
    state = {"frames": None, "area": None, "cap": None, "mode": "area", "result": None,
             "why": None, "busy": False, "seq": 0}
    out = {"saved": None}

    foot_in = _dialog_footer(win)
    checklist = _checklist(foot_in)
    checklist.pack(side="left")
    btn_save = _btn(foot_in, "Save", BTN_SUCCESS, font_size=12, pady=8, icon="check")
    btn_save.pack(side="right")
    btn_cancel = _btn(foot_in, "Cancel", BTN_NEUTRAL, font_size=12, pady=8)
    btn_cancel.pack(side="right", padx=(0, 8))

    body = tk.Frame(win, bg=BG)
    body.pack(fill="both", expand=True, padx=14, pady=12)
    body.columnconfigure(0, weight=1)
    body.rowconfigure(0, weight=1)
    left = tk.Frame(body, bg=BG)
    left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
    view, banner, bar, frame_lbl = _zoomable_view(left, lambda r, final: _box_changed(r, final))

    rail_scroll = ui.scrollable(body, bg=BG)
    rail_scroll.configure(width=360)
    rail_scroll.grid(row=0, column=1, sticky="ns")
    rail_scroll.grid_propagate(False)
    rail = rail_scroll.body

    s1, b1 = _step(rail, 1, "Part number")
    # The model master is fetched while the dialog is already open (see the end)
    ent_pno = _PnoField(s1, None, loading=True)
    ent_pno.pack(fill="x", ipady=5)
    pno_note = _rail_note(s1, "")
    master_note = _rail_note(s1, "Loading part numbers from the model master…")
    if reteach:
        ent_pno.set(part_number)
        ent_pno.lock()
        pno_note.config(text="Saving replaces this part's optical measurement.", fg=WARN)
    else:
        ent_pno.focus_set()

    def _master_loaded(master_parts):
        if not alive["v"]:
            return
        if master_parts is None:
            master_note.config(text="Could not reach the model master — a typed value "
                                    "won't be checked against it.", fg=WARN)
        else:
            master_note.pack_forget()
        _refresh()

    s2, b2 = _step(rail, 2, "Good part")
    _rail_note(s2, "Put a good part in the fixture and capture it, or import a photo "
                   "taken by %s." % cam_name)

    s3, b3 = _step(rail, 3, "Inspection area")
    _rail_note(s3, "Draw a box around the whole cable, from before the cap to well past "
                   "the foam, with the conduit visible after the foam. Leave out what "
                   "isn't the cable where you can.")
    btn_area = _btn(s3, "Draw the inspection area", BTN_NEUTRAL, pady=4,
                    command=lambda: _set_mode("area"))
    btn_area.pack(anchor="w", pady=(6, 0))

    s4, b4 = _step(rail, 4, "Cap")
    _rail_note(s4, "Draw a box tightly around the cap, starting exactly at its tip and "
                   "ending where the cap ends. Zoom in with the mouse wheel to place it.")
    btn_cap = _btn(s4, "Draw the cap box", BTN_NEUTRAL, pady=4,
                   command=lambda: _set_mode("cap"))
    btn_cap.pack(anchor="w", pady=(6, 0))
    side_row = tk.Frame(s4, bg=BG)
    side_row.pack(fill="x", pady=(8, 0))
    tk.Label(side_row, text="Cap at the", bg=BG, fg=TXT_DIM,
             font=(FONT, 11)).pack(side="left")
    side_var = tk.StringVar(value=previous["cap_side"] if previous else "left")
    ttk.Combobox(side_row, textvariable=side_var, state="readonly",
                 values=list(optical_check.SIDES), width=8,
                 font=(FONT, 11)).pack(side="left", padx=6)
    tk.Label(side_row, text="end", bg=BG, fg=TXT_DIM, font=(FONT, 11)).pack(side="left")
    cap_note = _rail_note(s4, "")

    s5, b5 = _step(rail, 5, "Limits (mm)")
    _rail_note(s5, "From the part's drawing, not from what the camera measures.")
    grid = tk.Frame(s5, bg=BG)
    grid.pack(fill="x", pady=(6, 0))
    for c, text in enumerate(("", "Minimum", "Maximum")):
        tk.Label(grid, text=text, bg=BG, fg=TXT_DIM, font=(FONT, 10)).grid(
            row=0, column=c, sticky="w", padx=(0, 6))
    lim_vars = {}
    prev_lim = previous["limits"] if previous else {}
    for r, (key, label) in enumerate((("a", "A  cap"), ("b", "B  foam")), start=1):
        tk.Label(grid, text=label, bg=BG, fg=TXT, font=(FONT, 12, "bold")).grid(
            row=r, column=0, sticky="w", padx=(0, 6), pady=2)
        for c, end in enumerate(("min", "max"), start=1):
            k = "%s_%s" % (key, end)
            var = tk.StringVar(value=("%g" % prev_lim[k]) if k in prev_lim else "")
            ttk.Entry(grid, textvariable=var, width=8, font=(FONT, 11)).grid(
                row=r, column=c, sticky="w", padx=(0, 6), pady=2)
            lim_vars[k] = var
    lim_note = _rail_note(s5, "")

    s6, b6 = _step(rail, 6, "Measured on this part")
    meas_a = tk.Label(s6, text="A  —", bg=BG, fg=TXT_DIM, font=(MONO, 16, "bold"), anchor="w")
    meas_a.pack(fill="x")
    meas_b = tk.Label(s6, text="B  —", bg=BG, fg=TXT_DIM, font=(MONO, 16, "bold"), anchor="w")
    meas_b.pack(fill="x")
    meas_note = _rail_note(s6, "")

    # ── Behaviour ──────────────────────────────────────────────────────────

    def _limits():
        """The limits typed, as a dict of floats, or None if any is missing or
        they don't make sense (see lim_note)."""
        vals = {}
        for k, var in lim_vars.items():
            try:
                vals[k] = float(var.get().replace(",", "."))
            except ValueError:
                return None
        return None if optical_check.check_limits(vals) else vals

    def _limits_why():
        if any(not v.get().strip() for v in lim_vars.values()):
            return ""
        vals = {}
        for k, var in lim_vars.items():
            try:
                vals[k] = float(var.get().replace(",", "."))
            except ValueError:
                return "Type the limits as numbers."
        return optical_check.check_limits(vals) or ""

    def _cap_inside():
        return (state["area"] is not None and state["cap"] is not None
                and optical_check.box_inside(state["cap"], state["area"]))

    def _set_mode(mode):
        """Edit the inspection area or the cap box; the other is shown dashed."""
        state["mode"] = mode
        other = "cap" if mode == "area" else "area"
        _, label, colour = _OPTICAL_BOXES[other]
        view.set_frames([(state[other], colour, label)] if state[other] else [])
        view.set_accent(_OPTICAL_BOXES[mode][2])
        view.set_roi(state[mode], notify=False)
        for b, m in ((btn_area, "area"), (btn_cap, "cap")):
            b.configure(text=("●  Drawing the %s" if m == mode else "Draw the %s")
                        % ("inspection area" if m == "area" else "cap box"))
        _refresh()

    def _within(value, lo, hi):
        return lo <= value <= hi

    def _paint_measured():
        res = state["result"]
        lim = _limits()
        if state["busy"]:
            meas_note.config(text="Measuring…", fg=TXT_DIM)
            return
        if res is None:
            for lbl, n in ((meas_a, "A"), (meas_b, "B")):
                lbl.config(text="%s  —" % n, fg=TXT_DIM)
            meas_note.config(text=state["why"] or
                             "Measured as soon as the inspection area and the cap are drawn.",
                             fg=WARN if state["why"] else TXT_FAINT)
            return
        if res.judgement == "ERROR":
            for lbl, n in ((meas_a, "A"), (meas_b, "B")):
                lbl.config(text="%s  —" % n, fg=WARN)
            meas_note.config(text=res.error or "Could not measure", fg=WARN)
            return
        bad = []
        for lbl, n, value in ((meas_a, "A", res.a_mm), (meas_b, "B", res.b_mm)):
            k = n.lower()
            ok = None if lim is None else _within(value, lim[k + "_min"], lim[k + "_max"])
            lbl.config(text="%s  %.2f mm" % (n, value),
                       fg=TXT if ok is None else OK_GREEN if ok else NG_RED)
            if ok is False:
                bad.append(n)
        if lim is None:
            meas_note.config(text="Type the limits to judge it.", fg=TXT_FAINT)
        elif bad:
            meas_note.config(text="%s outside the limits: this good part would fail. Check "
                                  "the cap box, the cap's end and the calibration."
                                  % " and ".join(bad), fg=NG_RED)
        else:
            meas_note.config(text="Within the limits (%d ms)." % res.processing_time_ms,
                             fg=OK_GREEN)

    def _gates():
        res = state["result"]
        return {
            "Part number": bool(ent_pno.get().strip()),
            "Good part": state["frames"] is not None,
            "Area": state["area"] is not None,
            "Cap": _cap_inside(),
            "Limits": _limits() is not None,
            "Measured": res is not None and res.judgement != "ERROR" and not state["busy"],
        }

    def _refresh(*_a):
        if not alive["v"]:
            return
        gates = _gates()
        checklist.config(text="  ".join(("✓ " if ok else "○ ") + n for n, ok in gates.items()))
        _set_btn_enabled(btn_save, all(gates.values()))
        for badge, ok in zip((b1, b2, b3, b4, b5, b6), gates.values()):
            badge.config(bg=OK_GREEN if ok else ui.SUBTLE, fg=ui.TEXT_ON_DARK if ok else TXT)
        if not reteach:
            pno = ent_pno.get().strip()
            if pno and pno in existing_parts:
                pno_note.config(text="“%s” already has an optical measurement — saving "
                                     "replaces it." % pno, fg=WARN)
            else:
                pno_note.config(text="", fg=TXT_FAINT)
        if state["cap"] is not None and state["area"] is not None and not _cap_inside():
            cap_note.config(text="The cap box must lie inside the inspection area.", fg=WARN)
        else:
            cap_note.config(text="", fg=TXT_FAINT)
        lim_note.config(text=_limits_why(), fg=WARN)
        if state["frames"] is None:
            banner.config(text="Capture a good part")
        elif state["mode"] == "area" and state["area"] is None:
            banner.config(text="Draw the inspection area around the whole cable")
        elif state["mode"] == "cap" and state["cap"] is None:
            banner.config(text="Draw the cap box: tightly around the cap, from its tip")
        elif not gates["Area"] or not gates["Cap"]:
            banner.config(text="Draw the %s too" % ("inspection area" if not gates["Area"]
                                                    else "cap box inside the inspection area"))
        elif not gates["Limits"]:
            banner.config(text="Type A's and B's minimum and maximum")
        elif not gates["Measured"]:
            banner.config(text="Measuring…" if state["busy"] else
                          "Not measured — adjust the boxes or the cap's end")
        else:
            banner.config(text="Check P1, P2 and P3 on the picture, then Save")
        _paint_measured()

    def _show_measured(result):
        state["result"] = result
        frame = state["frames"][0] if state["frames"] else None
        if frame is not None:
            drawn = result.draw() if result is not None else None
            view.set_image(drawn if drawn is not None else frame)
        _refresh()

    def _measure():
        """Measure the frames with the boxes drawn, on a worker thread."""
        state["seq"] += 1
        seq = state["seq"]
        state["why"] = None
        if state["frames"] is None or not _cap_inside():
            state["busy"] = False
            _show_measured(None)
            return
        state["busy"] = True
        state["result"] = None
        frames, area, cap_box = state["frames"], dict(state["area"]), dict(state["cap"])
        side, limits = side_var.get(), _limits()
        res = {}

        def _work():
            try:
                cap = check.cap_entry(frames, cap_box)
            except ValueError as e:
                res["why"] = str(e)
                return
            res["r"] = check.measure(frames, area, side, cap, limits)

        worker = threading.Thread(target=_work, daemon=True)
        worker.start()

        def _wait():
            if not alive["v"]:
                return
            if worker.is_alive():
                win.after(60, _wait)
                return
            if seq != state["seq"]:
                return      # a newer measurement is on its way
            state["busy"] = False
            state["why"] = res.get("why")
            _show_measured(res.get("r"))

        _refresh()
        _wait()

    def _box_changed(roi, final=True):
        mode = state["mode"]
        state[mode] = roi
        if final:
            if mode == "area" and roi is not None and state["cap"] is None:
                _set_mode("cap")        # the cap is drawn next
            _measure()

    def _on_frame(frames, label):
        state["frames"] = frames
        h, w = frames[0].shape[:2]
        if (state["area"] is None and state["cap"] is None and previous
                and tuple(previous["frame_size"]) == (w, h)):
            state["area"], state["cap"] = dict(previous["roi"]), dict(previous["cap_box"])
            _set_mode(state["mode"])
        _measure()

    source = _FrameSource(win, view, bar, frame_lbl, cam, cam_name, _on_frame,
                          frames=optical_check.FRAMES)

    def _save():
        if not all(_gates().values()):
            return
        pno = ent_pno.get().strip()
        if not reteach and pno in existing_parts and not messagebox.askyesno(
                "Replace Optical Measurement",
                "“%s” already has an optical measurement.\n\nReplace it?" % pno, parent=win):
            return
        lim = _limits()
        res = state["result"]
        out_of = [n for n, v in (("A", res.a_mm), ("B", res.b_mm))
                  if not _within(v, lim[n.lower() + "_min"], lim[n.lower() + "_max"])]
        if out_of and not messagebox.askyesno(
                "Outside Limits",
                "This good part measures %s outside the limits typed.\n\nEvery part like it "
                "will fail on the line. Save anyway?" % " and ".join(out_of), parent=win):
            return
        if not _size_mismatch_ok(win, cam, cam_name, state["frames"][0]):
            return
        win.config(cursor="watch")
        win.update_idletasks()
        try:
            check.teach(pno, state["frames"], state["area"], state["cap"], side_var.get(), lim)
        except (ValueError, OSError) as e:
            win.config(cursor="")
            messagebox.showerror("Save Failed", str(e), parent=win)
            return
        out["saved"] = pno
        _close()

    def _close():
        alive["v"] = False
        source.close()
        try:
            win.grab_release()
        except Exception:
            pass
        win.destroy()

    for var in lim_vars.values():
        var.trace_add("write", lambda *_a: _measure())
    side_var.trace_add("write", lambda *_a: _measure())
    ent_pno.bind("<KeyRelease>", _refresh)
    btn_save.configure(command=_save)
    btn_cancel.configure(command=_close)
    win.protocol("WM_DELETE_WINDOW", _close)
    win.bind("<Escape>", lambda e: _close())
    _set_mode("area")
    ent_pno.load_in_background(win, _master_loaded)
    parent.wait_window(win)
    return out["saved"]


def _open_optical_test(parent, check, part_number):
    """Run the production optical measurement on `check`'s camera, or on a still image."""
    win = _dialog(parent, "Optical Measurement Test", 900, 660)
    _dialog_header(win, "Optical Measurement Test — %s" % part_number,
                   "Runs the same optical measurement the test cycle uses — on %s, or a "
                   "still image you supply." % check.name.lower())
    foot_in = _dialog_footer(win)

    verdict = tk.Frame(win, bg=ui.SUBTLE, height=54)
    verdict.pack(fill="x")
    verdict.pack_propagate(False)
    verdict_lbl = tk.Label(verdict, text="RUNNING…", bg=ui.SUBTLE, fg=TXT_DIM,
                           font=(FONT, 22, "bold"))
    verdict_lbl.pack(side="left", padx=18)
    verdict_note = tk.Label(verdict, text="", bg=ui.SUBTLE, fg=TXT_DIM,
                            font=(FONT, 11), anchor="e", justify="right", wraplength=520)
    verdict_note.pack(side="right", padx=18)

    body = tk.Frame(win, bg=BG)
    body.pack(fill="both", expand=True, padx=14, pady=12)
    body.columnconfigure(0, weight=1)
    body.rowconfigure(0, weight=1)
    view_wrap = tk.Frame(body, bg=LINE)
    view_wrap.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
    view = RoiView(view_wrap, editable=False, zoomable=True)
    view.pack(fill="both", expand=True, padx=1, pady=1)
    view.set_placeholder("Capturing…")

    rail = tk.Frame(body, bg=BG, width=260)
    rail.grid(row=0, column=1, sticky="ns")
    rail.pack_propagate(False)
    metrics = _card(rail, "Result", icon="chart")
    metrics.pack(fill="x")
    mb = metrics.body
    m_source = _kv_row(mb, "Source", check.name)
    m_a = _kv_row(mb, "A  cap", "—", mono=True)
    m_a_lim = _kv_row(mb, "A limits", "—", mono=True)
    m_b = _kv_row(mb, "B  foam", "—", mono=True)
    m_b_lim = _kv_row(mb, "B limits", "—", mono=True)
    m_time = _kv_row(mb, "Time", "—", mono=True)
    hint = tk.Label(rail, text="", bg=BG, fg=TXT_DIM, font=(FONT, 10),
                    wraplength=240, justify="left", anchor="w")
    hint.pack(fill="x", pady=(12, 0))

    btn_close = _btn(foot_in, "Close", BTN_NEUTRAL, font_size=12, pady=8)
    btn_close.pack(side="right")
    btn_rerun = _btn(foot_in, "Run Again", BTN_PRIMARY, font_size=12, pady=8, icon="refresh")
    btn_rerun.pack(side="right", padx=(0, 8))
    btn_source = _btn(foot_in, "Test Image…", BTN_NEUTRAL, font_size=12, pady=8,
                      icon="document")
    btn_source.pack(side="right", padx=(0, 8))

    alive = {"v": True}
    source = {"kind": "camera", "image": None, "label": None}
    busy = {"v": False}
    pending = {"v": False}

    def _paint_verdict(fill):
        verdict.config(bg=fill)
        for w_ in (verdict_lbl, verdict_note):
            w_.config(bg=fill)

    def _run():
        if not alive["v"]:
            return
        if busy["v"]:
            pending["v"] = True
            return
        busy["v"] = True
        verdict_lbl.config(text="RUNNING…", fg=TXT_DIM)
        verdict_note.config(text="")
        _paint_verdict(ui.SUBTLE)
        _set_btn_enabled(btn_rerun, False)
        frame = source["image"] if source["kind"] == "image" else None
        out = {}

        def _work():
            try:
                out["result"] = check.inspect(part_number, frame=frame)
            except Exception as e:
                out["error"] = e

        worker = threading.Thread(target=_work, daemon=True)
        worker.start()

        def _wait():
            if not alive["v"]:
                return
            if worker.is_alive():
                win.after(80, _wait)
                return
            busy["v"] = False
            if pending["v"]:
                pending["v"] = False
                _run()
                return
            _set_btn_enabled(btn_rerun, True)
            if "error" in out:
                verdict_lbl.config(text="ERROR", fg=WARN)
                verdict_note.config(text=str(out["error"]), fg=WARN)
                _paint_verdict(ui.ROW_BAND)
                return
            _show(out["result"])

        _wait()

    def _show(result):
        color = _VERDICT_INK.get(result.judgement, TXT_DIM)
        _paint_verdict(_VERDICT_FILL.get(result.judgement, ui.SUBTLE))
        verdict_lbl.config(text="PASS" if result.judgement == "OK" else result.judgement,
                           fg=color)
        verdict_note.config(text=result.error or "A and B within their limits", fg=color)
        m_source.config(text=check.name if source["kind"] == "camera" else source["label"])
        for lbl, value, ok in ((m_a, result.a_mm, result.a_ok), (m_b, result.b_mm, result.b_ok)):
            lbl.config(text="—" if value is None else "%.2f mm" % value,
                       fg=TXT if ok is None else OK_GREEN if ok else NG_RED)
        for lbl, lim in ((m_a_lim, result.a_limits), (m_b_lim, result.b_limits)):
            lbl.config(text="—" if lim is None else "%.2f – %.2f" % lim, fg=TXT)
        m_time.config(text="%d ms" % result.processing_time_ms, fg=TXT)
        drawn = result.draw_full()
        if drawn is not None:
            view.set_image(drawn)
            view.set_hint("A: cap tip to foam start  ·  B: foam length")
        else:
            view.set_image(None)
            view.set_placeholder(result.error or "No frame captured")
        if result.judgement == "NG":
            hint.config(text="If this part is good, check that it lies where it was taught "
                             "and that the camera hasn't moved, then calibrate again or "
                             "re-teach it.", fg=WARN)
        elif result.judgement == "ERROR":
            hint.config(text="The cable couldn't be measured — check it lies inside its "
                             "inspection area with the cap at the taught end, that the cap "
                             "is the taught design, and that the light shows the foam "
                             "clearly.", fg=WARN)
        else:
            hint.config(text="", fg=TXT_DIM)

    def _pick_image():
        if source["kind"] == "image":
            source["kind"], source["image"], source["label"] = "camera", None, None
            btn_source.configure(text="Test Image…")
            _run()
            return
        path = filedialog.askopenfilename(
            parent=win, title="Select Test Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")])
        if not path:
            return
        img = _read_image(path)
        if img is None:
            messagebox.showerror("Test Image", "Could not read that image file.", parent=win)
            return
        source["kind"], source["image"], source["label"] = "image", img, os.path.basename(path)
        btn_source.configure(text="Use " + check.name)
        _run()

    def _close():
        alive["v"] = False
        try:
            win.grab_release()
        except Exception:
            pass
        win.destroy()

    btn_rerun.configure(command=_run)
    btn_source.configure(command=_pick_image)
    btn_close.configure(command=_close)
    win.protocol("WM_DELETE_WINDOW", _close)
    win.bind("<Escape>", lambda e: _close())
    _run()
    parent.wait_window(win)


def main():
    root = tk.Tk()
    root.state("zoomed")
    VisionSettings(root)
    root.mainloop()


if __name__ == "__main__":
    main()
