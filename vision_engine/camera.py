"""
vision_engine/camera.py
=======================
Single owner per physical camera device.

A camera device accepts only one cv2.VideoCapture at a time, so the live
preview and the inspection path must share one stream rather than each opening
the device. Consumers acquire a reference-counted stream by index; the device is
opened on the first acquire and released when the last reference goes away.

Cameras are opened through Media Foundation, as the Windows Camera app opens
them: on the same camera it delivers twice DirectShow's frame rate at 1280x720,
so a moving part blurs less. DirectShow is kept for a device Media Foundation
can't open, or opens but gets no picture from: some USB cameras open under
Media Foundation and never deliver a frame.

A camera with picture controls saved (camera 2, see config.py) has them set
on the device as it opens, and Camera Configuration changes them on the live
stream while the operator watches the picture.

No frame larger than config.MAX_WIDTH x MAX_HEIGHT reaches the application:
larger sizes are not offered or asked for, and a camera that sends larger
frames anyway has each one shrunk to fit as it is read.
"""
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from .config import fit_size, picture_controls_for

_REGISTRY_LOCK = threading.Lock()
_STREAMS: dict = {}

# ~1s of failed reads at the 20ms retry interval.
_MAX_CONSECUTIVE_READ_FAILURES = 50

# Tried in this order (see the module docstring)
_BACKENDS = (cv2.CAP_MSMF, cv2.CAP_DSHOW)

# The largest preview() makes: big enough for any live view on screen, small
# enough to draw quickly when the camera delivers 4K frames
PREVIEW_MAX = (1280, 720)

# A change in a pixel past what noise makes, in grey levels: the part moved
# (see CameraStream._smooth)
_MOVED_LEVEL = 25


def _shrunk(frame: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    """`frame` scaled down, keeping its shape, to fit max_w x max_h; the
    frame itself when it already fits."""
    h, w = frame.shape[:2]
    scale = min(max_w / w, max_h / h)
    if scale >= 1.0:
        return frame
    return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))),
                      interpolation=cv2.INTER_AREA)


def fit_frame(frame: np.ndarray) -> np.ndarray:
    """`frame`, shrunk to fit_size() when it is larger."""
    h, w = frame.shape[:2]
    size = fit_size(w, h)
    if size == (w, h):
        return frame
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


# Frame sizes a camera may offer, none past fit_size(); probe() finds which
# it really delivers
SIZES = [(320, 240), (640, 480), (800, 600), (1024, 768), (1280, 720), (1280, 960),
         (1600, 1200), (1920, 1080), (2560, 1440), (3840, 2160)]

# Frames larger than full HD are asked for at this rate. Every frame is
# decoded on the processor, and on the line PC's two-core i3 camera 1's 4K
# stream at its own 22 fps took 31% of the PC; at 15 fps it takes 12%
# (tools/camera_load_test.py).
_LARGE_FRAME = 1920 * 1080
_LARGE_FRAME_FPS = 15


# Reads tried for a device's first frame: a camera may give none for its
# first few while it starts up
_FIRST_FRAME_TRIES = 20
_BACKEND_NAMES = {cv2.CAP_MSMF: "Media Foundation", cv2.CAP_DSHOW: "DirectShow"}


def _first_frame(cap):
    for _ in range(_FIRST_FRAME_TRIES):
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame
        time.sleep(0.05)
    return None


def _open(index: int, api: int, width: int = 0, height: int = 0):
    """(capture, first frame) for `index` through backend `api`, asked for this
    frame size before its first frame (see probe()); (None, None) if the device
    won't open or gives no picture that way. Never raises."""
    cap = None
    try:
        cap = cv2.VideoCapture(index, api)
        if not cap.isOpened():
            cap.release()
            return None, None
        if api == cv2.CAP_DSHOW:
            # DirectShow sends uncompressed frames unless told otherwise, and
            # many cameras send only small ones uncompressed over USB
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if width and height:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if width * height > _LARGE_FRAME:
                cap.set(cv2.CAP_PROP_FPS, _LARGE_FRAME_FPS)
        frame = _first_frame(cap)
    except cv2.error:
        frame = None
    if frame is None:
        if cap is not None:
            cap.release()
        return None, None
    return cap, frame


def _open_any(index: int, width: int = 0, height: int = 0, log=None):
    """(capture, first frame, backend) through the first backend that gets a
    picture from the device, or (None, None, None)."""
    for api in _BACKENDS:
        name = _BACKEND_NAMES.get(api, str(api))
        start = time.time()
        cap, frame = _open(index, api, width, height)
        if cap is not None:
            if log is not None:
                log.append("camera %d: %s gives %dx%d frames (%.1f s)"
                           % (index, name, frame.shape[1], frame.shape[0], time.time() - start))
            return cap, frame, api
        if log is not None:
            log.append("camera %d: %s gets no picture from it (%.1f s)"
                       % (index, name, time.time() - start))
    return None, None, None


def open_capture(index: int, width: int = 0, height: int = 0, log=None):
    """An opened cv2.VideoCapture for `index` that has delivered a frame,
    asked for this frame size (see fit_size()), or None if no backend gets a
    picture from the device. `log`, a list, gets a line for each backend tried."""
    width, height = fit_size(width, height)
    return _open_any(index, width, height, log)[0]


# The camera properties behind each picture control (see config.py)
_PROPS = {"saturation": cv2.CAP_PROP_SATURATION,
          "sharpness": cv2.CAP_PROP_SHARPNESS,
          "exposure": cv2.CAP_PROP_EXPOSURE,
          "white_balance": cv2.CAP_PROP_WB_TEMPERATURE,
          "focus": cv2.CAP_PROP_FOCUS}


def _accepts(cap, prop, value) -> bool:
    try:
        return bool(cap.set(prop, float(value)))
    except cv2.error:
        return False


def _largest_accepted(cap, prop, below: int) -> Optional[int]:
    """The largest whole value under `below` the camera takes for `prop`,
    left set on it; None if it takes not even 0. A camera refuses a value
    past the top of its range and keeps the one it had."""
    if not _accepts(cap, prop, 0):
        return None
    lo, hi = 0, int(below)          # lo taken, hi refused
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _accepts(cap, prop, mid):
            lo = mid
        else:
            hi = mid
    _accepts(cap, prop, lo)
    return lo


def set_within(cap, prop, value) -> Optional[int]:
    """Set `prop` to `value`, or to the top of the camera's range when that
    is past it; the value set, None if the camera takes none."""
    if _accepts(cap, prop, value):
        return int(value)
    return _largest_accepted(cap, prop, int(value))


# The controls set as a number within the camera's own range, which differs
# from camera to camera, and none of them auto
RANGED_CONTROLS = ("saturation", "sharpness")

# Past the top of any camera's range for them
_RANGE_LIMIT = 1024


def control_top(cap, name: str) -> Optional[int]:
    """The top of the camera's range for a RANGED_CONTROLS control, found by
    trying values, which leaves the control there: set it again after. None
    if the camera takes none. Media Foundation reports no range, and cameras
    differ: one takes saturation 0-100, another 0-255."""
    prop = _PROPS[name]
    if _accepts(cap, prop, _RANGE_LIMIT):
        return _RANGE_LIMIT
    return _largest_accepted(cap, prop, _RANGE_LIMIT)


def apply_controls(cap, controls: dict) -> dict:
    """Set picture controls on an open capture, best effort: cameras offer
    different ones. None leaves exposure, white balance and focus to the
    camera's auto, and saturation and sharpness as they are. A saturation or
    sharpness past the top of the camera's range is set at the top. Gives
    {name: the value set} for those set, as Media Foundation reads back the
    camera's default rather than what it has."""
    done = {}
    for name in RANGED_CONTROLS:
        if controls.get(name) is not None:
            value = set_within(cap, _PROPS[name], round(controls[name]))
            if value is not None:
                done[name] = value
    if "exposure" in controls:
        if controls["exposure"] is None:
            # DirectShow's convention, which Media Foundation reads as on/off
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
        else:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            cap.set(cv2.CAP_PROP_EXPOSURE, float(controls["exposure"]))
    if "white_balance" in controls:
        if controls["white_balance"] is None:
            cap.set(cv2.CAP_PROP_AUTO_WB, 1)
        else:
            cap.set(cv2.CAP_PROP_AUTO_WB, 0)
            cap.set(cv2.CAP_PROP_WB_TEMPERATURE, float(controls["white_balance"]))
    if "focus" in controls:
        if controls["focus"] is None:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        else:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            cap.set(cv2.CAP_PROP_FOCUS, float(controls["focus"]))
    return done


def read_controls(cap) -> dict:
    """The picture controls as the camera reports them."""
    seen = {}
    for name, prop in _PROPS.items():
        try:
            seen[name] = cap.get(prop)
        except cv2.error:
            pass
    return seen


def _try_size(cap, w: int, h: int) -> str:
    """Ask a running capture for w x h: "ok" if its frames then come at that
    size, "refused" if it keeps another size, "failed" if it took the size but
    gave no frame at it, or raised. Never raises."""
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        if (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (w, h):
            return "refused"
        for _ in range(3):      # a frame or two at the old size may still be queued
            ok, frame = cap.read()
            if ok and frame is not None and frame.shape[1::-1] == (w, h):
                return "ok"
    except cv2.error:
        pass
    return "failed"


def probe(index: int, log=None) -> Optional[dict]:
    """What a camera delivers: {"index", "sizes"}, the frame sizes it gives,
    smallest first: those of SIZES it takes, and the size it opens at even
    when that is none of them. None if it gives no frame at all. `log`, a
    list, gets a line for each thing tried.

    A camera asked for a size it lacks keeps its old one, and in Media
    Foundation a capture left that way fails on the next size change, so
    after each size refused the device is opened afresh. A Media Foundation
    capture asked for a larger size than its frames so far can also take it
    and then raise an error reading; that size is then tried on the device
    opened afresh, asked for it before its first frame.
    """
    cap, frame, api = _open_any(index, log=log)
    if cap is None:
        return None
    # Its own size counts, so a camera with none of SIZES is still found;
    # one larger than allowed counts as the size its frames are shrunk to
    sizes = [fit_size(frame.shape[1], frame.shape[0])]
    try:
        for w, h in SIZES:
            if (w, h) in sizes:
                continue
            outcome = _try_size(cap, w, h)
            if outcome == "ok":
                sizes.append((w, h))
                continue
            cap.release()
            cap = None
            if outcome == "failed":
                cap, frame = _open(index, api, w, h)
                if cap is not None and frame.shape[1::-1] == (w, h):
                    sizes.append((w, h))
                    continue
                if cap is not None:
                    cap.release()
            cap, frame = _open(index, api)
            if cap is None:
                break
    finally:
        if cap is not None:
            cap.release()
    sizes.sort(key=lambda s: s[0] * s[1])
    if log is not None:
        log.append("camera %d: sizes %s" % (index, ", ".join("%dx%d" % s for s in sizes)))
    return {"index": index, "sizes": sizes}


class CameraStream:
    """Background reader for one camera index. Serves the most recent frame."""

    def __init__(self, index: int, width: int, height: int):
        self.index = index
        self._width, self._height = fit_size(width, height)
        self._cap = None
        self._frame = None
        self._preview = None
        self._frames_read = 0
        self._frame_lock = threading.Lock()
        self._running = False
        self._refs = 0
        self._opened = threading.Event()
        self._open_ok = False
        self._thread = None
        # Picture controls waiting to be set, set by the reader between
        # frames: a capture mustn't be touched from two threads at once
        self._controls_lock = threading.Lock()
        self._pending = None
        self._controls_at_open = {}
        self._controls_seen = {}
        self._set = {}              # what apply_controls() set (see there)
        self._find_range = set()    # RANGED_CONTROLS whose top to find
        self._tops = {}             # their tops, once found
        self._denoise = None        # frames averaged (see _smooth)
        self._smoothed = None

    # ── lifecycle ───────────────────────────────────────────────────────────

    def _start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        cap = open_capture(self.index, self._width, self._height)
        if cap is not None:
            self._cap = cap
            self._open_ok = True
            self._controls_at_open = read_controls(cap)
            # Autofocus unless a fixed focus is saved: OpenCV leaves focus
            # where the last program put it, often out of focus, where the
            # Windows Camera app turns autofocus on
            saved = picture_controls_for(self.index)
            self._set = apply_controls(cap, {"focus": None, **saved})
            self._controls_seen = read_controls(cap)
            n = saved.get("noise_reduction")
            self._denoise = int(n) if n is not None and n > 1 else None
        else:
            self._running = False
        self._opened.set()

        # A device can open and then never deliver a frame (unplugged mid-session,
        # held by another process). Give up rather than let a reader block until
        # its timeout — an inspection stalling the test cycle is worse than a
        # fast "camera unavailable".
        consecutive_failures = 0
        while self._running:
            self._apply_pending()
            ret, frame = self._cap.read()
            if ret and frame is not None:
                frame = fit_frame(frame)
                # Not past full HD: at about 20 ms a 1080p frame on a fast
                # PC, a 4K one at 15 fps would be more than the line PC's
                # i3 can keep up with
                if self._denoise and frame.shape[0] * frame.shape[1] <= _LARGE_FRAME:
                    frame = self._smooth(frame)
                # Shared with the live views uncopied (see peek()), so no
                # one may draw on it; latest() gives a copy to change
                frame.flags.writeable = False
                preview = _shrunk(frame, *PREVIEW_MAX)
                preview.flags.writeable = False
                with self._frame_lock:
                    self._frame = frame
                    self._preview = preview
                    self._frames_read += 1
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                if consecutive_failures >= _MAX_CONSECUTIVE_READ_FAILURES:
                    self._running = False
                    break
                time.sleep(0.02)

        if self._cap is not None:
            # Controls asked for as the stream closes, e.g. put back on cancel
            self._apply_pending()
            self._cap.release()
            self._cap = None

    def _apply_pending(self):
        with self._controls_lock:
            controls, self._pending = self._pending, None
            find, self._find_range = self._find_range, set()
        if self._cap is None:
            return
        for name in find:
            # Finding the top leaves the control there, so it must be put
            # back: the value about to be set, else the one last set, else
            # the camera's own where the backend reads it truly. Media
            # Foundation reads back the camera's default, not what it has:
            # putting that back changed the picture just by opening
            # Configure. Wait for a value to be set instead.
            value = (controls or {}).get(name)
            if value is None:
                value = self._set.get(name, self._at_open(name))
            if value is None:
                with self._controls_lock:
                    self._find_range.add(name)
                continue
            self._tops[name] = control_top(self._cap, name)
            if self._tops[name] is not None and (controls or {}).get(name) is None:
                controls = {**(controls or {}), name: value}
        if controls is not None and "noise_reduction" in controls:
            n = controls["noise_reduction"]
            n = int(n) if n is not None and n > 1 else None
            if n != self._denoise:
                self._denoise, self._smoothed = n, None
        if controls is not None:
            self._set.update(apply_controls(self._cap, controls))
            self._controls_seen = read_controls(self._cap)

    def _at_open(self, name: str):
        """The value of a control the camera had at open, None where the
        backend can't tell: Media Foundation reads back the camera's default."""
        try:
            if self._cap.getBackendName() == "MSMF":
                return None
        except cv2.error:
            return None
        return self._controls_at_open.get(name)

    def _smooth(self, frame):
        """`frame` averaged with the ones before, against the grain a camera
        gives in dim light: each new frame weighs 1/n, n the frames set by
        noise_reduction, so the noise falls about as the square root of n
        while the edges stay sharp, where a blur would soften the stripes.
        A pixel that changes by more than noise does (a part put in or
        taken out) takes the new frame at once, so nothing that moves
        leaves a trail."""
        # Kept as float: in whole grey levels a weight of 1/8 can't follow
        # a change under 4 levels, so the picture stuck and then jumped
        prev = self._smoothed
        if prev is None or prev[0].shape != frame.shape:
            self._smoothed = (frame.astype(np.float32), frame)
            return frame
        acc, shown = prev
        moved = cv2.cvtColor(cv2.absdiff(frame, shown), cv2.COLOR_BGR2GRAY)
        _, moved = cv2.threshold(moved, _MOVED_LEVEL, 255, cv2.THRESH_BINARY)
        cv2.accumulateWeighted(frame, acc, 1.0 / self._denoise,
                               mask=cv2.bitwise_not(moved))
        cv2.accumulateWeighted(frame, acc, 1.0, mask=moved)
        out = cv2.convertScaleAbs(acc)
        self._smoothed = (acc, out)
        return out

    # ── picture controls ────────────────────────────────────────────────────

    def set_controls(self, controls: dict):
        """Set picture controls (see apply_controls) on the device, between frames."""
        with self._controls_lock:
            self._pending = {**(self._pending or {}), **controls}

    def controls(self) -> dict:
        """The picture controls as the camera last reported them, and the
        saturation as last set, which Media Foundation doesn't report."""
        return {**self._controls_seen, **self._set}

    def find_range(self, name: str):
        """Find the top of the camera's range for a RANGED_CONTROLS control,
        between frames; control_range() gives it once found. Where the value
        the camera has is unknown (see _apply_pending), not until one is set."""
        with self._controls_lock:
            self._find_range.add(name)

    def control_range(self, name: str) -> Optional[Tuple[int, int]]:
        """(0, top) of the camera's range for a RANGED_CONTROLS control, once
        found; None until then or if the camera takes none."""
        top = self._tops.get(name)
        return None if top is None else (0, top)

    def controls_at_open(self) -> dict:
        """The picture controls the camera had before any were set on it."""
        return dict(self._controls_at_open)

    def wait_until_open(self, timeout: float = 5.0) -> bool:
        self._opened.wait(timeout)
        return self._open_ok

    def is_alive(self) -> bool:
        """False once the reader has given up on the device."""
        return self._running

    def release(self):
        with _REGISTRY_LOCK:
            self._refs -= 1
            if self._refs > 0:
                return
            _STREAMS.pop(self.index, None)
        self._running = False
        # Block until this device's cv2.VideoCapture is actually closed before
        # returning. A device tolerates only one capture at a time -- without
        # this, a caller that immediately re-acquires the same index (a new
        # CameraStream, on a new thread) can open a second cv2.VideoCapture
        # while this one is still mid-read or mid-release, which is a known way
        # to hard-crash (segfault) the process rather than raise a catchable
        # Python exception.
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    # ── frames ──────────────────────────────────────────────────────────────

    def frames_read(self) -> int:
        """How many frames the device has delivered, to tell a new one from the last."""
        return self._frames_read

    def peek(self) -> Optional[np.ndarray]:
        """Most recent frame, not copied and read-only, for drawing on screen.
        Copying a 4K frame takes about 30 ms; use latest() for one to change."""
        with self._frame_lock:
            return self._frame

    def preview(self) -> Optional[np.ndarray]:
        """Most recent frame at no more than PREVIEW_MAX, read-only, for a live
        view that shows the whole picture. Made on the reader's thread, so the
        window's thread does not shrink 4K frames itself."""
        with self._frame_lock:
            return self._preview

    def latest(self) -> Optional[np.ndarray]:
        """Most recent frame without waiting, or None if none captured yet."""
        with self._frame_lock:
            return self._frame.copy() if self._frame is not None else None

    def read(self, timeout: float = 5.0, settle_frames: int = 30) -> Optional[np.ndarray]:
        """Newest frame, once the device has produced at least `settle_frames`.

        The settle count lets auto-exposure stabilise on a stream that has just
        been opened; an already-running preview satisfies it immediately because
        the counter is cumulative over the stream's life. 30 frames is ~1s at
        30fps -- judging a cold device sooner than that matches a template
        against a still-darkening frame and scores it far below what the same
        part scores once exposure settles.
        """
        if not self.wait_until_open(timeout):
            return None
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._frame_lock:
                if self._frames_read >= settle_frames and self._frame is not None:
                    return self._frame.copy()
            if not self._running:
                return None
            time.sleep(0.02)
        with self._frame_lock:
            return self._frame.copy() if self._frame is not None else None

    def read_after(self, count: int, timeout: float = 2.0, *,
                   copy: bool = True) -> Tuple[Optional[np.ndarray], int]:
        """The first frame read after the `count`-th, and its number.

        Gives (None, count) if none arrives in `timeout`. Number 0 asks for
        the next frame once the device has settled, as read() does, so a
        caller can collect several fresh frames one after another. With
        `copy=False` the frame is shared and read-only, like peek(). The
        reader publishes a new array instead of overwriting this one.
        """
        if not self.wait_until_open(timeout):
            return None, count
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._frame_lock:
                if self._frame is not None and self._frames_read > count \
                        and self._frames_read >= 30:
                    return (self._frame.copy() if copy else self._frame), self._frames_read
            if not self._running:
                break
            time.sleep(0.005)
        return None, count


def acquire(index: int, width: int = 1920, height: int = 1080) -> Optional[CameraStream]:
    """Reference-counted handle to the stream for `index`. Call release() when done."""
    if index < 0:
        return None
    with _REGISTRY_LOCK:
        stream = _STREAMS.get(index)
        if stream is None:
            stream = CameraStream(index, width, height)
            _STREAMS[index] = stream
            stream._refs = 1
            stream._start()
        else:
            stream._refs += 1
    return stream


def is_live(index: int) -> bool:
    with _REGISTRY_LOCK:
        return index in _STREAMS


def grab(index: int, width: int = 1920, height: int = 1080,
         timeout: float = 5.0) -> Optional[np.ndarray]:
    """One frame from `index`, reusing a live stream if one is already open."""
    stream = acquire(index, width, height)
    if stream is None:
        return None
    try:
        return stream.read(timeout=timeout)
    finally:
        stream.release()


# How long take_still() waits for the picture to stop moving
STILL_TIMEOUT_S = 3.0
# The width frames are compared at, and the share of the picture that has to
# change for something in it to have moved: about a cable's edge
_STILL_WIDTH = 480
_STILL_SHARE = 0.001


def _for_comparing(frame: np.ndarray) -> np.ndarray:
    height = max(1, round(frame.shape[0] * _STILL_WIDTH / frame.shape[1]))
    small = cv2.resize(frame, (_STILL_WIDTH, height), interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(small, (3, 3), 0)


def take_still(index: int, width: int, height: int, count: int,
               timeout: float = STILL_TIMEOUT_S) -> Tuple[list, bool]:
    """`count` frames in a row in which nothing moves, all taken after this
    call, and whether they were still.

    If the picture is still moving after `timeout`, the newest frames are
    given with False. Without a camera, or when it stops, there are fewer
    frames or none. The frames are shared and read-only, like peek().
    """
    stream = acquire(index, width, height)
    if stream is None:
        return [], False
    try:
        frames, first = [], None
        seen = stream.frames_read()
        deadline = None
        while True:
            # The first may wait for the camera to open and settle
            frame, seen = stream.read_after(seen, timeout=2.0 if frames else 5.0, copy=False)
            if frame is None:
                return frames, False
            now = time.monotonic()
            deadline = deadline or now + timeout
            small = _for_comparing(frame)
            moved = (first is not None
                     and (small.shape != first.shape
                          or np.count_nonzero(cv2.absdiff(small, first) > _MOVED_LEVEL)
                          > _STILL_SHARE * small.size))
            if first is None or (moved and now < deadline):
                frames, first = [], small
            frames.append(frame)
            if len(frames) >= count:
                return frames[-count:], not moved
    finally:
        stream.release()


class Recording:
    """Frames taken earlier, read like a CameraStream."""

    def __init__(self, frames):
        self._frames = list(frames)

    def frames_read(self) -> int:
        return 0

    def read_after(self, count: int, timeout: float = 0.0, *,
                   copy: bool = True) -> Tuple[Optional[np.ndarray], int]:
        if count >= len(self._frames):
            return None, count
        frame = self._frames[count]
        return (frame.copy() if copy else frame), count + 1

    def release(self):
        pass
