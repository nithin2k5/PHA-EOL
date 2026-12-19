"""
tools/camera_load_test.py
=========================
How hard a camera works the PC: frames a second delivered and CPU used,
with Media Foundation decoding on the processor or on the graphics chip,
at several frame rates, all at the camera's saved size.

Run from the project folder, with EOL Tester closed so the camera is free:

    venv\\Scripts\\python tools\\camera_load_test.py            (camera 1)
    venv\\Scripts\\python tools\\camera_load_test.py cam2

Each setting runs in a process of its own, as the decoding switch must be
set before OpenCV loads. CPU is this program's own, as a share of the whole
PC: decoding on the graphics chip is partly done by Windows' camera service
instead, so watch Task Manager's total as well.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECONDS = 8


def _one(index, width, height, fps):
    import cv2
    t0 = time.time()
    cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fps:
        cap.set(cv2.CAP_PROP_FPS, fps)
    ok, frame = cap.read()
    if not ok:
        print("no picture")
        return
    opened = time.time() - t0
    for _ in range(10):         # let it settle
        cap.read()
    n, wall0, cpu0 = 0, time.time(), time.process_time()
    while time.time() - wall0 < SECONDS:
        ok, frame = cap.read()
        n += ok
    wall, cpu = time.time() - wall0, time.process_time() - cpu0
    cap.release()
    print("%dx%d  %5.1f fps  CPU %3.0f%% of the PC  opened in %.1f s"
          % (frame.shape[1], frame.shape[0], n / wall,
             100 * cpu / wall / (os.cpu_count() or 1), opened))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        _one(*[int(v) for v in sys.argv[2:6]])
        return
    sys.path.insert(0, HERE)
    from vision_engine import load_camera_config
    source = sys.argv[1] if len(sys.argv) > 1 else "cam1"
    index, width, height = load_camera_config(source)
    if index < 0:
        print("%s is not set up" % source)
        return
    print("%s: camera %d at %dx%d, %d s each, on %d logical processors\n"
          % (source, index, width, height, SECONDS, os.cpu_count() or 0))
    for hw in ("0", "1"):
        for fps in (0, 15, 10):
            label = "%s, %s" % ("graphics chip" if hw == "1" else "processor   ",
                                "%2d fps asked" % fps if fps else "camera's own fps")
            print(label.ljust(36), end=" ", flush=True)
            env = dict(os.environ, OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=hw,
                       OPENCV_LOG_LEVEL="ERROR")
            out = subprocess.run([sys.executable, os.path.abspath(__file__), "--one",
                                  str(index), str(width), str(height), str(fps)],
                                 env=env, capture_output=True, text=True, timeout=120)
            errors = out.stderr.strip().splitlines()
            print(out.stdout.strip() or (errors[-1] if errors else "failed"))


if __name__ == "__main__":
    main()
