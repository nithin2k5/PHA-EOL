"""
tools/test_stripe_pictures.py
=============================
Runs the stripe check on the pictures saved by save_stripe_pictures.py and
says which it got wrong. The part has to be taught first, in Vision Settings.

    venv\\Scripts\\python tools\\test_stripe_pictures.py PART-NUMBER
    venv\\Scripts\\python tools\\test_stripe_pictures.py PART-NUMBER cam2

A bad part judged OK is the worst mistake, so those are counted apart.
"""
import contextlib
import io
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]

import cv2                                              # noqa: E402
import numpy as np                                      # noqa: E402

from stripe_kinds import KINDS                          # noqa: E402
from vision_engine.stripes import stripe_check          # noqa: E402


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    part = sys.argv[1]
    source = sys.argv[2] if len(sys.argv) > 2 else "cam1"
    check = stripe_check.for_camera(source)
    if not check.has_model(part):
        sys.exit("%s isn't taught on %s." % (part, source))
    folder = os.path.join(ROOT, "stripe_pictures", source,
                          re.sub(r"[^A-Za-z0-9._-]", "_", part).strip("."))
    total = right = passed_bad = slowest = 0
    for kind, label, want in KINDS:
        path = os.path.join(folder, kind)
        names = sorted(os.listdir(path)) if os.path.isdir(path) else []
        good = 0
        for name in names:
            frame = cv2.imdecode(np.fromfile(os.path.join(path, name), np.uint8),
                                 cv2.IMREAD_COLOR)
            if frame is None:
                print("  %s/%s can't be read" % (kind, name))
                continue
            with contextlib.redirect_stdout(io.StringIO()):
                result = check.inspect(part, frame)
            slowest = max(slowest, result.processing_time_ms)
            total += 1
            if result.judgement == want:
                good += 1
                continue
            passed_bad += result.ok
            print("  %s/%s: %s, should be %s%s" % (kind, name, result.judgement, want,
                                                  " - " + result.error if result.error else ""))
        right += good
        print("%-18s %d of %d right" % (label, good, len(names)))
    if not total:
        sys.exit("No pictures in %s." % folder)
    print("\n%d of %d right. Bad parts judged OK: %d. Slowest picture: %d ms."
          % (right, total, passed_bad, slowest))


if __name__ == "__main__":
    main()
