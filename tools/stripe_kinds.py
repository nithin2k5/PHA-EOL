"""The kinds of picture tools/save_stripe_pictures.py sorts into folders, and
the verdict tools/test_stripe_pictures.py expects for each."""
KINDS = (
    # folder, button, right verdict
    ("good", "Good part", "OK"),
    ("missing", "Missing stripe", "NG"),
    ("extra", "Extra stripe", "NG"),
    ("wrong_colour", "Wrong colour", "NG"),
    ("no_stripes", "No stripes at all", "NG"),
    ("empty", "Empty fixture", "ERROR"),
)
