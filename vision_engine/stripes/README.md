# Cable stripe inspection

The stripes are found by their paint first (`bands.py`). The cable's edges
don't have to show, and its ends can be outside the picture. `stripe_check.py`
teaches and keeps the parts, and judges the camera's frames.

## Placing the camera

- Point it at the stretch of cable where the stripes can be. Get close: a
  stripe should be 20 px wide or more in the picture. Under 8 px is risky.
- Something has to show the cable besides the paint: one edge, or the
  reflection along it.
- Fix the exposure, white balance and focus, and use soft, even light. The
  check allows small changes in light and gives ERROR for large ones.
- Keep spare cables out of the cable ROI. A second striped cable in it gives
  ERROR.

## Teaching a part

1. In Vision Settings, select the camera and the resolution used on the line.
2. Open **Teach Stripes** and capture a known-good cable. Use the exact
   part number. A still image must match the production camera resolution.
3. Draw the cable ROI along the cable over everywhere the stripes can be, as
   narrow as the cable's movement allows. Draw the stripes ROI inside it
   round one whole group of bands, with a little plain cable at each end.
4. Check each outline and choose the jacket colour, stripe colour and
   count from the part specification. Repeat for each group and save.
   Use separate groups for different colours.
5. Check a known-good cable and known defects.

A single group can move along its cable ROI between parts. For multiple
groups, draw distinct boxes at the expected positions. All groups must
match on the same steady frames during a live inspection.

Parts taught with the check before this one have to be taught again. Their
old files are kept in `before_redo` in the camera's folder in
`vision_models`. To go back to the old program, copy them back up a folder.

## Reading the result

- **OK** means the cable and all taught groups matched.
- **NG** means the part doesn't match: the count, a colour, the spacing or
  the cable's colour.
- **ERROR** means there is no cable, or the picture can't be judged: blur,
  light, something over the cable, or stripes of the right colour but another
  thickness than taught.

## Testing on real pictures

Close EOL Tester, then on the line PC:

    venv\Scripts\python tools\save_stripe_pictures.py cam1

Save about five pictures of each kind, moving the cable a little each time.
Teach the part, then see which pictures the check gets wrong:

    venv\Scripts\python tools\test_stripe_pictures.py PART-NUMBER cam1

Re-teach a part after changing the camera's place or resolution. A recipe
belongs to its camera.

The Windows build includes the program and colour presets. Station settings
and taught parts are separate. Keep the existing machine configuration
and `vision_models` folder with the production installation.
