# Cable stripe inspection

## Teaching a part

1. In Vision Settings, select the camera and the resolution used on the line.
   Start with 1280 × 720 on Core i3 and i5 PCs. If two bands blend together
   in the picture, check focus and lighting or try 1920 × 1080.
2. Open **Teach Stripes** and capture a known-good cable. Use the exact
   part number. A still image must match the production camera resolution.
3. Draw the cable ROI along the wire, including a little background on
   each side. Draw the stripes ROI inside it around one group of bands.
   Include the first and last bands in full. The application can extend
   the box along the cable to include plain jacket at each end.
4. Check each outline and choose the jacket colour, stripe colour and
   count from the part specification. Repeat for each group and save.
   Use separate groups for different colours.
5. Check a known-good cable and known defects at the selected resolution.
   Include a missing band, an extra band and a wrong colour. Verify that
   the result and outlines agree with the cable in the picture.

A single group can move along its cable ROI between parts. For multiple
groups, draw distinct boxes at the expected positions. All groups must
match on the same steady frames during a live inspection.

## Reading the result

- **OK** means the cable and all taught groups matched.
- **NG** indicates a part mismatch. Check the reported count and colours.
- **ERROR** means the check could not make a reliable decision. Check
  the camera feed, cable position, reflections, focus and resolution.
  A jacket that blends into the background may need better contrast.

Re-teach a part after changing camera resolution or when the application
marks the old recipe for re-teaching. A recipe belongs to its camera.

The Windows build includes the program and colour presets. Station settings
and taught parts are separate. Keep the existing machine configuration
and `vision_models` folder with the production installation.
