---
title: Cameras and lighting
description: Place the front and wrist cameras of a real SO-101 where the simulator's cameras are, check the view with the grid mat's ArUco markers, and light the scene so recording and evaluation see the same thing.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Guides · Real SO-101
{ .eyebrow }

# Cameras and lighting

A vision policy only knows the pictures it was trained on. Move the camera five centimetres, or turn on a
desk lamp, and the same table looks different to it. This guide puts the real cameras where the simulator's
are, checks the view with the [grid mat](grid-mat.md)'s markers, and sets up light that stays the same from
the first recorded episode to the last evaluation trial.
{ .lead }

Four terms carry this page:

- The **front camera** is the fixed camera that looks at the whole workspace; the **wrist camera** rides on
  the gripper, if your kit has one. Benchtop Lab's tasks and datasets name them `front` and `wrist`, so give
  them those names when you configure them in LeRobot (below).
- The **field of view** (FOV) is the angle a camera sees. The **vertical** FOV is the angle from the top to the
  bottom of the image.
- **Auto exposure** and **auto white balance** are a camera's habits of brightening a dark picture and
  re-tinting it to look neutral. They change the image every time the scene changes, so we turn them off.
- A **key light** is the main lamp; a **fill light** is a weaker one from the other side that softens the key
  light's shadows.

## The front camera

The simulator's front camera stands opposite the arm, raised and a little to the robot's right, so the
gripper does not hide the workspace. Measured on the mat, in the arm's base frame (millimetres, `x` forward,
`y` to the robot's left, `z` up from the table):

<dl class="spec">
  <dt>Lens position</dt><dd>x = 700, y = −200, z = 400 mm</dd>
  <dt>On the mat</dt><dd>390 mm beyond the grid's far edge, 200 mm to the right of the centre line, 400 mm up</dd>
  <dt>Aimed at</dt><dd>x = 170, y = 0, z = 70 mm: 7 cm above a point 1 cm beyond zone A2's cross</dd>
  <dt>Vertical FOV</dt><dd>40°</dd>
  <dt>Image</dt><dd>640 × 480 at 30 fps for real recordings (the simulator renders 128 × 128 by default)</dd>
</dl>

So the camera faces the robot: in its image the arm's base is at the top and row `C` of the mat nearest the
camera, at the bottom. That is expected; it is how the simulator sees the scene too.

1. Mount the camera on something rigid: a small tripod or a clamp on the table edge. A camera on a
   monitor or a stack of books moves when you touch the table.
2. Measure out its position with a tape measure from the mat: 390 mm beyond the grid's far edge (beyond row
   `C`), 200 mm to the right of the centre column (the column `3` side), lens 400 mm above the table.
3. Aim it at zone `A2`. A 7 cm object standing on `A2`'s cross makes a good target: centre its top in the
   image.
4. If your camera's field of view is much wider than 40° vertically, the mat looks smaller than in the
   simulator. Keep the position and aim; do not crop or zoom in software unless you do the same to the
   training data.
5. Write the measurements down and take a photo of the setup. You need both to rebuild the setup after
   moving anything, and to tell others exactly how your results were recorded.

!!! tip "Check the view with the markers"

    From the simulator's pose, a 640 × 480 image holds all four ArUco markers and all nine zones, each marker
    about 27 to 38 pixels wide (a test projects them through the simulator's camera). If your camera sees all four
    markers, it sees the whole grid.

Save a frame from every camera with LeRobot (it writes them to `outputs/captured_images`):

```bash
uv run lerobot-find-cameras opencv
```

Then look for the markers with OpenCV, which LeRobot already installs. Save this as `find_markers.py`:

```python
import sys

import cv2

frame = cv2.imread(sys.argv[1])
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(frame)
found = sorted(int(i) for i in ids.ravel()) if ids is not None else []
print(f"markers found: {found}")
print(
    "all four corners visible"
    if found == [0, 1, 2, 3]
    else "move or widen the camera: some corners are missing"
)
```

and run it on the saved front-camera image (`uv run python find_markers.py <image>`). On a 150 dpi
rendering of the A3 mat's PDF it prints:

```console
markers found: [0, 1, 2, 3]
all four corners visible
```

A real photo prints the same once the camera sees every corner. A missing id names the corner it cannot
see: `0` far left, `1` far right, `2` near right, `3` near left, as printed next to each marker. No marker at
all usually means glare, blur or too little light.

LeRobot takes the cameras as part of the robot's configuration; this names them as Benchtop Lab expects, at
the image size and rate above (find each camera's index with `lerobot-find-cameras opencv`):

```bash
--robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30} }"
```

## The wrist camera

Not every SO-101 kit has a wrist camera (state-based policies need no camera at all; the vision project
P4 trains on front and wrist images). If yours has one, it moves with the gripper, so there is nothing to
place; the simulator's wrist camera has a 61° vertical field of view. Check that the mount is tight (a
wrist camera that has rotated by a few degrees shows every grasp from a different angle) and that its cable
cannot catch on the arm through the whole range of motion: move the arm by hand, power off, before the
first run.

## Lighting

The simulator lights its table with a key light high above and to the robot's right, and a fill light at
about a quarter of its brightness from the robot's left. Recreate that, then keep it fixed:

- **Use lamps you control, not daylight.** A window changes colour and direction through the day; close the
  blinds or work away from it.
- **Key light** above and to the robot's right, about 1.5 m up, pointing down at the grid. **Fill light**
  from the robot's left, dimmer, so the arm's shadow on the mat is soft rather than black.
- **Diffuse it.** LED panels or lamps with shades, or bounce light off a white wall or ceiling. A bare bulb
  makes hard shadows that move with the arm and glints on the cube.
- **Neutral white**, around 4000–5000 K, and the same lamps every session. Do not mix warm and cool bulbs.
- **No glare on the mat.** Matte paper, no lamination; from the camera, the paper must not shine.
- **Fix the camera's exposure and white balance** once the light is set, so the image does not brighten when
  the dark arm moves into view. On Linux, `v4l2-ctl --list-ctrls` (from the `v4l-utils` package) lists your
  camera's controls; turn off the automatic exposure and white balance it lists and set fixed values. The
  control names differ between cameras, so read the list rather than copying names from elsewhere.

!!! note "Predict, then test"

    Predict which zones get darker when the arm reaches into row `C` with only the key light on. Turn the
    fill light off, move the arm there by hand (power off) and look at the front camera's image. The zones in
    the arm's shadow are the ones a vision policy finds hardest; the fill light is what keeps them readable.

The simulator's `lighting` perturbation changes the light's intensity, direction and colour to test how much
a policy depends on it. A policy that fails there will fail when a cloud passes the window, so keep the real
light as fixed as you can and measure robustness in simulation, where it is cheap.

## Before every session

- [ ] Camera positions and aims match your notes (or the photo); nothing has been bumped.
- [ ] All four markers are found in a fresh front-camera frame.
- [ ] Same lamps, same positions, blinds closed; exposure and white balance still fixed.
- [ ] Mat taped flat, the arm's base on its line and clamped.
- [ ] The [safety checklist](real-arm-safety.md#before-you-power-the-arm) is done.
