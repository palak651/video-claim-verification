# From a 3D scene to pixel boxes

How `project_boxes.py` works, in plain words.

## The idea

The scene file says where everything is in metres. A video only has pixels. A camera turns one into the other by one rule: **things twice as far away look half as big.**

## Three steps

**1. See the point from the camera.** The scene measures from its own centre. We need the position measured from the camera instead: how far right (X), how far up (Y) and how far in front (depth). The camera's matrix goes from camera to scene, so we use its inverse to go from scene to camera. This camera looks along its own negative Z axis, so `depth = -Z`.

**2. Turn the lens into pixels.** The lens is 28 mm and the sensor is 36 mm wide. The picture is 640 pixels wide, so:

`f = 28 / 36 × 640 = 497.8 pixels`

A longer lens gives a bigger `f`, which means more zoom.

**3. Divide by depth.** The middle of a 640×360 picture is (320, 180):

- `x = 320 + f × X / depth`
- `y = 180 − f × Y / depth` (minus, because pixel rows count downwards)

## Worked example

Head joint of the person in yellow, frame 0 of `street_crossing`:

| Step | Value |
|---|---|
| In the scene (metres) | (-1.000, -3.600, 1.645) |
| Camera position | (4.500, -5.600, 1.600) |
| From the camera | 2.746 left, 0.484 up, 5.146 in front |
| x | 320 + 497.8 × (-2.746) / 5.146 = **54** |
| y | 180 − 497.8 × 0.484 / 5.146 = **133** |

## From points to a box

- **Person:** project every body joint (widened by the body's thickness there) and the corners of the clothes and head. The box is the smallest rectangle around them all.
- **Object:** project the 8 corners of its 3D box and do the same.
- The box is cut at the picture edge. It is `null` when nothing is in view or the scene hides the object.

## How accurate it is

Checked on every frame against exact object masks exported by CodeV's renderer. "Overlap" is IoU: shared area divided by total area, where 1 is perfect. "Centre error" is how far the box centre is from the mask's centre.

| Scene | Object | Frames visible | Frames visible without a box | Mean overlap | Middle (median) centre error |
|---|---|---|---|---|---|
| street_crossing | person in yellow | 144 | 0 | 0.87 | 3.4 px |
| street_crossing | person in green | 144 | 0 | 0.92 | 1.1 px |
| street_crossing | car | 113 | 0 | 0.84 | 3.1 px |
| ball_kick | person | 114 | 0 | 0.90 | 1.0 px |
| ball_kick | ball | 120 | 0 | 0.59 | 0.3 px |

A centre error of 3.4 px is about 0.5% of the picture width. The smallest position error the study will test is 5%.

The first version used body joints only. Overlap for the two people in `street_crossing` was 0.68 and 0.81, because joints leave out clothes and head. Adding those parts fixed most of it.

## Known limits

- **Hidden objects still get a full box.** The box shows where the whole object is, even behind something else. This lowers the car's overlap while the person in yellow stands in front of it. Occlusion needs the masks.
- **Objects at the picture edge get poor boxes.** When only a sliver is visible, the box keeps the height of the whole object. As the `ball_kick` person leaves the picture, the centre error reaches 92 px. Skip frames where a box touches the edge when measuring position.
- **Boxes are loose**, because corners of a 3D box stick out past a round or tapered shape. The box also grows when an object turns, since it stays lined up with the scene's axes. The rolling ball shows both: its overlap is under 0.5 in 45 of 120 frames. Its centre stays accurate.
- **Only people and things set to move get boxes.** A parked car with no movement is skipped, like the road. Scenes that test counting will need to name such objects.
- **A hand can stick out** of a person's box by up to 6 px, because hands are not in the joint list.
- An object that is partly behind the camera gets an approximate box.
