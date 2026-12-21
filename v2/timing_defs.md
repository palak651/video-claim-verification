# Start and stop times: one shared definition

How the moment an object starts and stops moving is read differs by source. The scene script knows
the authored motion, the clay threshold in `make_facts.py` turns positions into a speed, and a person
marking the photoreal redraw judges by eye. This note puts one written definition next to all three,
tabulates how far apart they land, and counts how many saved v1 timing statements would change label
if the definition were used everywhere.

The earlier version measured "at rest" as staying within 5 % of the object's width of the final
position. On a gradual slow-down an object is already inside that band while it still visibly
creeps, so STOP came too early: for the blue car of `timing_3` it gave 3.25 s against a script stop
of 4.50 s and a hand mark of 4.79 s. That rule is now only one candidate, kept for comparison, and a
speed rule was chosen on the tuning scenes.

All numbers come from `v2/timing_defs.py`, which writes `v2/timing_defs.json`. Twenty-four frames per
second, clips of 6 s (144 frames), 40 scenes. Times are in seconds.

## The rules

**Speed rule (chosen).**

> Frame f is **moving** when the centre travelled more than **f % of the object's width per frame**,
> averaged over the k frames on each side (clipped at the clip ends):
> `|centre(f+k) - centre(f-k)| / (frames between) / width(f) > f %`.
> **START** is the first frame of the first moving run at least **0.25 s** long. **STOP** is the
> frame after the last such run. If the last run reaches the last frame, there is no STOP.

The chosen values are f = 0.25 % and k = 1. With k = 1 the speed at frame f compares frame f-1 with
f+1, so the plain frame step is the unit. k = 3 and k = 6 smooth the step over 6 and 12 frames.

**Displacement rule (old, one candidate).**

> An object is **at rest** while its centre stays within **5 % of its own width** of one position.
> **START** is the first frame more than 5 % away from the starting rest position, staying away for
> 0.5 s. **STOP** is the frame after the last frame more than 5 % away from the ending rest
> position, and the next 0.5 s must be within 5 %.

The rest positions are medians over the first and last 0.5 s.

Both rules need only a centre and a width per frame, so a person and a script can apply them. The
moving frames are `start <= frame < stop`.

## How the rule was chosen

Only the 10 tuning scenes of `score.py` were used. For every candidate the absolute difference to the
script start and stop times was pooled over all objects on the clay boxes (34 events), and the median
was minimised. The script is the authored truth for the clay render. A candidate must report every
script event to be eligible. Ties go to the smaller 90th percentile, then max, then name.

| Rule | n | Median | 90th | Max |
|---|---|---|---|---|
| speed 0.25 % k=1 (chosen) | 34 | 0.042 | 0.083 | 1.000 |
| speed 0.5 % k=1 | 34 | 0.042 | 0.113 | 1.000 |
| speed 1 % k=1 | 34 | 0.042 | 0.125 | 1.000 |
| speed 0.25 % k=3 | 34 | 0.083 | 0.125 | 1.083 |
| speed 0.5 % k=3 | 34 | 0.083 | 0.154 | 1.083 |
| speed 1 % k=3 | 34 | 0.083 | 0.154 | 1.083 |
| disp 5 % hold 0.5 s | 34 | 0.104 | 0.237 | 0.958 |
| speed 1 % k=6 | 34 | 0.167 | 0.279 | 1.167 |
| speed 0.25 % k=6 | 34 | 0.188 | 0.250 | 1.208 |
| speed 0.5 % k=6 | 34 | 0.208 | 0.250 | 1.208 |
| speed 2 % k=1 | 32 | 0.062 | 0.250 | 1.000 |
| speed 2 % k=3 | 32 | 0.104 | 0.250 | 1.042 |
| speed 2 % k=6 | 32 | 0.167 | 0.292 | 1.125 |

`speed 0.25 % k=1` has the smallest median (0.042 s, one frame), and the smallest 90th among the
three rules that tie at that median (0.25 %, 0.5 % and 1 %, all k=1). The old displacement rule has
median 0.104 s. The 2 % rules miss 2 of the 34 script events and are ranked after all rules that
report every event.

## On the 30 test scenes

This table was not used to choose. Absolute differences in seconds, median / 90th / max.
"vs script" is on clay boxes, "vs clay" against the clay threshold of `make_facts.py`, "vs mark"
against the hand marks on the photoreal redraw. Every cell has n = 86 (script), 88 (clay) or 85
(mark) paired events.

| Rule | vs script | vs clay | vs mark |
|---|---|---|---|
| disp 5 % hold 0.5 s | 0.083 / 0.250 / 1.250 | 0.042 / 0.208 / 0.500 | 0.125 / 0.417 / 1.542 |
| speed 0.25 % k=1 (chosen) | 0.042 / 0.083 / 1.042 | 0.083 / 0.125 / 0.583 | 0.042 / 0.233 / 1.208 |
| speed 0.5 % k=1 | 0.042 / 0.083 / 1.292 | 0.042 / 0.125 / 0.542 | 0.042 / 0.250 / 1.583 |
| speed 1 % k=1 | 0.042 / 0.167 / 1.833 | 0.042 / 0.167 / 1.083 | 0.042 / 0.342 / 2.125 |
| speed 0.25 % k=3 | 0.083 / 0.125 / 1.125 | 0.125 / 0.167 / 0.583 | 0.083 / 0.250 / 1.208 |
| speed 0.5 % k=3 | 0.083 / 0.125 / 1.292 | 0.125 / 0.167 / 0.542 | 0.083 / 0.250 / 1.583 |
| speed 1 % k=3 | 0.083 / 0.167 / 1.833 | 0.083 / 0.167 / 1.083 | 0.083 / 0.292 / 2.125 |
| speed 0.25 % k=6 | 0.208 / 0.250 / 1.250 | 0.250 / 0.292 / 0.667 | 0.208 / 0.292 / 1.167 |
| speed 0.5 % k=6 | 0.167 / 0.250 / 1.292 | 0.208 / 0.250 / 0.583 | 0.167 / 0.275 / 1.583 |
| speed 1 % k=6 | 0.125 / 0.250 / 1.833 | 0.167 / 0.250 / 1.083 | 0.125 / 0.292 / 2.125 |
| speed 2 % k=1 | 0.042 / 0.292 / 2.583 | 0.042 / 0.292 / 1.833 | 0.083 / 0.483 / 2.875 |
| speed 2 % k=3 | 0.083 / 0.375 / 2.583 | 0.083 / 0.262 / 1.833 | 0.083 / 0.417 / 2.875 |
| speed 2 % k=6 | 0.146 / 0.354 / 2.583 | 0.167 / 0.333 / 1.833 | 0.125 / 0.417 / 2.875 |

The chosen rule ties for the smallest median against the script (0.042 s) and against the marks
(0.042 s), and has the smallest 90th against the script (0.083 s). Against the marks its 90th is
0.233 s. It is a little farther from the clay threshold than the displacement rule (median 0.083
against 0.042 s), which is expected: both are speed thresholds, but one is in metres per second in
3D and the other in width per frame in the picture.

The three fixed sources over all scenes:

| Pair | n | Median | 90th | Max |
|---|---|---|---|---|
| script - clay | 120 | 0.042 | 0.083 | 0.875 |
| script - mark | 119 | 0.083 | 0.383 | 1.208 |
| clay - mark | 119 | 0.083 | 0.392 | 1.250 |

The script and the clay threshold agree to about a frame. The marks are further from both, and cars
are the worst case. The photoreal clip is a redraw, so a mark comparison mixes the definition, the
redraw and the marker. Two mark stops at the clip end mean "never stops" and are left out
(`roles_5` blue car and red car).

## The blue car in timing_3

| Source | Stop (s) |
|---|---|
| script | 4.50 |
| clay threshold | 3.75 |
| hand mark | 4.79 |
| old displacement rule | 3.25 |
| chosen speed rule | 3.583 |
| best in the grid (0.25 % k=6) | 3.625 |

No candidate lands within 0.25 s of the script stop; the best gap is 0.875 s. This is reported, not
hidden. The car eases out: its 3D step is 0.0027 m per frame at 4.0 s and 0.0003 m at 4.33 s, and the
drawn box moves 0.1 px at 4.0 s and not at all by 4.17 s. A threshold on boxes rounded to 0.1 px
cannot follow that tail. The script marks the last frame with any authored motion, the clay
threshold uses 0.15 m/s, and the marker looked at the redraw, so the three sources do not mean the
same thing by "stop" here.

## v1 timing statements

A statement is taken as true when its claimed time is within 0.125 s of the event time: half the
smallest error v1 used (0.25 s). The old label is the saved v1 `holds` field.

**Clay: 9 of 240 statements change label** with the chosen rule (7 true to false, 2 false to true;
2 starts, 7 stops; 8 people, 1 car). The old rule changed 29. The median shift between the claimed
and the rule time is 0.166 s, the largest 0.583 s.

| Scene | Statement | Object | Event | Claimed | Rule | Label |
|---|---|---|---|---|---|---|
| count_2 | count_2-06 | red_person | start | 0.88 | 1.000 | False -> True |
| count_3 | count_3-05 | blue_person | stop | 3.96 | 4.083 | True -> False |
| kick_roles | kick_roles-04 | person_red | stop | 2.21 | 2.500 | True -> False |
| kick_roles | kick_roles-06 | person_red | stop | 2.46 | 2.500 | False -> True |
| roles_3 | roles_3-04 | blue_person | stop | 2.38 | 2.542 | True -> False |
| roles_4 | roles_4-04 | red_person | start | 1.62 | 1.042 | True -> False |
| roles_8 | roles_8-05 | purple_person | stop | 3.92 | 4.083 | True -> False |
| timing_3 | timing_3-05 | blue_car | stop | 3.75 | 3.583 | True -> False |
| timing_5 | timing_5-05 | yellow_person | stop | 5.46 | 5.583 | True -> False |

The two false-to-true rows sit within 0.125 s of the rule time by luck. `roles_4` red_person is the
crouch case: the box moves while the root does not, so the rule sees movement the script does not.

**Photoreal: 0 of 239 statements change with certainty.** The speed rule is not applied there.
Only 3 to 6 boxes per object were drawn, and a straight line between them spreads the motion so
thin that a speed threshold would measure the interpolation, not the video. The displacement bound
from those boxes is unchanged: 102 statements keep their label for sure, 137 are uncertain.

**Total: 9 of 479 statements change label with certainty** (240 clay, 239 photoreal).

## Sensitivity

The count depends strongly on f and k:

| Rule | Changed clay statements |
|---|---|
| disp 5 % hold 0.5 s | 29 |
| speed 0.25 % k=1 (chosen) | 9 |
| speed 0.5 % k=1 | 9 |
| speed 1 % k=1 | 14 |
| speed 0.25 % k=3 | 33 |
| speed 0.5 % k=3 | 22 |
| speed 1 % k=3 | 14 |
| speed 0.25 % k=6 | 81 |
| speed 0.5 % k=6 | 77 |
| speed 1 % k=6 | 58 |
| speed 2 % k=1 | 33 |
| speed 2 % k=3 | 28 |
| speed 2 % k=6 | 47 |

The range is 9 to 81. The chosen rule is at the low end. A centred window of k frames on each side
delays the end of a run by about k/2 frames, and 0.125 s is only 3 frames, so much of the rise for
k=6 is smoothing bias rather than a different reading of the video. Among the rules that tie on the
tuning median the counts are 9, 9 and 14. The number is not robust to the exact threshold; the
earlier claim that the result did not hinge on the exact value is withdrawn.

## How to rerun

From `video-claim-verification/` in PowerShell:

```
python v2\test_timing_defs.py
python v2\timing_defs.py
```

The first runs the 51 unit tests (about 2 s). The second reads the scenes, the marks and the saved
v1 statements and rewrites `v2/timing_defs.json` (about 4 s); the tables above are taken from it.
Both are deterministic and use no network, GPU or model.

## Limits

- One person marked the clips once. There is no second marker to separate a definition effect from
  a marking habit.
- The photoreal clip is a redraw of the clay scene. Every mark comparison mixes the definition, the
  redraw and the marker. Cars differ most, up to about 1.5 s.
- The marks record the first travelling frame, while the script and clay threshold record the last
  rest frame. Starts are one frame apart by convention.
- The speed threshold is a choice (f, k, 0.25 s run) fitted to the script on 10 tuning scenes. The
  script is the authored truth, not a human judgement, and the range above shows how much the
  statement count moves with the choice.
- A centred window biases the end of a run late for k > 1; this is visible in the test table.
- The box track is the clay scene's true projected extent, rounded to 0.1 px. Motion below about
  0.1 px per frame cannot be seen, which is why no rule follows the `timing_3` car to 4.5 s.
- The photoreal statement count is a bound, not a measurement.
- The 0.125 s tolerance decides the false-to-true rows.
- Events already moving at the first frame or still moving at the last have no full span; censored
  mark stops are left out of the differences.
- The numbers are descriptive. No statistical test was run.
