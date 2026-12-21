# Position claims: start vs end

Built by `v2/position_split.py` from the saved v1 answers. No model was run.

## What was measured

- Data: the saved answers of both v1 runs, `results/kaggle_run2/files` (clay) and `results/colab_photoreal/files` (photoreal). Each run has 40 scenes. The 10 `TUNING` scenes in `score.py` set the limits; the other 30 are scored.
- Claim: "At the start (or end) of the video, <object> is in the left (middle, right) third of the picture." Every object at every moment gives one true claim and two wrong ones. A wrong claim's error is its distance from the claimed third, in % of the picture width; a true claim has error 0.
- Noticed: the checker rejects the claim, meaning its doubt is above the limit (`score.py`'s rule). The tracker's doubt is the distance between the claim and the tracked box; Qwen's is 1 - P(Yes). The tracker starts from one true box per object on the first frame; Qwen gets no boxes.
- Limits: set on the 10 tuning scenes only by `score.limit_for`. "Per type" is one limit for each statement type; "shared" is one limit for all types. Intervals: 95 % percentile bootstrap over whole test scenes, 2000 draws, seed 0 (the same draws as `score.rate`). k/n are raw claim counts. "Scenes" is how many test scenes hold at least one claim in the row (start / end).

## Limits used

Set by `score.py` on the 10 tuning scenes. The tracker's limits are in its own units (seconds, % of width, objects); Qwen's are doubt, 1 - P(Yes), with no unit. The tracker's shared limit is not a v1 setting: it puts the tracker's doubts through score.py's shared-limit branch, which v1 uses for Qwen.

| Dataset | Checker | Scheme | Limits |
|---|---|---|---|
| clay | Tracker | per type | timing 0.3333, position 2.5000, count 2.0000, roles 0.0000 |
| clay | Tracker | shared | 1.0000 for every type |
| clay | Qwen | per type | timing 0.6584, position 0.7635, count 0.0016, roles 0.0737 |
| clay | Qwen | shared | 0.6225 for every type |
| photoreal | Tracker | per type | timing 0.4587, position 2.5000, count 0.0000, roles 0.0000 |
| photoreal | Tracker | shared | 0.1250 for every type |
| photoreal | Qwen | per type | timing 0.4844, position 0.8267, count 0.0007, roles 0.5312 |
| photoreal | Qwen | shared | 0.6077 for every type |

Note: the saved v1 `score.txt` prints one shared limit for Qwen. The per-type Qwen limits above come from the per-type branch of the same `score.py`, as in the per-type tables of the v1 report.

## Clay

30 test scenes, 402 position claims: 134 true and 268 wrong.

### Wrong claims noticed, one limit per type

| Error (% width) | Scenes (start / end) | Tracker start | Tracker end | Qwen start | Qwen end |
|---|---|---|---|---|---|
| 4-10 | 12 / 15 | 17/17 [100%, 100%] | 20/20 [100%, 100%] | 12/17 [40%, 94%] | 10/20 [26%, 77%] |
| 10-20 | 25 / 25 | 58/58 [100%, 100%] | 62/62 [100%, 100%] | 52/58 [80%, 98%] | 42/62 [57%, 78%] |
| 20-40 | 13 / 18 | 15/15 [100%, 100%] | 25/25 [100%, 100%] | 14/15 [78%, 100%] | 22/25 [75%, 100%] |
| 40-100 | 27 / 19 | 44/44 [100%, 100%] | 27/27 [100%, 100%] | 44/44 [100%, 100%] | 26/27 [88%, 100%] |

### Wrong claims noticed, one shared limit

| Error (% width) | Scenes (start / end) | Tracker start | Tracker end | Qwen start | Qwen end |
|---|---|---|---|---|---|
| 4-10 | 12 / 15 | 17/17 [100%, 100%] | 20/20 [100%, 100%] | 13/17 [48%, 100%] | 11/20 [31%, 81%] |
| 10-20 | 25 / 25 | 58/58 [100%, 100%] | 62/62 [100%, 100%] | 53/58 [83%, 98%] | 46/62 [65%, 83%] |
| 20-40 | 13 / 18 | 15/15 [100%, 100%] | 25/25 [100%, 100%] | 15/15 [100%, 100%] | 22/25 [75%, 100%] |
| 40-100 | 27 / 19 | 44/44 [100%, 100%] | 27/27 [100%, 100%] | 44/44 [100%, 100%] | 26/27 [88%, 100%] |

### False alarms on true claims, one limit per type

| Actual third | Scenes (start / end) | Tracker start | Tracker end | Qwen start | Qwen end |
|---|---|---|---|---|---|
| left | 26 / 14 | 0/28 [0%, 0%] | 0/14 [0%, 0%] | 0/28 [0%, 0%] | 0/14 [0%, 0%] |
| middle | 16 / 23 | 0/19 [0%, 0%] | 0/33 [0%, 0%] | 4/19 [5%, 42%] | 7/33 [9%, 38%] |
| right | 20 / 19 | 0/20 [0%, 0%] | 0/20 [0%, 0%] | 0/20 [0%, 0%] | 2/20 [0%, 24%] |

### False alarms on true claims, one shared limit

| Actual third | Scenes (start / end) | Tracker start | Tracker end | Qwen start | Qwen end |
|---|---|---|---|---|---|
| left | 26 / 14 | 0/28 [0%, 0%] | 0/14 [0%, 0%] | 1/28 [0%, 10%] | 0/14 [0%, 0%] |
| middle | 16 / 23 | 0/19 [0%, 0%] | 0/33 [0%, 0%] | 4/19 [5%, 42%] | 11/33 [18%, 52%] |
| right | 20 / 19 | 0/20 [0%, 0%] | 0/20 [0%, 0%] | 0/20 [0%, 0%] | 2/20 [0%, 24%] |

### Start minus end

In points, with the 95 % interval from the same scene draws. A positive number means start claims were noticed more often. "All sizes" pools the two moments over every error size.

| Error (% width) | Tracker per type | Tracker shared | Qwen per type | Qwen shared |
|---|---|---|---|---|
| all sizes | +0 [+0, +0] | +0 [+0, +0] | +16 [+9, +25] | +15 [+9, +22] |
| 4-10 | +0 [+0, +0] | +0 [+0, +0] | +21 [-14, +52] | +21 [-8, +49] |
| 10-20 | +0 [+0, +0] | +0 [+0, +0] | +22 [+8, +35] | +17 [+8, +27] |
| 20-40 | +0 [+0, +0] | +0 [+0, +0] | +5 [-16, +23] | +12 [+0, +25] |
| 40-100 | +0 [+0, +0] | +0 [+0, +0] | +4 [+0, +12] | +4 [+0, +12] |

## Photoreal

30 test scenes, 408 position claims: 136 true and 272 wrong.

### Wrong claims noticed, one limit per type

| Error (% width) | Scenes (start / end) | Tracker start | Tracker end | Qwen start | Qwen end |
|---|---|---|---|---|---|
| 4-10 | 13 / 15 | 19/19 [100%, 100%] | 20/20 [100%, 100%] | 12/19 [35%, 86%] | 9/20 [23%, 70%] |
| 10-20 | 25 / 25 | 58/58 [100%, 100%] | 57/57 [100%, 100%] | 51/58 [79%, 95%] | 34/57 [47%, 72%] |
| 20-40 | 14 / 20 | 18/18 [100%, 100%] | 29/29 [100%, 100%] | 16/18 [73%, 100%] | 24/29 [70%, 95%] |
| 40-100 | 27 / 20 | 43/43 [100%, 100%] | 28/28 [100%, 100%] | 43/43 [100%, 100%] | 25/28 [76%, 100%] |

### Wrong claims noticed, one shared limit

| Error (% width) | Scenes (start / end) | Tracker start | Tracker end | Qwen start | Qwen end |
|---|---|---|---|---|---|
| 4-10 | 13 / 15 | 19/19 [100%, 100%] | 20/20 [100%, 100%] | 14/19 [48%, 94%] | 10/20 [27%, 75%] |
| 10-20 | 25 / 25 | 58/58 [100%, 100%] | 57/57 [100%, 100%] | 53/58 [83%, 98%] | 40/57 [56%, 82%] |
| 20-40 | 14 / 20 | 18/18 [100%, 100%] | 29/29 [100%, 100%] | 18/18 [100%, 100%] | 24/29 [70%, 95%] |
| 40-100 | 27 / 20 | 43/43 [100%, 100%] | 28/28 [100%, 100%] | 43/43 [100%, 100%] | 25/28 [76%, 100%] |

### False alarms on true claims, one limit per type

| Actual third | Scenes (start / end) | Tracker start | Tracker end | Qwen start | Qwen end |
|---|---|---|---|---|---|
| left | 26 / 13 | 0/28 [0%, 0%] | 0/13 [0%, 0%] | 1/28 [0%, 10%] | 0/13 [0%, 0%] |
| middle | 17 / 23 | 0/20 [0%, 0%] | 0/32 [0%, 0%] | 5/20 [7%, 47%] | 10/32 [16%, 50%] |
| right | 21 / 20 | 0/21 [0%, 0%] | 0/22 [0%, 0%] | 0/21 [0%, 0%] | 1/22 [0%, 15%] |

### False alarms on true claims, one shared limit

| Actual third | Scenes (start / end) | Tracker start | Tracker end | Qwen start | Qwen end |
|---|---|---|---|---|---|
| left | 26 / 13 | 0/28 [0%, 0%] | 0/13 [0%, 0%] | 1/28 [0%, 10%] | 2/13 [0%, 38%] |
| middle | 17 / 23 | 0/20 [0%, 0%] | 0/32 [0%, 0%] | 6/20 [11%, 50%] | 12/32 [23%, 54%] |
| right | 21 / 20 | 0/21 [0%, 0%] | 0/22 [0%, 0%] | 1/21 [0%, 16%] | 3/22 [0%, 28%] |

### Start minus end

In points, with the 95 % interval from the same scene draws. A positive number means start claims were noticed more often. "All sizes" pools the two moments over every error size.

| Error (% width) | Tracker per type | Tracker shared | Qwen per type | Qwen shared |
|---|---|---|---|---|
| all sizes | +0 [+0, +0] | +0 [+0, +0] | +20 [+11, +30] | +19 [+10, +29] |
| 4-10 | +0 [+0, +0] | +0 [+0, +0] | +18 [-17, +47] | +24 [-7, +52] |
| 10-20 | +0 [+0, +0] | +0 [+0, +0] | +28 [+14, +42] | +21 [+7, +36] |
| 20-40 | +0 [+0, +0] | +0 [+0, +0] | +6 [-16, +26] | +17 [+5, +30] |
| 40-100 | +0 [+0, +0] | +0 [+0, +0] | +11 [+0, +24] | +11 [+0, +24] |

## What the tables show

- **Tracker: the position test is at the ceiling.** With one limit per type it rejected 268/268 wrong and 0/134 true on clay; 272/272 wrong and 0/136 true on photoreal. The shared limit gives the same counts. Its position limit is score.py's floor (2.5 % of the width) and the smallest wrong claim is about 4 % of the width, so no wrong claim sits below the limit. Start and end look identical for it; the test separates neither and cannot show that they are equally hard.
- **Qwen: end claims are noticed less often.** Pooled over all sizes, the start-minus-end difference is clay, per type: 122/134 start against 100/134 end, +16 points [+9, +25]; clay, shared: 125/134 start against 105/134 end, +15 points [+9, +22]; photoreal, per type: 122/138 start against 92/134 end, +20 points [+11, +30]; photoreal, shared: 128/138 start against 99/134 end, +19 points [+10, +29]. Every interval stays above 0.
- **By size, only 10-20 separates in every setting.** The start rate is above the end rate in 16 of 16 Qwen size comparisons. The start-minus-end interval is above 0 in 0 of 4 settings for 4-10, 4 of 4 settings for 10-20, 1 of 4 settings for 20-40, 0 of 4 settings for 40-100. The 4-10 group has 17 to 20 claims per moment, so its intervals are wide.
- **False alarms: the middle third is the weak spot.** With the shared limit, Qwen rejected these true claims (left, middle, right; both moments pooled): clay: left 1/42, middle 15/52, right 2/40; photoreal: left 3/41, middle 18/52, right 4/43. For the middle third alone, clay 4/19 at the start against 11/33 at the end; photoreal 6/20 at the start against 12/32 at the end, but the intervals overlap.
- **The mix differs too.** Wrong claims at the end include more 20-40 and fewer 40-100 claims (clay 20-40: 15 start and 25 end; 40-100: 44 start and 27 end; photoreal 20-40: 18 start and 29 end; 40-100: 43 start and 28 end), and Qwen notices 40-100 claims almost always. Part of the pooled gap is therefore the size mix, not the moment. More true claims at the end are also about the middle third, where false alarms are highest.

## How to rerun

From `video-claim-verification/`:

```
python v2\position_split.py
python v2\test_position_split.py
```

The first command rewrites `v2/position_split.md`. The second runs the unit tests. Both read only `score.py` and the saved files under `results/`; nothing is downloaded and no model is called.

## Limits

- Post hoc and exploratory: the v1 results were seen before this split was chosen.
- Start and end claims are different objects, thirds and sentences. The split cannot separate "worse at the end of the video" from "worse with the end wording" or from a different mix of thirds and error sizes.
- One small model, one prompt, 30 test scenes per dataset. Many cells are compared with no correction for multiple comparisons; an interval that includes 0 leaves the difference undetermined.
- Limits are fixed from 10 tuning scenes and are not refit on the resampled scenes, so the intervals leave out tuning uncertainty.
- The tracker's position test is at the ceiling, so its start/end split says nothing about where its real limit lies.
- Photoreal truth is one person's hand marks; clay truth comes from the 3D scene.
- No model was run.
