# Motion baseline: method

## Question

Each sentence is asked of two videos and is true in only one. A rule that reads only the text gives both the same
score, so its paired difference is zero. Does a cheap signal taken from the video alone do better?

## Rule

Written before any score on the clips was computed. This order is recorded here but cannot be checked from the
files. Nothing is fitted or tuned. The rule has been run on the real clips, and the results are in `motion.md`.

1. Reduce the clip to 160x90 grey pictures.
2. For each step from one frame to the next, take the percent of pixels that changed by more than 10 grey levels.
3. From the sentence, read only the verb ("starts moving" or "comes to a stop") and the middle of the time interval.
4. For a start: mean change in the 0.5 s after that time minus the mean in the 0.5 s before it. For a stop: the
   reverse.

The scoring step gets the pixels and the sentence. It gets no label, true time, scene, window, file-name content,
object position, track or mark. The script uses the file path only to open the clip, and uses the other manifest
fields only after a score exists. No model is involved.

## Analysis

- A pair is one sentence scored on its true video and on its false video, and its difference is true minus false.
- The mean difference and win rate (a tie counts as half) are scene-weighted. The two sentences of a quartet are
  averaged, then the quartets of a scene, then the test scenes with equal weight. Wins, ties and losses are raw pair
  counts.
- Results are also broken down by gap, by start or stop, and by the window in which the sentence is true.
- The interval resamples test scenes 10,000 times with a fixed seed and adds no new observations.
- The reference values are a difference of 0 and a win rate of 0.5.
- The two controls, a still video (first frame repeated) and a score that ignores the video, give zero difference by
  construction and only check the code.
- Each score sees one clip and one sentence, never other clips or sentences.

## What it cannot do

- It cannot tell which object moved. Two sentences that differ only in the object get the same score.
- Camera motion, other objects, lighting and generator flicker all count as motion.
- Small, slow or faint movement may be missed.
- A positive result would mean that whole-picture change carries timing information in these clips. It would not
  show that anything understands the sentence. A result near zero would not show that the videos carry none.
- The score has its own unit and cannot be compared with a language model's score.

The pair design and this rule were chosen after the first audit of the earlier study, so treat the result as
preliminary. If the rule is changed after scores have been seen, report both versions and say so.

## Output (`motion.json`, schema `motion-results-1`)

| key | content |
|---|---|
| `status`, `rule`, `statistics` | what was run, fixed constants, reference values |
| `results.test`, `results.tuning` | `overall`, `by_gap_seconds`, `by_action`, `by_true_window` |
| `controls` | `static_video`, `claim_only`: `what`, `test`, `tuning` |
| `queries` | `query_id`, ids, claim, split, scene, action, gap, window, `label`, `score`, `static_video_score` |
| `pairs` | `quartet_id`, `claim_id`, claim, `score_true_video`, `score_false_video`, `difference`, `outcome` |
| `fingerprints` | SHA-256 of the manifest, the script and every clip; NumPy version |
| `limits`, `incomplete`, `manifest_exclusion_records` | caveats, anything not done, exclusions counted by the manifest |

Each summary has `scenes`, `pairs`, `wins`, `ties`, `losses`, `mean_difference`, `mean_difference_ci95`,
`win_rate_ties_half`, `win_rate_ci95`, `scenes_positive`, `scenes_zero`, `scenes_negative` and
`scene_mean_difference`. A summary is `null` if it has no pairs. An interval is `null` with fewer than two scenes.

The script stops, and writes no new results, if a clip is missing or changed or a pair is malformed.

## Commands (from `video-claim-verification/`)

```
python v2\make_controls.py --verify
python v2\test_motion.py
python v2\motion_check.py
```
