# How large an error does a video checker notice?

In `timing_3`, the blue car's hand-marked stop is 4.79 s. One true statement says the car stopped at 4.79 s, and one false statement says 5.29 s, half a second late. The project asks how large an error like that must be before a video checker notices it, and whether a language model does better than a simple motion rule.

**[View the interactive research page →](https://palakrawat.xyz/research/video-claim-verification/)**

The page includes interactive clay-to-photoreal video comparisons, a paired-window demo, and the research results.

**[Watch the 2:59 research explainer](https://cdn.jsdelivr.net/gh/palak651/video-claim-verification@315ae49/media/explainer.mp4)** · <sub>[download MP4](https://github.com/palak651/video-claim-verification/raw/315ae49/media/explainer.mp4)</sub>

[![Preview image for the 2:59 research explainer video. Select it to play the video in your browser.](media/preview.jpg)](https://cdn.jsdelivr.net/gh/palak651/video-claim-verification@315ae49/media/explainer.mp4)

The short answer is that the language model does not beat the pixel rule. On 148 same-sentence pairs from 25 scenes, the pixel motion rule won 128/148, against 96/148 for Qwen3-VL-4B at 4 fps and 103/148 at 8 fps (equal-scene win rates 0.870, 0.650 and 0.715). One paired transfer run at 4 and 8 fps found no clear accuracy transfer, with +0.4 points for count and +0.4 for position, each interval spanning zero.

## Start here

- [Timing and position results](results/figures/timing_position.png)
- [Original study report](docs/report.md)
- [Frame-rate transfer report](results/transfer-4-vs-8-fps.md)
- [Paired timing study](v2/README.md)
- [Third-party tools and credits](THIRD_PARTY.md)

## What was built

The study has 40 synthetic scenes, 8 in each of five categories, each rendered twice, once as clay by the CodeV renderer and once as a photoreal redraw by a video-editing tool. Clips are six seconds and the camera does not move. Ten scenes were fixed as tuning before any result and 30 are test. Simulator labels on the clay renders and hand-marked motion on the photoreal redraws give true and false statements about count, timing, roles and position. YOLO11n and SAM 2.1 tiny form the tracker, and Qwen3-VL-4B-Instruct is the checker.

```text
text request
    |
    v
scene code --> CodeV --> clay render --> video-editing tool --> photoreal redraw
                              |                                        |
                              v                                        v
                   exact simulator labels                         hand marks
                              |                                        |
                              +-------------------+--------------------+
                                                  |
                                                  v
                                        true / false statements
                                                  |
                              +-------------------+--------------------+
                              |                                        |
                              v                                        v
                   YOLO11n + SAM 2.1 tiny                    Qwen3-VL-4B-Instruct
                          (tracker)                                (checker)
```

The table sets the v1 statement task against v2's same-sentence timing runs only.

| | v1 | v2 |
|---|---|---|
| Unit | one statement about one clip | one sentence on two overlapping four-second windows |
| What varies | the statement | only the window, the sentence is fixed |
| Checker | Qwen at 4 fps, one prompt per claim | Qwen at 4 and 8 fps, five variants |
| Baseline | always accepts ("matches") | fixed pixel motion rule |
| Failure exposed | candidate times gave the answer away | a text-only checker scores both windows the same |

## Margins, wins and classifications

A margin is P(Yes) on the window where the sentence is true minus P(Yes) on the window where it is false, for the same sentence. Each Yes probability lies between 0 and 1. Their difference ranges from −1 to +1. The average is per event, then per scene. The test set has 37 events in 25 scenes, four pairs per event, and the wrong time is the true time shifted by 0.5 or 1 s. Intervals resample whole scenes.

A win is a ranking, not a classification. A win means the true window scored higher than the false window. A classifier at a cutoff is asked whether each claim alone is accepted. The two can disagree. Win rates are 0.650 at 4 fps and 0.715 at 8 fps, while the scene-weighted both-correct rates are only 15.0% and 21.0% of pairs.

## v1 and the split

Statements cover count, timing, roles and position. The tracker starts from one true box per object, Qwen watches at 4 fps, and limits reject about 10% of true tuning statements.

In v1 a checker is called reliable at a size only when, at the tuned cutoff, it catches at least 80% of wrong statements at that size and every larger one. The tracker reaches that at 1 s on photoreal, and 0.5 s on clay. Qwen reaches 73% at 2 s on photoreal, so no tested size qualifies. As a ranking, the chance a wrong photoreal statement drew more doubt than a true one was 0.35, 0.67, 0.42 and 0.86 at 0.25, 0.5, 1 and 2 s. A threshold and a ranking answer different questions, so they are reported separately.

## The question set gives the answer away

Each wrong time is the true time shifted by a fixed error. Two rules that never see the video were used as controls, and they are different rules.

- The spacing rule looks only at the gaps between the candidate times asked about one event. It recovers the true time in 59/59 photoreal and 60/60 clay test events. That is a property of the question set, not evidence about the model. Qwen answered each claim in its own prompt, so it never saw the alternatives together, and this does not show that it used the pattern.
- The time-only rule scores each candidate time by its distance from typical start and stop times. It ranked the true time higher in 20 of 30 photoreal pairs at 0.5 s, against 18 of 30 for Qwen and 24 of 30 for the tracker.

## v2 windows and the pixel rule

v2 cuts two overlapping four-second windows from one photoreal clip. One sentence is true in one window and false in the other, so a text-only checker scores them the same. The pixel rule compares the share of changed pixels around the claimed time. It won 128 pairs and lost 20 of 148, with a mean difference of +0.603 percentage points of changed pixels and a 0.870 equal-scene win rate. Because its unit differs from the model's, only its sign and win rate compare with the model. Its signal is whole-picture motion, so it cannot tell which object moved, and other motion or lighting changes the score.

## Five variants

Five Qwen runs asked the same 376 fresh questions, 80 tuning and 296 test (148 pairs), changing one thing against the 4 fps baseline. A negative margin means the false window scored higher.

| Run | Change | Raw wins (W / T / L) | Mean margin (95% interval) |
|---|---|---|---|
| c0 | baseline | 96 / 0 / 52 | +0.0899 (+0.0593 to +0.1237) |
| c1 | 8 fps | 103 / 0 / 45 | +0.1554 (+0.1142 to +0.1967) |
| c2 | time burned in | 94 / 0 / 54 | +0.0826 (+0.0514 to +0.1132) |
| c3 | precise wording | 93 / 1 / 54 | +0.0777 (+0.0519 to +0.1071) |
| c4 | four examples | 92 / 0 / 56 | +0.0747 (+0.0395 to +0.1137) |

Only 8 fps stays away from zero after the 99.375% Bonferroni correction for the four overall comparisons. Against c0, c1 raises the mean margin by 0.0655 (95% interval +0.0310 to +0.1023, and 99.375% interval +0.0194 to +0.1168), with 20 of 25 scenes higher. This is a change in probability margin, not in percentage points of accuracy.

| Variant against c0 | Change in margin | 95% interval | 99.375% interval |
|---|---|---|---|
| c2 time burned in | -0.0073 | -0.0388 to +0.0220 | -0.0503 to +0.0335 |
| c3 precise wording | -0.0122 | -0.0220 to -0.0027 | -0.0258 to +0.0014 |
| c4 four examples | -0.0152 | -0.0606 to +0.0341 | -0.0781 to +0.0534 |

The 95% intervals make the four comparisons without correction. Precise wording is slightly worse at that level, but its corrected interval includes zero, so none of these three is clear after correction. Each cutoff is tuned on that run's own tuning scenes, so the scene-weighted both-correct shares are not comparable across rows. All five runs rank pairs less often correctly than the pixel rule, the best being 8 fps at 0.715 against 0.870.

## Transfer at 4 and 8 fps

One accepted paired run, checked against `sealed.json`, asked 675 claims, 387 count and 288 position, at 4 and 8 fps, with 167 tuning and 508 test.

| Measure | 4 fps | 8 fps | Paired 8 minus 4 (points, 95% interval) |
|---|---|---|---|
| Count correct | 273/289 | 274/289 | +0.4 (-0.7 to +1.5) |
| Count false alarms | 16/60 | 15/60 | -1.7 (-6.7 to +3.3) |
| Position correct | 166/219 | 166/219 | +0.4 (-3.8 to +4.4) |
| Position false alarms | 20/73 | 26/73 | +7.5 (-0.6 to +17.2) |
| Position wrong caught | 113/146 | 119/146 | +4.3 (+0.3 to +8.6) |

Here a point is a percentage point of claims, averaged per scene. For false alarms a positive difference is worse. Both accuracy effects are +0.4 points and both intervals span zero, so there is no clear accuracy transfer. The 8 fps arm catches six more wrong position claims and pays with six more false alarms on true ones. Every wrong count claim was caught in both arms.

The raw position total is 166/219 at both frame rates, yet the paired scene mean is +0.4 points. Raw counts pool all claims, while the scene mean gives each scene equal weight, so gains in small scenes and losses in large ones can cancel in the total and still leave a positive scene mean. Equal totals also do not mean the same claims are right.

Cutoffs differ by arm, 0.9993 and 0.9985 for count and 0.5000 and 0.6002 for position, so no single threshold applies.

The import checks the files against the manifest. It cannot check honesty, calibration or the hardware. The archive reports a Tesla T4, and the handwritten run log omits the setup decoder, so neither is independently confirmed and no decoder claim is made. The earlier timing results do not depend on this run and stand as reported.

## Where it still fails

Qwen over-rejects true middle-third photoreal statements, 15 of 52 at the per-type limit and 18 of 52 at the shared limit, against 1 of 41 left and 1 of 43 right at the per-type limit. The same habit appears on clay, so it looks like a model or wording effect rather than a video artifact. The unassisted tracker, with no hand start boxes, is nearly the same as the assisted one, with 21/315 false alarms against 20/315, 100 of 102 objects assigned and two never found. The practical next test is finer position claims, because the tracker rejects every wrong position claim tested and the test cannot show its real limit.

## timing_3, a v1 case

`timing_3` is a v1 example only. Its statements give nominal stop times of 4.79 s (true) and 5.29 s (0.5 s error), while the script, clay threshold and hand mark give 4.50, 3.75 and 4.79 s. A pixel review kept the frame 115 mark, with the car creeping to about frame 117. Frames 111 to 117 are ambiguous, a six-frame span, so the exact stop depends on the threshold and is subjective at the few-frame level. Only one marker exists, and the scene is excluded from the v2 pairs because its marks fall outside allowed frames 36 to 108. This is not a claim that the car stops a second late.

## Role sensitivity

A retroactive frame review is a sensitivity check only, with no independent human validation. Whole-clip overlays change roles_3-19 and roles_5-28 from true to false, while roles_7-25 stays ambiguous and flagged. The role-swap scores, 30/30, stay frozen, and revised mixed-role detection is 32/32 for the tracker and Qwen.

## Limits

- One 4B judge, one seed per condition, one marker, 25 to 30 test scenes.
- "Uses the video" is not "times the event". A positive margin does not show that the model read the event time.
- Position claims are coarse thirds, and photoreal truth is one person's motion marks.
- Intervals resample whole scenes only and leave out run-to-run noise. An interval including zero is undetermined, not proof of no effect.

## Credits

Palak fixed the 10/30 split before scoring and hand-marked motion in the 40 photoreal clips. A language model wrote the scene code, the CodeV scene renderer made the clay clips, and a video-editing tool made the photoreal redraws. The tracker uses YOLO11n (Ultralytics) and SAM 2.1 tiny, and the checker is Qwen3-VL-4B-Instruct.

## Reproducibility

The [reproduction guide](REPRODUCIBILITY.md) lists checks that run from this repository and the inputs needed for the full experiments. The transfer report records one completed experiment.

First-party material is available under the [MIT License](LICENSE). The [third-party credits](THIRD_PARTY.md) describe the tools and their separate terms.
