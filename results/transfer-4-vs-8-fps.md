# Imported transfer results: Transfer-Results.zip

Read from `Transfer-Results.zip` with the manifest `sealed.json` (sha256 `17fa8ad9034cb1cc6e33b52860749c22f55eb9cb44d95151b19687a60f68a0ef`). The packed ids were mapped back with `pack.blind_spec()`; no model was run.

- 675 questions about 40 videos, both files complete
- pack id `3d0005962eec04e40df528577e11f187c6081e5d5311b1fb7f822d08a03e0fa3`
- run ids: four `bf6935a70f6d`, eight `97b4aac819fd`
- model `Qwen/Qwen3-VL-4B-Instruct` at revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`; transformers 4.57.1, dtype float16, seed 0, attention sdpa

Checked before scoring: the zip holds only the two named files (nothing is extracted), both pack ids, the manifest hash, both fps, the frame counts, the model revision, the shared configs, and every question exactly once.

# Transfer scoring: 4 fps against 8 fps

Both conditions answered the same claims. The scores are Yes probabilities; the truth is read from the manifest only. No model was run by this script.

Manifest sha256 `17fa8ad9034cb1cc6e33b52860749c22f55eb9cb44d95151b19687a60f68a0ef`: 675 queries (387 count, 288 position), 167 tuning and 508 test.

## Cutoffs

Set on the tuning scenes only: reject a claim when P(Yes) < cutoff, with the largest cutoff that rejects at most 10% of the true tuning claims. Count and position get their own cutoff.

| Kind | Condition | File | Cutoff | True tuning claims |
|---|---|---|---|---|
| count | 4 fps | four.json | 0.9993 | 20 |
| count | 8 fps | eight.json | 0.9985 | 20 |
| position | 4 fps | four.json | 0.5000 | 23 |
| position | 8 fps | eight.json | 0.6002 | 23 |

## Count

| Condition | True accepted | False alarms | Wrong detected | Wrong missed | Correct |
|---|---|---|---|---|---|
| 4 fps | 44/60 (73%) | 16/60 (27%) | 229/229 (100%) | 0/229 (0%) | 273/289 (94%) |
| 8 fps | 45/60 (75%) | 15/60 (25%) | 229/229 (100%) | 0/229 (0%) | 274/289 (95%) |

Paired by scene, 8 fps minus 4 fps. Positive is better for accuracy and detection, worse for false alarms (the share of true claims rejected). Higher / equal / lower counts the scenes where 8 fps is above, level with or below 4 fps on that measure; higher is worse for false alarms. The interval resamples whole scenes.

| Measure (points) | Scenes | 8 - 4 | 95% interval | Higher / equal / lower |
|---|---|---|---|---|
| accuracy | 30 | +0.4 | [-0.7, +1.5] | 2 / 27 / 1 |
| detection | 30 | +0.0 | [+0.0, +0.0] | 0 / 30 / 0 |
| false alarm | 30 | -1.7 | [-6.7, +3.3] | 1 / 27 / 2 |

By claimed error (test claims, descriptive): rejected means the checker answered No.

| Error | 4 fps | 8 fps |
|---|---|---|
| 0 | 16/60 (27%) | 15/60 (25%) |
| 1 | 120/120 (100%) | 120/120 (100%) |
| 2 | 109/109 (100%) | 109/109 (100%) |

## Position

| Condition | True accepted | False alarms | Wrong detected | Wrong missed | Correct |
|---|---|---|---|---|---|
| 4 fps | 53/73 (73%) | 20/73 (27%) | 113/146 (77%) | 33/146 (23%) | 166/219 (76%) |
| 8 fps | 47/73 (64%) | 26/73 (36%) | 119/146 (82%) | 27/146 (18%) | 166/219 (76%) |

Paired by scene, 8 fps minus 4 fps. Positive is better for accuracy and detection, worse for false alarms (the share of true claims rejected). Higher / equal / lower counts the scenes where 8 fps is above, level with or below 4 fps on that measure; higher is worse for false alarms. The interval resamples whole scenes.

| Measure (points) | Scenes | 8 - 4 | 95% interval | Higher / equal / lower |
|---|---|---|---|---|
| accuracy | 29 | +0.4 | [-3.8, +4.4] | 8 / 15 / 6 |
| detection | 29 | +4.3 | [+0.3, +8.6] | 7 / 20 / 2 |
| false alarm | 29 | +7.5 | [-0.6, +17.2] | 5 / 23 / 1 |

By moment (test claims, descriptive): rejected means the checker answered No.

| Moment | 4 fps | 8 fps |
|---|---|---|
| start | 6/29 (21%) true, 52/58 (90%) wrong | 9/29 (31%) true, 53/58 (91%) wrong |
| middle | 6/16 (38%) true, 26/32 (81%) wrong | 7/16 (44%) true, 27/32 (84%) wrong |
| end | 8/28 (29%) true, 35/56 (62%) wrong | 10/28 (36%) true, 39/56 (70%) wrong |

## Protocol

- Cutoffs come from the 10 tuning scenes only; the 30 test scenes never set one.
- Count and position are separate strata; no pooled number is reported.
- The same claims are compared within a scene, so scene difficulty cancels in the difference.
- 95 % intervals: percentile bootstrap over scenes, 10000 draws, seed 20261220.
- One score per claim, one model, one prompt. The interval covers the choice of scenes only.

## Imported comparisons

The same claims and the same cutoffs as the report above. 8 fps minus 4 fps; a raw win means a strictly higher Yes probability at 8 fps.

### Raw per-claim scores (test claims, no cutoff)

| Kind | Claims | Mean 8 - 4 | 8 higher | Equal | 8 lower |
|---|---|---|---|---|---|
| count | 289 | -0.0131 | 145 | 10 | 134 |
| position | 219 | +0.0088 | 128 | 0 | 91 |

### Positions by actual third (test claims, each condition's own cutoff)

A true claim is correct when it is accepted; a wrong claim is correct when it is rejected. All three thirds are listed; a row with no claim means the manifest has none there.

| Actual third | Claims | True | Wrong | 4 fps true correct | 4 fps wrong correct | 8 fps true correct | 8 fps wrong correct |
|---|---|---|---|---|---|---|---|
| left | 63 | 21 | 42 | 19/21 | 37/42 | 19/21 | 40/42 |
| middle | 96 | 32 | 64 | 17/32 | 42/64 | 15/32 | 46/64 |
| right | 60 | 20 | 40 | 17/20 | 34/40 | 13/20 | 33/40 |

### Count claims by claimed error (test claims, each condition's own cutoff)

Only error levels with at least one test claim are listed. Both conditions answer the same claims, so every row is shared and paired; the true and wrong columns show what it holds.

| Error | Claims | True | Wrong | Mean 8 - 4 | 8 higher | Equal | 8 lower | 4 fps correct | 8 fps correct |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 60 | 60 | 0 | -0.0003 | 20 | 7 | 33 | 44/60 | 45/60 |
| 1 | 120 | 0 | 120 | -0.0175 | 64 | 2 | 54 | 120/120 | 120/120 |
| 2 | 109 | 0 | 109 | -0.0154 | 61 | 1 | 47 | 109/109 | 109/109 |

## Limits of this import

- The import checks that the files agree with the manifest and with each other. It cannot check that the model was run honestly, that the scores are calibrated, or that the GPU named in the file is the one used.
- The extra tables are descriptive splits of the same test claims. They are not corrected for multiple comparisons, and a row with few claims is noisy.
- The inputs zip is not part of this import: its hash is compared between the two result files, not with the file itself.
