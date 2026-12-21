# Motion baseline on same-sentence video pairs

Preliminary. A fixed frame-difference rule, not a model. It reads one clip and one sentence. Details: `motion_method.md`.

On average, a sentence scored higher on the video where it is true than on the video where it is false, and the interval over scenes is above zero.
Scenes with a positive / zero / negative mean: 24 / 0 / 1. A mean near zero can hide gains and losses that cancel, so read the counts too.

## Test scenes

Difference unit: percentage points of changed pixels. Chance reference: difference 0, win rate 0.50.

| group | scenes | wins / ties / losses (pairs) | mean difference (95 % interval) | win rate, ties half (95 % interval) |
|---|---|---|---|---|
| all | 25 | 128 / 0 / 20 of 148 | +0.603 (+0.427 to +0.801) | 0.87 (0.81 to 0.92) |
| gap 0.5 s | 25 | 57 / 0 / 17 of 74 | +0.492 (+0.329 to +0.687) | 0.77 (0.68 to 0.86) |
| gap 1.0 s | 25 | 71 / 0 / 3 of 74 | +0.714 (+0.515 to +0.928) | 0.97 (0.92 to 1.00) |
| starts | 15 | 48 / 0 / 12 of 60 | +0.601 (+0.342 to +0.877) | 0.80 (0.65 to 0.92) |
| stops | 22 | 80 / 0 / 8 of 88 | +0.620 (+0.454 to +0.794) | 0.91 (0.86 to 0.95) |
| sentence true in w0 | 25 | 67 / 0 / 7 of 74 | +0.644 (+0.462 to +0.844) | 0.91 (0.84 to 0.97) |
| sentence true in w1 | 25 | 61 / 0 / 13 of 74 | +0.562 (+0.375 to +0.770) | 0.83 (0.75 to 0.91) |
| control: static video | 25 | 0 / 148 / 0 of 148 | +0.000 (+0.000 to +0.000) | 0.50 (0.50 to 0.50) |
| control: claim only | 25 | 0 / 148 / 0 of 148 | +0.000 (+0.000 to +0.000) | 0.50 (0.50 to 0.50) |

Both controls are zero by construction. They check the bookkeeping and are not findings.

## Tuning scenes (shown for completeness; nothing was tuned on them)

| group | scenes | wins / ties / losses (pairs) | mean difference (95 % interval) | win rate, ties half (95 % interval) |
|---|---|---|---|---|
| all | 8 | 30 / 0 / 10 of 40 | +1.257 (+0.390 to +2.204) | 0.84 (0.61 to 1.00) |

## Limits

- The signal is motion over the whole picture. It cannot tell which object moved; the named object is ignored.
- Another object starting or stopping, camera motion, lighting changes or generator flicker change the score.
- Slow, small or low-contrast movement may stay under the pixel threshold.
- Only the middle of the claimed interval is used, with 0.5 s on each side (less if the clip ends first).
- The score has no true/false cutoff and is not comparable with a language model's score. Only its sign and size within this rule mean anything.
- Truth comes from one person's hand marks. Events in a scene are related and paired windows overlap.
- The pair design and this rule were chosen after the first audit of the earlier study. This is a preliminary result, not a registered confirmatory test.
- The resampling interval reflects variation between these scenes only. It adds no new observations.

Manifest SHA-256: `3e50a0d153ffbc475a0964c3a750faa26fcfd51ef73579bb6760d0c12b8c3129`
