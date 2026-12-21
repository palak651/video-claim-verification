# Fresh experiment: Qwen3-VL-4B-Instruct, fps4

Scoring rule: each query must be scored on its own, from one clip and one claim, with no sibling window and no other candidate time. Comparing windows jointly could expose their offset through the overlap. The paired difference is computed only afterwards. File names, metadata and source IDs must never be inputs to a prediction.

This tool sees only the numbers it is given. It cannot verify that imported scores, third-party ones included, were produced under the scoring rule.

- Run `7941dfcfc66c`, revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`, float16, seed 0, transformers 4.57.1, torch 2.14.1+cu130, GPU Tesla T4
- Score: share of the Yes tokens among the Yes and No tokens at the first answer position
- Manifest fingerprint: `0543089ef0d81fa6`
- Tuning: 8 scenes, 10 events, 80 questions; cutoff 0.6544768512248993

Difference: score of a sentence on the video where it is true minus its score on the video where it is false. Averaged per event, then per scene, then over test scenes. 0 means the video made no difference. Wins, ties and losses count sentences; the shares give scenes equal weight.

| test set | scenes | events | pairs | difference | 95 % interval (scenes resampled) | wins / ties / losses | win share | tie share | both correct at cutoff |
|---|---|---|---|---|---|---|---|---|---|
| all | 25 | 37 | 148 | +0.0777 | +0.0519 to +0.1071 | 93 / 1 / 54 | 62.5 % | 1.0 % | 15.0 % |
| gap 0.5 s | 25 | 37 | 74 | +0.0464 | +0.0239 to +0.0704 | 42 / 1 / 31 | 56.0 % | 2.0 % | 10.0 % |
| gap 1 s | 25 | 37 | 74 | +0.1089 | +0.0694 to +0.1531 | 51 / 0 / 23 | 69.0 % | 0.0 % | 20.0 % |
| starts | 15 | 15 | 60 | +0.1305 | +0.0796 to +0.1855 | 40 / 0 / 20 | 66.7 % | 0.0 % | 18.3 % |
| stops | 22 | 22 | 88 | +0.0653 | +0.0407 to +0.0947 | 53 / 1 / 34 | 60.2 % | 1.1 % | 14.8 % |

## Limits

- The truth is one person's marks, made once. A mark wrong by more than 0.2 s makes a label wrong.
- Events from one scene are not independent, and the two windows of a pair overlap by 75 % or more.
- The two windows start with objects in different places, so a positive difference does not prove that the method timed the event itself.
- Early starts and late stops are not covered. The clips were re-encoded once more than in v1.
- The interval reflects the choice of scenes only. The group rows are small and were not corrected for multiple comparisons.
- The cutoff comes from the tuning scenes only; the primary difference does not use it.
