# Fresh experiment: Qwen3-VL-4B-Instruct, fps4

Scoring rule: each query must be scored on its own, from one clip and one claim, with no sibling window and no other candidate time. Comparing windows jointly could expose their offset through the overlap. The paired difference is computed only afterwards. File names, metadata and source IDs must never be inputs to a prediction.

This tool sees only the numbers it is given. It cannot verify that imported scores, third-party ones included, were produced under the scoring rule.

- Run `7c4624e49148`, revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`, float16, seed 0, transformers 4.57.1, torch 2.14.1+cu130, GPU Tesla T4
- Score: share of the Yes tokens among the Yes and No tokens at the first answer position
- Manifest fingerprint: `0543089ef0d81fa6`
- Tuning: 8 scenes, 10 events, 80 questions; cutoff 0.7090089023113251

Difference: score of a sentence on the video where it is true minus its score on the video where it is false. Averaged per event, then per scene, then over test scenes. 0 means the video made no difference. Wins, ties and losses count sentences; the shares give scenes equal weight.

| test set | scenes | events | pairs | difference | 95 % interval (scenes resampled) | wins / ties / losses | win share | tie share | both correct at cutoff |
|---|---|---|---|---|---|---|---|---|---|
| all | 25 | 37 | 148 | +0.0826 | +0.0514 to +0.1132 | 94 / 0 / 54 | 62.0 % | 0.0 % | 14.0 % |
| gap 0.5 s | 25 | 37 | 74 | +0.0389 | +0.0151 to +0.0634 | 42 / 0 / 32 | 56.0 % | 0.0 % | 12.0 % |
| gap 1 s | 25 | 37 | 74 | +0.1263 | +0.0777 to +0.1744 | 52 / 0 / 22 | 68.0 % | 0.0 % | 16.0 % |
| starts | 15 | 15 | 60 | +0.0973 | +0.0272 to +0.1613 | 40 / 0 / 20 | 66.7 % | 0.0 % | 11.7 % |
| stops | 22 | 22 | 88 | +0.0879 | +0.0617 to +0.1138 | 54 / 0 / 34 | 61.4 % | 0.0 % | 17.0 % |

## Limits

- The truth is one person's marks, made once. A mark wrong by more than 0.2 s makes a label wrong.
- Events from one scene are not independent, and the two windows of a pair overlap by 75 % or more.
- The two windows start with objects in different places, so a positive difference does not prove that the method timed the event itself.
- Early starts and late stops are not covered. The clips were re-encoded once more than in v1.
- The interval reflects the choice of scenes only. The group rows are small and were not corrected for multiple comparisons.
- The cutoff comes from the tuning scenes only; the primary difference does not use it.
