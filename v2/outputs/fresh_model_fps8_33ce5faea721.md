# Fresh experiment: Qwen3-VL-4B-Instruct, fps8

Scoring rule: each query must be scored on its own, from one clip and one claim, with no sibling window and no other candidate time. Comparing windows jointly could expose their offset through the overlap. The paired difference is computed only afterwards. File names, metadata and source IDs must never be inputs to a prediction.

This tool sees only the numbers it is given. It cannot verify that imported scores, third-party ones included, were produced under the scoring rule.

- Run `33ce5faea721`, revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`, float16, seed 0, transformers 4.57.1, torch 2.14.1+cu130, GPU Tesla T4
- Score: share of the Yes tokens among the Yes and No tokens at the first answer position
- Manifest fingerprint: `0543089ef0d81fa6`
- Tuning: 8 scenes, 10 events, 80 questions; cutoff 0.27552391588687897

Difference: score of a sentence on the video where it is true minus its score on the video where it is false. Averaged per event, then per scene, then over test scenes. 0 means the video made no difference. Wins, ties and losses count sentences; the shares give scenes equal weight.

| test set | scenes | events | pairs | difference | 95 % interval (scenes resampled) | wins / ties / losses | win share | tie share | both correct at cutoff |
|---|---|---|---|---|---|---|---|---|---|
| all | 25 | 37 | 148 | +0.1554 | +0.1142 to +0.1967 | 103 / 0 / 45 | 71.5 % | 0.0 % | 21.0 % |
| gap 0.5 s | 25 | 37 | 74 | +0.0816 | +0.0494 to +0.1138 | 46 / 0 / 28 | 65.0 % | 0.0 % | 13.0 % |
| gap 1 s | 25 | 37 | 74 | +0.2293 | +0.1711 to +0.2881 | 57 / 0 / 17 | 78.0 % | 0.0 % | 29.0 % |
| starts | 15 | 15 | 60 | +0.1993 | +0.1063 to +0.2773 | 36 / 0 / 24 | 60.0 % | 0.0 % | 35.0 % |
| stops | 22 | 22 | 88 | +0.1456 | +0.1005 to +0.1968 | 67 / 0 / 21 | 76.1 % | 0.0 % | 12.5 % |

## Limits

- The truth is one person's marks, made once. A mark wrong by more than 0.2 s makes a label wrong.
- Events from one scene are not independent, and the two windows of a pair overlap by 75 % or more.
- The two windows start with objects in different places, so a positive difference does not prove that the method timed the event itself.
- Early starts and late stops are not covered. The clips were re-encoded once more than in v1.
- The interval reflects the choice of scenes only. The group rows are small and were not corrected for multiple comparisons.
- The cutoff comes from the tuning scenes only; the primary difference does not use it.
