Scenes: 2 (1 tuning, 1 test). Limits are set on the tuning scenes.

- assisted (v1 hand boxes): timing 0.4583, position 2.5, count 0, roles 0
- unassisted (YOLO + colour): timing 0.4583, position 2.5, count 0, roles 0

### Timing

| Error | Assisted | Unassisted |
|---|---|---|
| 0.25 | 100% [100%-100%] of 1 | 100% [100%-100%] of 1 |
| 0.5 |   0% [0%-0%] of 1 |   0% [0%-0%] of 1 |
| 1.0 | 100% [100%-100%] of 1 | 100% [100%-100%] of 1 |
| 2.0 | 100% [100%-100%] of 1 | 100% [100%-100%] of 1 |

### Position, start of the clip

| Error | Assisted | Unassisted |
|---|---|---|
| 10-20 % width | 100% [100%-100%] of 4 | 100% [100%-100%] of 4 |
| 40-100 % width | 100% [100%-100%] of 2 | 100% [100%-100%] of 2 |

### Position, end of the clip

| Error | Assisted | Unassisted |
|---|---|---|
| 4-10 % width | 100% [100%-100%] of 1 | 100% [100%-100%] of 1 |
| 10-20 % width | 100% [100%-100%] of 2 | 100% [100%-100%] of 2 |
| 20-40 % width | 100% [100%-100%] of 2 | 100% [100%-100%] of 2 |
| 40-100 % width | 100% [100%-100%] of 1 | 100% [100%-100%] of 1 |

### Count

| Error | Assisted | Unassisted |
|---|---|---|
| 1 | 100% [100%-100%] of 1 | 100% [100%-100%] of 1 |
| 2 | 100% [100%-100%] of 1 | 100% [100%-100%] of 1 |

### Roles

| Error | Assisted | Unassisted |
|---|---|---|
| 1 | 100% [100%-100%] of 1 | 100% [100%-100%] of 1 |

| Checker | True statements rejected |
|---|---|
| assisted |  17% [17%-17%] of 12 |
| unassisted |  17% [17%-17%] of 12 |

- assisted, smallest timing error noticed at least 80 % of the time: 1.0 s
- unassisted, smallest timing error noticed at least 80 % of the time: 1.0 s

### Start boxes

- 7 objects, 7 found, 0 not found, 0 ambiguous at the chosen frame, 0 fitted another object better.
- median overlap with the hand box at the start frame: 0.54
- 0 statements were checked against an object that was never followed (doubt 1e+06).
