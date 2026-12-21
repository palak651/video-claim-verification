# Unassisted tracker: assisted vs unassisted

Status: complete. All 40 scenes have a result.

Assisted: SAM 2.1 tiny started from one true, hand-drawn box per object (v1). Unassisted: SAM started from YOLO detections assigned to names by class and colour (`v2/unassisted/unassisted.py`).

Scheme A (same limits as assisted): both checkers use the limits `score.py` sets from the assisted v1 tracker on the ten tuning scenes, so the only difference in its tables is the start boxes. Scheme B (unassisted limits): the same rule sets the limits from the unassisted answers on the ten tuning scenes; it is shown once all ten are present. Scenes: 40 (10 tuning, 30 test).

## Scenes merged

| Scene | Split | Result from | Seconds on the machine |
|---|---|---|---|
| car_stop | tuning | downloads/car_stop.json | 19.4 |
| count_2 | tuning | runs/count_2.json | 423.2 |
| count_3 | test | downloads/count_3.json | 30.9 |
| count_4 | test | downloads/count_4.json | 26.3 |
| count_5 | test | downloads/count_5.json | 17.8 |
| count_6 | test | downloads/count_6.json | 36.6 |
| count_7 | test | downloads/count_7.json | 30.1 |
| count_8 | test | downloads/count_8.json | 24.6 |
| count_walkers | tuning | downloads/count_walkers.json | 23.9 |
| cross_2 | tuning | downloads/cross_2.json | 17.2 |
| cross_3 | test | downloads/cross_3.json | 16.7 |
| cross_4 | test | downloads/cross_4.json | 18.3 |
| cross_5 | test | downloads/cross_5.json | 18.0 |
| cross_6 | test | downloads/cross_6.json | 17.2 |
| cross_7 | test | downloads/cross_7.json | 19.4 |
| cross_8 | test | downloads/cross_8.json | 16.8 |
| kick_roles | tuning | downloads/kick_roles.json | 23.6 |
| passing | tuning | downloads/passing.json | 17.7 |
| place_2 | tuning | downloads/place_2.json | 18.5 |
| place_3 | test | downloads/place_3.json | 16.9 |
| place_4 | test | downloads/place_4.json | 11.5 |
| place_5 | test | downloads/place_5.json | 18.0 |
| place_6 | test | downloads/place_6.json | 17.0 |
| place_7 | test | downloads/place_7.json | 23.2 |
| place_8 | test | downloads/place_8.json | 24.3 |
| roles_2 | tuning | downloads/roles_2.json | 17.3 |
| roles_3 | test | downloads/roles_3.json | 24.1 |
| roles_4 | test | downloads/roles_4.json | 18.9 |
| roles_5 | test | runs/roles_5.json | 483.6 |
| roles_6 | test | downloads/roles_6.json | 24.2 |
| roles_7 | test | downloads/roles_7.json | 24.7 |
| roles_8 | test | downloads/roles_8.json | 23.9 |
| timing_2 | tuning | downloads/timing_2.json | 18.7 |
| timing_3 | test | downloads/timing_3.json | 17.4 |
| timing_4 | test | downloads/timing_4.json | 18.2 |
| timing_5 | test | downloads/timing_5.json | 18.3 |
| timing_6 | test | downloads/timing_6.json | 16.9 |
| timing_7 | test | downloads/timing_7.json | 18.5 |
| timing_8 | test | downloads/timing_8.json | 23.5 |
| walk_and_roll | tuning | downloads/walk_and_roll.json | 16.4 |

## Limits used

Both schemes use `score.py`'s rule (one limit per statement type, with its floors).

| Scheme | Set from | Timing (s) | Position (% width) | Count | Roles |
|---|---|---|---|---|---|
| A: same limits as assisted | assisted v1 tracker, tuning scenes | 0.4587 | 2.5 | 0 | 0 |
| B: unassisted limits | unassisted, tuning scenes | 0.4587 | 2.5 | 0 | 0 |

## Statements: assisted vs unassisted

A statement is rejected when its doubt is above the limit of its type. Cells: k/n rejected [95 % interval]. The interval redraws whole scenes as `score.rate` does, so with few scenes it is very wide or collapses to one value; n is the number of statements in the cell.

### Timing

| Error | Assisted | Unassisted A | Unassisted B |
|---|---|---|---|
| 0.25 s | 5/30 [7%-30%] | 6/30 [7%-37%] | 6/30 [7%-37%] |
| 0.5 s | 15/30 [33%-67%] | 14/30 [30%-63%] | 14/30 [30%-63%] |
| 1.0 s | 30/30 [100%-100%] | 30/30 [100%-100%] | 30/30 [100%-100%] |
| 2.0 s | 29/30 [90%-100%] | 29/30 [90%-100%] | 29/30 [90%-100%] |

### Position, start claims

| Error | Assisted | Unassisted A | Unassisted B |
|---|---|---|---|
| 4-10 % width | 19/19 [100%-100%] | 19/19 [100%-100%] | 19/19 [100%-100%] |
| 10-20 % width | 58/58 [100%-100%] | 58/58 [100%-100%] | 58/58 [100%-100%] |
| 20-40 % width | 18/18 [100%-100%] | 18/18 [100%-100%] | 18/18 [100%-100%] |
| 40-100 % width | 43/43 [100%-100%] | 43/43 [100%-100%] | 43/43 [100%-100%] |

### Position, end claims

| Error | Assisted | Unassisted A | Unassisted B |
|---|---|---|---|
| 4-10 % width | 20/20 [100%-100%] | 20/20 [100%-100%] | 20/20 [100%-100%] |
| 10-20 % width | 57/57 [100%-100%] | 57/57 [100%-100%] | 57/57 [100%-100%] |
| 20-40 % width | 29/29 [100%-100%] | 29/29 [100%-100%] | 29/29 [100%-100%] |
| 40-100 % width | 28/28 [100%-100%] | 28/28 [100%-100%] | 28/28 [100%-100%] |

### Count

| Error | Assisted | Unassisted A | Unassisted B |
|---|---|---|---|
| 1 | 29/30 [90%-100%] | 29/30 [90%-100%] | 29/30 [90%-100%] |
| 2 | 30/30 [100%-100%] | 30/30 [100%-100%] | 30/30 [100%-100%] |

### Roles

| Error | Assisted | Unassisted A | Unassisted B |
|---|---|---|---|
| 1 | 30/30 [100%-100%] | 30/30 [100%-100%] | 30/30 [100%-100%] |

| Checker | True statements rejected |
|---|---|
| assisted | 20/315 [3%-10%] |
| unassisted A | 21/315 [3%-11%] |
| unassisted B | 21/315 [3%-11%] |

- assisted, smallest timing error noticed at least 80 % of the time: 1.0 s
- unassisted A, smallest timing error noticed at least 80 % of the time: 1.0 s
- unassisted B, smallest timing error noticed at least 80 % of the time: 1.0 s

## Start boxes

- 102 objects, 100 assigned, 2 never found, 2 ambiguous at the chosen frame, 0 picked another object better.
- median overlap with the hand box at the start frame: 0.61
- 6 statements were checked against an object that was never followed (doubt 1e+06).

- missing: count_4/red_person; place_4/purple_person
- ambiguous: count_6/red_person (frame 0: another box scores 0.98); count_6/yellow_person (frame 0: also matches red_person (0.98))
- fallback: count_6/red_person: fallback: ambiguous; count_6/yellow_person: fallback: ambiguous

## Limits of this comparison

- 40 scenes, 30 of them test scenes. Few scenes make every rate and interval uncertain; one scene can move a table row.
- The hand boxes are the marked boxes of one person, interpolated between marked frames, so the start-box overlap is only as good as those marks.
- Scheme A's limits are fixed from v1, so the unassisted false-alarm rate is not tuned to it. Scheme B's limits come from the unassisted run itself on ten tuning scenes, so they are only as good as those ten answers, and they are not refit on resampled scenes.
- GPU and CPU arithmetic can differ in the last decimals, so a box on the edge of a limit can be rejected on one machine and not the other.
- No correction for the many statements and error sizes compared.

## Rerun

1. Run the Colab notebook (`run_unassisted.md`).
2. Put the downloaded JSON files in `v2/unassisted/downloads/`.
3. `python v2/unassisted/score_unassisted.py`
