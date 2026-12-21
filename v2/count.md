# Count statements: subject and error size

Written by `v2/count_audit.py`. It reads saved v1 answers and photoreal hand marks only; no model was run.

## What was measured

- The two saved v1 runs: clay (`results/kaggle_run2/files`) and photoreal (`results/colab_photoreal/files`).
- Count statements only, on the 30 test scenes of each run. The 10 tuning scenes in `TUNING` (`score.py`) set the limits and are not scored.
- A statement is rejected when its doubt passes the limit `score.py` sets: the tracker's count distance (one limit for the count type, at least 0.0), or one minus the VLM's Yes probability. The VLM is scored twice: with one shared limit for all types, and with one limit per type (`score.rejections`).
- Split by subject (`people` = how many people; `total` = people, cars and balls together) and error size (0 = true statement; 1 or 2 = claimed count off by that much).
- Rejecting a true statement is a false alarm. Rejecting a wrong statement is a detection.
- The error-1 and error-2 rows match the count lines of each run's `results/score.txt`, in both its `vlm` and `vlm, one limit per type` sections.

## Why subject and error size are mixed in v1

`make_facts.py` writes four count statements per clip: two true (people, total), then `people - 1` (or `people + 1` when there is at most one person) labelled error 1, and `total + 2` labelled error 2. `photoreal_facts.py` builds the photoreal statements with the same function. So in v1 every off-by-one statement is about people, every off-by-two statement is about the total, and the wrong total is always too high. Subject, error size, direction and wording (the total sentence adds a parenthetical) change together.

## Table

### Clay

30 test scenes, 10 tuning scenes. Count limit: tracker 2.0, VLM 0.6225 shared, VLM 0.0016 one per type.

| Subject | Error | Tracker | VLM (shared limit) | VLM (one limit per type) |
|---|---|---|---|---|
| people | 0 (true) | 2/30 (7%) | 0/30 (0%) | 3/30 (10%) |
| total | 0 (true) | 3/30 (10%) | 1/30 (3%) | 13/30 (43%) |
| people | 1 | 0/30 (0%) | 30/30 (100%) | 30/30 (100%) |
| total | 2 | 23/30 (77%) | 26/30 (87%) | 30/30 (100%) |
| people | 2 | not asked in v1 | not asked in v1 | not asked in v1 |
| total | 1 | not asked in v1 | not asked in v1 | not asked in v1 |

Wrong-statement direction: people off by 1 was lower in 19 and higher in 11 test scenes; total off by 2 was higher in 30 of 30.

### Photoreal

30 test scenes, 10 tuning scenes. Count limit: tracker 0.0, VLM 0.6077 shared, VLM 0.0007 one per type.

| Subject | Error | Tracker | VLM (shared limit) | VLM (one limit per type) |
|---|---|---|---|---|
| people | 0 (true) | 3/30 (10%) | 0/30 (0%) | 3/30 (10%) |
| total | 0 (true) | 4/30 (13%) | 1/30 (3%) | 13/30 (43%) |
| people | 1 | 29/30 (97%) | 30/30 (100%) | 30/30 (100%) |
| total | 2 | 30/30 (100%) | 24/30 (80%) | 30/30 (100%) |
| people | 2 | not asked in v1 | not asked in v1 | not asked in v1 |
| total | 1 | not asked in v1 | not asked in v1 | not asked in v1 |

Wrong-statement direction: people off by 1 was lower in 19 and higher in 11 test scenes; total off by 2 was higher in 30 of 30.

## How much of the off-by-1 vs off-by-2 gap could come from subject alone

The gap is detection at error 1 (people) minus detection at error 2 (total). No scene asks people at error 2 or total at error 1, so subject and error size cannot be separated: a subject-only explanation accounts for 100% of the gap, and an error-size-only explanation accounts for 0%. The data cannot choose between them.

| Run | Checker | Off by 1 (people) | Off by 2 (total) | Gap (points) |
|---|---|---|---|---|
| clay | tracker | 0/30 (0%) | 23/30 (77%) | -77 |
| clay | vlm (shared) | 30/30 (100%) | 26/30 (87%) | +13 |
| clay | vlm (per type) | 30/30 (100%) | 30/30 (100%) | +0 |
| photoreal | tracker | 29/30 (97%) | 30/30 (100%) | -3 |
| photoreal | vlm (shared) | 30/30 (100%) | 24/30 (80%) | +20 |
| photoreal | vlm (per type) | 30/30 (100%) | 30/30 (100%) | +0 |

The only subject comparison at a fixed error is on true statements (error 0). False alarms: with the shared limit the VLM rejects 0/30 true people and 1/30 true total statements on clay, and 0/30 and 1/30 on photoreal, one statement apart. With one limit per type it rejects 3/30 and 13/30 on clay, and 3/30 and 13/30 on photoreal, 10 statements apart, because the count limit is only 0.0016 and 0.0007. The tracker rejects 2/30 and 3/30 on clay, and 3/30 and 4/30 on photoreal. Under the shared limit these differences are one statement or less and cannot explain the gaps above; under the per-type limit the true total statements are clearly harder for the VLM, and the VLM gap is 0 points (both detections are 30/30), so that gap carries no information. The total sentence also has the parenthetical, so even this comparison is not a pure subject contrast.

The tracker's count limit differs by run: 2.0 on clay and 0.0 on photoreal. On clay the median doubt is 1.0 for off-by-one and 3.0 for off-by-two, so a limit of 2.0 never rejects the first (0/30) and often rejects the second (23/30). On photoreal the same doubts with a limit of 0.0 are rejected 29/30 and 30/30. The tracker gap is -77 points at the clay limit and -3 at the photoreal limit, so it changes with the limit and is not a stable property of the subject.

The VLM gap goes the other way under the shared limit: off-by-one people statements are noticed more often than off-by-two total statements. The shared limit is 0.6225 on clay and 0.6077 on photoreal. Median doubt is 1.0 for people off by 1, and 0.9835 and 0.8887 for total off by 2, so 4 and 6 of the off-by-two statements are still believed. With one limit per type the count limit is 0.0016 on clay and 0.0007 on photoreal: both off-by-one people and off-by-two total statements are rejected 30/30 and 30/30, so the gap is 0 and this scheme is at a ceiling. It also rejects far more true statements (see above). That could be subject difficulty or the parenthetical wording; the v1 design cannot tell.

## The balanced set (`v2/count_balanced.json`)

For all 40 photoreal scenes it asks both subjects at both error sizes and both directions (where the claimed count is not negative), using the photoreal hand marks for the true counts and the v1 wording. It has 387 statements: 80 true and 307 wrong, in 10 tuning and 30 test scenes. No model has been run on it.

| Subject | Error | Higher | Lower | Total |
|---|---|---|---|---|
| people | 0 (true) | - | - | 40 |
| total | 0 (true) | - | - | 40 |
| people | 1 | 40 | 40 | 80 |
| people | 2 | 40 | 27 | 67 |
| total | 1 | 40 | 40 | 80 |
| total | 2 | 40 | 40 | 80 |

Lower statements are kept only when the claimed count is not negative, so the 13 scenes with one person have no people off-by-2 lower statement. A lower off-by-1 statement at one person claims zero people.

The file holds a schema block, the true count of each scene, and one record per statement with `scene`, `split`, `subject`, `error`, `direction`, `text` and `label`. A future run should set any limit on the 10 tuning scenes and score the 30 test scenes, as v1 does.

## How to rerun

```
python v2\test_count_audit.py
python v2\count_audit.py
```

`count_audit.py` rewrites `v2/count.md` and `v2/count_balanced.json`. It is deterministic: the same inputs give the same files.

## Limits

- Post hoc and exploratory. Nothing here was preregistered.
- One small VLM, one prompt, one tracker run, 30 test scenes per run. Each cell has 30 statements, so one statement is 3.3 points. No intervals are shown.
- With one limit per type the count limit is tiny, so every wrong count statement is rejected (30/30 in each cell) and the VLM gap is 0. That scheme is at a ceiling: it mostly shows how many true statements pass the tiny limit.
- The count comparison is fully confounded: subject, error size, direction and wording all change together.
- The tracker was given one true box per object, and its count doubts come from those tracks.
- The VLM Yes score is a single sample per statement.
- The balanced set comes from one person's hand marks; a wrong mark changes a true count. It has no model answers and no cutoff yet.
- `total` counts people, cars and balls only, as in v1.
