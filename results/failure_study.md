# Failure study

Photoreal clips first, clay clips for comparison. Limits are set on the 10 tuning clips, everything below is counted on the 30 test clips (315 true statements). "Doubt" is the number each checker gives a statement; a statement is rejected when the doubt is above the limit.

## 1. Do wrong statements get more doubt than true ones, whatever the limit?

Chance that a wrong statement gets more doubt than a true statement of the same type (0.50 = coin flip, 1.00 = always). It does not depend on where the limit is put, so it shows what the checker can see and what the limit hides.

| error | tracker photoreal | tracker clay | language model photoreal | language model clay |
|---|---|---|---|---|
| timing 0.25 s | 0.67 | 0.73 | 0.35 | 0.48 |
| timing 0.5 s | 0.80 | 0.88 | 0.67 | 0.59 |
| timing 1.0 s | 0.95 | 0.98 | 0.42 | 0.60 |
| timing 2.0 s | 0.97 | 0.98 | 0.86 | 0.90 |
| position 4-10 % width | 1.00 | 1.00 | 0.81 | 0.85 |
| position 10-20 % width | 1.00 | 1.00 | 0.90 | 0.93 |
| position 20-40 % width | 1.00 | 1.00 | 0.95 | 0.98 |
| position 40-100 % width | 1.00 | 1.00 | 0.98 | 0.99 |
| count 1 | 0.93 | 0.54 | 1.00 | 1.00 |
| count 2 | 1.00 | 0.93 | 0.98 | 0.99 |
| roles 1 | 0.97 | 1.00 | 0.97 | 0.99 |

## 2. How far off is the tracker on true timing statements? (the noise floor)

Seconds between the moment the tracker finds and the moment the true statement gives, for true timing statements.

| clips | median | 90th percentile | limit set on tuning clips |
|---|---|---|---|
| clay | 0.12 s | 0.29 s | 0.33 s |
| photoreal | 0.17 s | 0.67 s | 0.46 s |

In the clay clips the tracker found no movement for 1 true timing statement(s); those are left out of the row above.

## 3. Tracker: true statements it rejected (photoreal)

20 of 315 true statements: count 7 of 60, timing 9 of 59, roles 4 of 60, position 0 of 136.

| clip | type | what the tracker said | statement |
|---|---|---|---|
| count_4 | count | YOLO counts 2, statement says 3 | Exactly 3 people appear in the video. |
| count_4 | count | YOLO counts 3, statement says 4 | Exactly 4 objects (counting every person, car and ball) appear in the video. |
| place_3 | count | YOLO counts 2, statement says 3 | Exactly 3 objects (counting every person, car and ball) appear in the video. |
| place_4 | count | YOLO counts 0, statement says 1 | Exactly 1 person appears in the video. |
| place_4 | count | YOLO counts 1, statement says 2 | Exactly 2 objects (counting every person, car and ball) appear in the video. |
| timing_7 | count | YOLO counts 0, statement says 1 | Exactly 1 person appears in the video. |
| timing_7 | count | YOLO counts 1, statement says 2 | Exactly 2 objects (counting every person, car and ball) appear in the video. |
| cross_4 | roles | reads the pair as the other way round | The red car moves from one place to another, while the person in the blue shirt stays in one place. |
| roles_3 | roles | reads the pair as the other way round | The red ball moves from one place to another, while the person in the blue shirt stays in one place. |
| roles_5 | roles | reads the pair as the other way round | The red car moves from one place to another, while the blue car stays in one place. |
| roles_7 | roles | reads the pair as the other way round | The person in the blue shirt moves from one place to another, while the person in the orange shirt stays in one place. |
| count_4 | timing | moment is 0.67 s away | The person in the green shirt starts moving about 1.42 seconds into the video. |
| count_4 | timing | moment is 0.50 s away | The person in the green shirt comes to a stop about 4.04 seconds into the video. |
| count_5 | timing | moment is 0.50 s away | The person in the green shirt starts moving about 2.92 seconds into the video. |
| count_8 | timing | moment is 0.75 s away | The person in the yellow shirt starts moving about 2.12 seconds into the video. |
| count_8 | timing | moment is 1.46 s away | The person in the yellow shirt comes to a stop about 4.96 seconds into the video. |
| roles_5 | timing | moment is 4.25 s away | The blue car starts moving about 0.71 seconds into the video. |
| roles_6 | timing | moment is 0.79 s away | The person in the red shirt comes to a stop about 4.08 seconds into the video. |
| timing_3 | timing | moment is 1.63 s away | The blue car comes to a stop about 4.79 seconds into the video. |
| timing_7 | timing | moment is 0.67 s away | The green car starts moving about 1.42 seconds into the video. |

Clips with most tracker false alarms: count_4 (4), timing_7 (3), count_8 (2), place_4 (2), roles_5 (2).

## 4. Tracker: wrong statements it accepted (photoreal)

- timing 0.25 s: 25 of 30 accepted
- timing 0.5 s: 15 of 30 accepted
- timing 2.0 s: 1 of 30 accepted
- count 1: 1 of 30 accepted

## 5. Language model: where it goes wrong (photoreal, one limit per type)

- true count statements rejected: 16 of 60
- true timing statements rejected: 7 of 59
- true position statements rejected: 17 of 136
- true roles statements rejected: 11 of 60

True position statements rejected, by the third the statement names:

| run | left | middle | right |
|---|---|---|---|
| photoreal | 1 of 41 | 15 of 52 | 1 of 43 |
| clay | 0 of 42 | 11 of 52 | 2 of 40 |

True count statements rejected, by what is counted:

| run | people | all objects |
|---|---|---|
| photoreal | 3 of 30 | 13 of 30 |
| clay | 3 of 30 | 13 of 30 |

## 6. Clips where the video model changed the motion

From the hand marks (truth already contains these changes): timing_2 red person about 1 s late, timing_7 car starts about 1.1 s early, timing_3 car stops about 1 s late, roles_5 both cars keep driving. Share of true statements each checker rejected in these clips against the other test clips:

| clips | tracker | language model |
|---|---|---|
| timing_7, timing_3, roles_5 | 6 of 30 | 4 of 30 |
| other 27 test clips | 14 of 285 | 47 of 285 |

## 7. What this shows

- **Tracker timing is limited by noise, not by the limit.** On true statements the tracker is off by 0.17 s at the median
  and 0.67 s at the 90th percentile on photoreal clips (clay: 0.12 s and 0.29 s). Errors of 0.25 s and 0.5 s sit inside that
  noise (chance of ranking a wrong statement above a true one: 0.67 and 0.80). From 1 s up it is reliable (0.95, 0.97).
- **The tracker struggles most where the video model changed the motion.** It rejected 6 of 30 true statements in
  timing_7, timing_3 and roles_5 (where cars start early, stop late or keep driving) and 14 of 285 in the other test
  clips. The language model shows no such difference (4 of 30 against 47 of 285). That the cause is the changed motion is
  the likely reading of three clips, not something this test proves.
- **All 7 tracker count false alarms are YOLO seeing one object too few** (count_4, place_3, place_4, timing_7; in
  place_4 and timing_7 it sees no person at all). Counting is YOLO's job here, so these are YOLO misses, not SAM misses.
- **Tracker roles false alarms (4)** include roles_5 (both cars keep driving) and roles_7, where the orange person's
  movement is a small kick step that was marked as moving; that one may be a marking choice, not a tracker error.
- **Tracker position cannot be separated from perfect with this test.** Every wrong position statement is rejected and no
  true one is. The smallest wrong claim that exists is 4.2 % of the width, so the true limit of the tracker is below what was
  tested. Finer claims (for example "about a quarter of the way from the left edge") would be needed to find it. The tracker
  also starts from one true box per object, which the language model does not get.
- **Language model timing is close to a coin flip up to 1 s** (0.35, 0.67, 0.42 at 0.25, 0.5, 1 s on photoreal) and only works
  at 2 s (0.86). Position improves steadily with size (0.81 at 4-10 %, 0.98 at 40-100 %).
- **The language model has two habits that cause most of its false alarms, identical on clay and photoreal.** It rejects true
  "middle third" statements far more than left or right ones (15 of 52 against 1 of 41 and 1 of 43; clay 11 of 52 against 0 of 42
  and 2 of 40), and it rejects true "N objects" totals more than "N people" (13 of 30 against 3 of 30, both runs). These are
  properties of the model and the question wording, not of the video, so they would stay if the clips were improved.
- **Clay against photoreal:** the language model barely changes (all differences 0.18 or less). The tracker loses most on timing,
  and counting improves because YOLO counts the photoreal people better than the clay ones.

Limits of this study: 30 test clips, so intervals are wide (tracker 0.5 s: 33 % to 67 %). One video model and one prompt per clip.
Truth for the photoreal clips was marked once by one person; the second marking of 10 clips is not done. Several explanations
above are readings of a handful of clips.
