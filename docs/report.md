# How large must an error in a generated video be before an automatic checker notices it?

December 2026. All numbers come from `results/figures/numbers.json`, `results/colab_photoreal/score.txt` and
`results/kaggle_run2/score.txt`.

## 1. The question

More and more, generated video is checked by other models. A checker is only useful if it notices the errors that matter.
But in a real generated video I do not know how big the error is, so I cannot say how big it must be before the checker sees it.

I wanted to measure that. Two questions:

- How big does an error have to be (in seconds, in share of the picture width, in number of objects) before a checker notices it?
- Does a tracker notice smaller errors than a video-language model?

## 2. What I did

**The idea: change the facts, not the video.** Say a car stops at 3.0 seconds. I ask the checker "does the car stop at 3.0 seconds?"
(true) and then "does the car stop at a moment that is wrong by 0.25, 0.5, 1 or 2 seconds?" (false). Now I know the size of the error exactly,
and one clip gives me many tests.

**Clips.** I made 40 short scenes (6 seconds, still camera, only people, cars and balls). Eight scenes for each of five themes:
counting, timing, where things stop, who does what, and objects crossing each other. A free language model (SubQ savant 1.4) wrote the
scene code from a short text request, and the scene renderer of CodeV drew each scene as a "clay" video (plain grey 3D shapes).
For a clay video the truth is exact: from the 3D scene I know the box of every object in every frame and the time of every start and stop.
I fixed 10 of the clips as tuning clips before I saw any results. The other 30 are test clips.

**Photoreal clips.** I gave each clay clip to Google's Gemini Omni video editing (the clay clip as the video to edit), with one fixed prompt per clip
(`photoreal/prompts.md`). The prompt says what must stay the same (people, colours, camera, do not add or remove anything) and says nothing about
the action, so the movement can only come from the clay clip. I kept the first result of every clip.

The video model does not copy the clay perfectly. For example in `timing_3` the car stops about a second late, and in `roles_5` both cars keep driving.
So for the photoreal clips I could not use the clay truth. I marked the truth by hand, on a page that shows only the photoreal video: which objects
move, the frame where each starts and stops, and a box around each object at a few frames (`mark.py`). The statements follow the photoreal video, so
a change made by the video model is not counted as a checker mistake. I marked the first ten clips, then learned how the marking should be done and
marked those ten again; the later marking is the one I use. I marked every clip alone, so I do not know how much a second person would agree.

**Statements.** About 26 per clip (1051 on clay, 1050 on photoreal):

| Type | True | False | Size of the error |
|---|---|---|---|
| Count ("exactly 3 people", "exactly 4 objects") | 2 | 2 | off by 1 or 2 |
| Timing ("the car stops about 3.0 seconds in") | 2 | 4 | 0.25, 0.5, 1, 2 s |
| Roles ("the red car moves while the blue car stays") | 2 | 1 | roles swapped |
| Position ("at the end, the red car is in the left third") | every object at start and end | a wrong third | distance from the claimed third, % of the picture width |

I skipped objects that are within 4 % of the width of the line between two thirds, so the smallest wrong position claim is 4.2 %.
I ask for position in words (left, middle, right third) because a first run on five clips showed the language model could not judge percentages,
but it could see rough position in words: on 66 statements it said yes to 18 of 22 true ones and no to 38 of 44 false ones.

**Checkers.**

- *Tracker.* YOLO11n counts the objects, with no help. SAM 2.1 tiny follows each object and gives timing, position and roles. SAM starts from one
  true box per object (clay: from the 3D scene; photoreal: drawn by me). SAM cannot count fairly, because the number of starting boxes is already
  the answer, so counting uses YOLO.
- *Language model.* Qwen3-VL-4B-Instruct watches the clip at 4 frames per second and is asked "Does the video match this statement? Answer Yes or No."
  Its doubt is 1 minus the probability of "Yes".
- *Baseline.* Always says "matches". It notices nothing, which shows the scale.

**Scoring.** Each checker gives every statement a doubt number and rejects the statement if the doubt is above a limit. I set the limit on the 10 tuning
clips so that about 10 % of true statements are rejected there. Everything below is counted on the 30 test clips. The tracker has one limit per type of
statement. The language model is shown with one limit for all types and with one limit per type. Intervals are 95 % bootstrap intervals (I draw the clips again
and again with replacement). "Smallest error noticed" means the smallest size from which at least 80 % of the wrong statements were rejected, at that size and at all larger sizes.

The heavy computing ran on free GPUs: Kaggle for the clay clips and Google Colab for the photoreal clips.

## 3. Results

Share of wrong statements that were rejected (30 test clips, 95 % interval in brackets). The language model uses one limit per type.

| Error | Tracker, clay | Language model, clay | Tracker, photoreal | Language model, photoreal |
|---|---|---|---|---|
| Moment off by 0.25 s | 40 [23-57] | 3 [0-10] | 17 [7-30] | 10 [0-20] |
| Moment off by 0.5 s | 80 [67-93] | 13 [3-27] | 50 [33-67] | 23 [10-40] |
| Moment off by 1 s | 100 | 20 [7-33] | 100 | 7 [0-17] |
| Moment off by 2 s | 100 | 83 [70-97] | 97 [90-100] | 73 [57-87] |
| Place wrong by 4-10 % | 100 | 59 [38-79] | 100 | 54 [34-72] |
| Place wrong by 10-20 % | 100 | 78 [70-86] | 100 | 74 [64-83] |
| Place wrong by 20-40 % | 100 | 90 [82-98] | 100 | 85 [76-94] |
| Place wrong by 40-100 % | 100 | 99 [95-100] | 100 | 96 [91-100] |
| Count off by 1 | 0 | 100 | 97 [90-100] | 100 |
| Count off by 2 | 77 [60-90] | 100 | 100 | 100 |
| Roles swapped | 100 | 100 | 100 | 100 |
| True statements rejected (false alarms) | 4 [1-7] | 15 [11-18] | 6 [3-10] | 16 [11-22] |

With one limit for all types, the language model's false alarms are 11 % on clay and 14 % on photoreal, and its position results reach 80 % from
10-20 % of the width on both sets. On timing it never reaches 80 % on photoreal with a shared limit.

**Smallest error noticed at least 80 % of the time.**

| | Tracker | Language model (one limit per type) |
|---|---|---|
| Timing, clay | 0.5 s | 2 s |
| Timing, photoreal | 1 s | none (73 % at 2 s) |
| Position, clay and photoreal | 4 % of the width (the smallest I tested) | about 20 to 40 % of the width |

**Answers to my two questions.**

1. On photoreal clips the tracker notices a timing error from about 1 s (0.5 s on clay). The language model hardly notices timing below 2 s.
   For position, the language model needs an error of about 20 to 40 % of the picture width with one limit per type
   (10 to 20 % with one shared limit); the tracker noticed everything I tested.
   Count and roles errors are noticed by both.
2. Yes, the tracker notices smaller timing and position errors, and it raises fewer false alarms. But it gets one true box per object, and the language model gets nothing like that.

## 4. Where the checkers fail

The tables behind this are in `results/failure_study.md`.

- **Tracker timing is limited by noise.** On true timing statements the tracker is off by 0.17 s at the median and 0.67 s at the 90th percentile
  on photoreal clips (clay: 0.12 s and 0.29 s). Errors of 0.25 s and 0.5 s are inside this noise.
- **It does worse where the video model changed the motion.** In `timing_7`, `timing_3` and `roles_5` it rejected 6 of 30 true statements, against
  14 of 285 in the other test clips. I think the changed motion is the reason, but that is a reading of three clips, not a proof.
- **All 7 tracker count false alarms are YOLO seeing one object too few.** In two clips it sees no person at all.
- **Tracker position is at the ceiling.** It rejected every wrong claim and no true one, so its real limit is below what my claims could test.
  I would need finer claims to find it.
- **The language model is close to a coin flip on timing up to 1 s.** The chance that a wrong statement gets more doubt than a true one is
  0.35, 0.67 and 0.42 at 0.25, 0.5 and 1 s (0.5 is a coin flip), and 0.86 at 2 s.
- **Two habits of the language model cause most of its false alarms, on clay and photoreal alike.** It rejects true "middle third" claims in 15 of 52 photoreal cases with one limit per type
  (left: 1 of 41, right: 1 of 43; 18 of 52 with one shared limit), and true "N objects" totals in 13 of 30 cases ("N people": 3 of 30). This comes from the model and the wording of the question,
  so better videos would not remove it.
- **Clay against photoreal.** The language model changes little. The tracker loses most on timing. Counting is better on photoreal, because YOLO counts the clay people badly
  (off by 1 noticed in 0 % of cases) and the photoreal people well.

## 5. Limits

- I tested one small open language model (Qwen3-VL-4B at 4 frames per second). A stronger judge may do better; this study says nothing about it.
- The tracker is helped by one true box per object. A tracker that has to find the objects alone would do worse.
- My position claims are in thirds of the picture, so the smallest wrong claim is 4.2 % of the width and the tracker's score hits the ceiling.
- One video model, one prompt per clip, first result kept, and 30 test clips. The intervals are wide.
- I marked the photoreal truth alone. A second person might mark some frames differently, and I did not measure by how much.
- Some explanations in section 4 are readings of a handful of clips.

## 6. What I would do next

1. Use finer position claims so that the tracker's real limit shows, and test a tracker that starts without a true box.
2. Try a second video model and a larger language model on the same statements.
3. Change the wording of the question for "middle third" and "N objects" and see if the false alarms go away.
4. Have a second person mark some clips and measure how much the two markings agree.

## Credits

The clay videos use the scene renderer of CodeV (https://codev-project.github.io/paper.pdf). CodeV has no licence file, so none of its code is in this
repository. Models used: YOLO11n (Ultralytics), SAM 2.1 tiny, Qwen3-VL-4B-Instruct, and SubQ savant 1.4 (scene code).
