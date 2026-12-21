# Fresh experiment: does the video change the answer?

The windows are built and checked frame by frame (`fresh/manifest.json` has 179 clips and 376 questions;
`test_controls.py` has 12 passing tests). No language model has been run on them. The only result so far is the
whole-frame motion rule in `motion.md`, which uses no model. The windows are new cuts of the v1 photoreal videos, and
v1 is unchanged.

## Why

In v1 a wrong timing statement differs from a true one in its text. This test keeps the text fixed and changes the video.

## Design

For a marked start or stop, two 4 s windows are cut from the same 640x360 photoreal clip and encoded with the same
settings. Window `w1` begins 0.5 s or 1.0 s later in the source than `w0`, so the event shows up that much earlier
in `w1`. Nothing is frozen, padded or sped up.

Each window is asked the same two sentences, one at a time, for example

> The red car starts moving between 1.80 and 2.20 seconds into the video.

One sentence matches the event time in `w0` and the other matches it in `w1`. Each sentence is therefore true in one
window and false in the other, and each window gets one true and one false sentence. Any fixed rule that reads only
the text gives both windows the same answer and is right exactly half the time.

The interval is plus or minus 0.2 s for both gaps, and the two intervals never overlap.

## Which events are used

- The event is at least 0.5 s from both ends of both windows. With both gaps, the marked frame must lie from 36 to
  108 (1.5 s to 4.5 s of the source). Every chosen event is used with both gaps.
- The movement lasts at least 0.5 s.
- Starts in the first frame and stops at the last frame are unseen and are left out.
- Each scene contributes at most one start and one stop, whichever is nearest the middle of the clip.
- The split follows v1 (`TUNING` in `score.py`).

Every unused event or scene is listed with its reason under `exclusions` in the manifest, and totals are under
`counts`. Starts (15 test events) and stops (22) differ in number, so report them separately too. A 2 s gap was
dropped because only events between 2.5 s and 3.5 s would fit.

## How to analyse it

- The primary measure is, for the same sentence, Yes on the window where it is true minus Yes on the window where it
  is false. Average within each scene, then over test scenes, with an interval from resampling scenes. A value of 0
  means the video made no difference.
- Any cutoff comes from tuning scenes only. `fresh_eval.py` picks the cutoff with the best accuracy on tuning pairs.
  v1 instead allowed at most 10 % of true tuning claims to be rejected, so the "both correct" shares are
  incomparable with v1.
- Report by gap and by start or stop as well.
- `fresh_eval.py` implements this and writes to `v2/outputs/` (see `run_fresh.md`).
- Show the scorer one clip and one sentence at a time and never other clips or sentences together. The paired
  windows overlap, so aligning them reveals which starts later and hence the labels.

## Limits

- The truth is one person's marks. The v1 README says the first ten clips were marked twice and the later marks are
  used. The frozen manifest's "one pass" wording is imprecise and is left unchanged. A mark more than 0.2 s off
  risks an incorrect label.
- Early starts and late stops are left out, so the whole clip is not covered.
- Events from one scene are related, and the two windows of a pair overlap by 75 % or more.
- The windows differ in where objects are in the first frame. That is part of the video, yet it means a correct
  answer does not prove that the model timed the event itself.
- The clips are re-encoded once more than in v1.

## Open label questions

`roles_3-19`, `roles_5-28` and `roles_7-25` are v1 statements about who moves. Their labels come from the movement
of the centre of the interpolated box, while the hand marks have their own "moves" field. No label has been changed,
and this experiment does not use those statements.

## Manifest (`v2/fresh/manifest.json`)

| key | content |
|---|---|
| `videos` | `video_id`, `path` (relative to `v2/fresh/`), scene, split, source path and frame range, frames, fps, size, hashes |
| `events` | `event_id`, scene, object, action, marked source frame and time |
| `quartets` | one event and one gap, with `videos.w0`, `videos.w1`, event time in each and the two `claims` |
| `queries` | `query_id`, `video_path`, `claim`, `label`, split, scene, action, gap, window, true and claimed time |
| `exclusions`, `counts`, `settings`, `provenance` | what was left out, totals, fixed choices, origin |

Give a model only the video and the `claim` text. File names contain the source start frame and must stay hidden.

## Commands (from `video-claim-verification/`)

```
python v2\make_controls.py --check
python v2\make_controls.py --verify
python v2\test_controls.py
```

Running `make_controls.py` with no flag cuts and overwrites the clips. A different ffmpeg build can change the
bytes, which makes earlier runs unscorable.
