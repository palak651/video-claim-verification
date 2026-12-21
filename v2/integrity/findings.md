# Motion manifest hash audit

Audit of the failure of `v2/fresh_eval.py verify-motion`: the manifest hash recorded in
`v2/motion.json` does not match the bytes of `v2/fresh/manifest.json` on disk.

Checked with `v2/integrity/check.py`; no original file was modified. The script writes only one
temporary copy of the recovered manifest outside the repository, for the scorer, and deletes it.

## Verdict

**Exact preimage recovered.** The failure is line endings, not content.

- `v2/fresh/manifest.json` on disk is CRLF: 466,269 bytes, 14,363 CRLF and no lone CR.
- Converting every CRLF to LF gives 451,906 bytes whose SHA-256 is exactly the recorded
  `3e50a0d153ffbc475a0964c3a750faa26fcfd51ef73579bb6760d0c12b8c3129`.
- The same holds for the script fingerprint: `v2/motion_check.py` on disk is CRLF (17,352 bytes,
  330 CRLF). Its LF form (17,022 bytes) hashes exactly to the recorded
  `c4c0cca11d37f1611083c77a42fd55354821cc5fa0e0bf2e385dcdee81f83743`.

Because the LF conversion alone is an exact SHA-256 preimage, the recorded bytes are byte for
byte the LF version of the current files. There is no room for a wording or provenance change:
such a change would alter the bytes and (barring a SHA-256 collision) the hash. The "human
wording cleanup" hypothesis is ruled out, not merely unsupported.

All inspected text files are CRLF (`make_controls.py` 478, `fresh_eval.py` 435,
`motion.json` 9,206 CRLF sequences). That is the pattern of a whole-tree Windows conversion.
I did not inspect `.git` metadata or configuration, so I cannot say whether git's `autocrlf`
or an editor produced it; the hash evidence does not depend on that.

## Hashes

| file | stored SHA-256 | recorded SHA-256 | result |
|---|---|---|---|
| `v2/fresh/manifest.json` | `d3be0287a96ed06822d2cc92972a8640140d388b0ce85bf767a4d70e13625d52` | `3e50a0d153ffbc475a0964c3a750faa26fcfd51ef73579bb6760d0c12b8c3129` | CRLF->LF matches exactly |
| `v2/motion_check.py` | `cfc0f95f0439b846e5a2f060c86be4f8e9061880442709de38b65ecc7df76b44` | `c4c0cca11d37f1611083c77a42fd55354821cc5fa0e0bf2e385dcdee81f83743` | CRLF->LF matches exactly |

`check.py` compares only against the hashes recorded in `motion.json`; no expected hash is
substituted and no check is relaxed.

## Stored data checked against the manifest

- **Clips:** 179 of 179 files exist under `v2/fresh/`, and every byte length and SHA-256 agrees
  with the manifest (16,746,355 bytes). `motion.json`'s per-video fingerprints also equal the
  manifest's 179 video hashes.
- **Queries:** 376 recorded rows and 376 manifest queries, no duplicates or extras. For every
  query the recorded `claim`, `label`, `video_id`, `window`, `quartet_id`, `claim_id`, `scene`,
  `split`, `action` and `gap_seconds` equal the manifest's, every label is true/false, every
  score is finite, and every `query_id` names its claim and window.
- **Pairs:** 188 recorded pairs for 188 manifest claims, none missing or repeated. Each pair's
  true window, sentence, true/false scores, difference and win/tie/loss outcome are consistent
  with the recorded query rows.

## Summary recomputed by the original scorer

`v2/fresh_eval.py verify_motion` was run on the exact recovered LF bytes through a temporary
path. It reports **0 discrepancies** for scenes, pairs, wins/ties/losses, win rates and means
(overall, by gap, by action):

- all test: 25 scenes, 148 pairs, 128 / 0 / 20 wins/ties/losses, mean difference
  `0.6030050505`, win share `0.8700`
- gap 0.5 s: 74 pairs, 57 / 0 / 17, mean difference `0.4918650042`
- gap 1.0 s: 74 pairs, 71 / 0 / 3, mean difference `0.7141450968`

## What is not verified

- The per-query motion scores themselves: re-deriving them needs a motion run with ffmpeg.
  Only their recorded values, mapping and arithmetic were checked.
- The bootstrap intervals: `motion_check.py` uses NumPy's generator and `fresh_eval.py` uses
  `random.Random`, so they are deliberately not compared. The `by_true_window` groups are also
  outside `verify_motion`'s comparison.
- The truth of the hand marks, and that the clips still show their source frames (needs ffmpeg).
- The recorded NumPy version (2.3.5) was not re-checked.

## Repair commands for review (not run)

Minimal, content-preserving restore of the LF bytes. In PowerShell, pipe a here-string to Python
so no quoting is lost:

```powershell
@'
from pathlib import Path
p = Path("v2/fresh/manifest.json")
b = p.read_bytes()
assert b.count(b"\r\n") == b.count(b"\n") == b.count(b"\r")
p.write_bytes(b.replace(b"\r\n", b"\n"))
'@ | python -
```

```powershell
@'
from pathlib import Path
p = Path("v2/motion_check.py")
b = p.read_bytes()
assert b.count(b"\r\n") == b.count(b"\n") == b.count(b"\r")
p.write_bytes(b.replace(b"\r\n", b"\n"))
'@ | python -
```

Then, to confirm: `python v2\fresh_eval.py verify-motion`.

Durable alternative, for review before any change: add a `.gitattributes` rule such as
`* text=auto eol=lf` (or set `core.autocrlf` to `input`/`false`) and re-checkout, so that LF is
kept in the working tree. Review `git status` afterwards: depending on the index, the
conversion can show as a whole-file diff.
