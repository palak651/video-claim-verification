"""Unit tests for timing_defs.py. Run from video-claim-verification/: python v2/test_timing_defs.py"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import timing_defs as T


class TestFill(unittest.TestCase):
    def test_joins_gaps(self):
        self.assertEqual(list(T.fill([1, np.nan, 3])), [1, 2, 3])

    def test_constant_outside(self):
        self.assertEqual(list(T.fill([np.nan, 2, np.nan])), [2, 2, 2])

    def test_nothing(self):
        self.assertIsNone(T.fill([np.nan, np.nan]))


class TestBoxTrack(unittest.TestCase):
    def test_centre_and_width(self):
        centres, widths = T.box_track([[10, 0, 30, 40], None])
        self.assertEqual(list(centres[0]), [20, 20])
        self.assertTrue(np.isnan(centres[1]).all())
        self.assertEqual(widths[0], 20)
        self.assertTrue(np.isnan(widths[1]))


class TestRunsOf(unittest.TestCase):
    def test_minimum_length(self):
        self.assertEqual(T.runs_of([0, 1, 1, 0, 1, 1, 1, 0], minimum=3), [(4, 7)])

    def test_none(self):
        self.assertEqual(T.runs_of([0, 0, 0]), [])

    def test_reaching_the_end(self):
        self.assertEqual(T.runs_of([0, 1, 1]), [(1, 3)])


class TestSharedSpan(unittest.TestCase):
    def step(self):
        # 100 px wide object, still for 1 s, moving 1 px/frame for 2 s, still after that
        return np.array([min(max(f - 24, 0), 48) for f in range(144)], float), np.full(144, 100.0)

    def test_never_moves(self):
        self.assertIsNone(T.shared_span(np.zeros(144), np.full(144, 100.0)))

    def test_step(self):
        centres, widths = self.step()
        start, stop = T.shared_span(centres, widths)
        self.assertAlmostEqual(start, 30 / 24)   # first frame more than 5 % away and staying away
        self.assertAlmostEqual(stop, 67 / 24)    # first frame of the final resting position

    def test_already_moving(self):
        centres = np.arange(144) * 2.0
        self.assertEqual(T.shared_span(centres, np.full(144, 100.0))[0], 0.0)

    def test_still_moving_at_the_end(self):
        centres = np.arange(144) * 2.0
        self.assertIsNone(T.shared_span(centres, np.full(144, 100.0))[1])

    def test_scale_does_not_matter(self):
        centres, widths = self.step()
        one = T.shared_span(centres, widths)
        two = T.shared_span(centres * 3, widths * 3)
        self.assertEqual(one, two)

    def test_gap_is_joined(self):
        centres, widths = self.step()
        centres[40:50] = np.nan
        self.assertEqual(T.shared_span(centres, widths), T.shared_span(*self.step()))

    def test_two_dimensions(self):
        centres = np.zeros((144, 2))
        centres[:, 1] = np.minimum(np.maximum(np.arange(144) - 24, 0), 47)
        start, stop = T.shared_span(centres, np.full(144, 100.0))
        self.assertGreater(start, 1.0)
        self.assertLess(stop, 3.0)

    def test_bad_width(self):
        self.assertIsNone(T.shared_span(np.zeros(144), np.full(144, np.nan)))


class TestSpeedSpan(unittest.TestCase):
    def motion(self, speed=3.0, first=24, last=72, frames=144, width=100.0):
        x = np.clip(np.arange(frames) - first, 0, last - first) * speed
        return x, np.full(frames, width)

    def test_step(self):
        start, stop = T.speed_span(*self.motion(), fraction=0.01)
        self.assertLessEqual(abs(start - 1.0), 2 / 24)
        self.assertLessEqual(abs(stop - 3.0), 2 / 24)

    def test_never_moves(self):
        self.assertIsNone(T.speed_span(np.zeros(144), np.full(144, 100.0)))

    def test_already_moving(self):
        start, stop = T.speed_span(np.arange(144) * 3.0, np.full(144, 100.0), fraction=0.01)
        self.assertEqual(start, 0.0)
        self.assertIsNone(stop)

    def test_short_burst_is_dropped(self):
        x = 3.0 * np.clip(np.arange(144) - 24, 0, 3)
        self.assertIsNone(T.speed_span(x, np.full(144, 100.0), fraction=0.01))

    def test_window_widens_a_ramp(self):
        x, w = self.motion()
        one = T.speed_span(x, w, fraction=0.01, window=1)
        six = T.speed_span(x, w, fraction=0.01, window=6)
        self.assertLessEqual(six[0], one[0])
        self.assertGreaterEqual(six[1], one[1])
        self.assertNotEqual(one, six)

    def test_scale_does_not_matter(self):
        x, w = self.motion()
        self.assertEqual(T.speed_span(x, w, fraction=0.01), T.speed_span(x * 3, w * 3, fraction=0.01))

    def test_gap_is_joined(self):
        x, w = self.motion()
        y = x.copy()
        y[40:50] = np.nan
        self.assertEqual(T.speed_span(y, w, fraction=0.01), T.speed_span(x, w, fraction=0.01))

    def test_two_dimensions(self):
        centres = np.zeros((144, 2))
        centres[:, 1] = np.clip(np.arange(144) - 24, 0, 48) * 3.0
        start, stop = T.speed_span(centres, np.full(144, 100.0), fraction=0.01)
        self.assertGreater(start, 0.5)
        self.assertLess(stop, 3.5)

    def test_bad_width(self):
        self.assertIsNone(T.speed_span(np.zeros(144), np.full(144, np.nan)))


class TestNames(unittest.TestCase):
    def test_percent(self):
        self.assertEqual(T.percent(0.0025), "0.25%")
        self.assertEqual(T.percent(0.05), "5%")

    def test_candidate_names(self):
        self.assertEqual(T.candidate_name({"rule": "speed", "fraction": 0.01, "window": 3}), "speed 1% k=3")
        self.assertEqual(T.candidate_name({"rule": "displacement", "fraction": 0.05, "hold": 0.5}),
                         "disp 5% hold 0.5s")

    def test_grid_size(self):
        self.assertEqual(len(T.CANDIDATES), 1 + len(T.GRID_F) * len(T.GRID_K))


class TestRank(unittest.TestCase):
    def test_tie_break_on_p90(self):
        table = {"a": ([0.0, 0.2], 2), "b": ([0.1, 0.1], 2)}
        self.assertEqual(T.rank(table)[0]["name"], "b")

    def test_incomplete_goes_last(self):
        table = {"full": ([1.0], 1), "partial": ([0.0], 2)}
        self.assertEqual(T.rank(table)[0]["name"], "full")

    def test_empty(self):
        row = T.rank({"a": ([], 0)})[0]
        self.assertIsNone(row["median"])
        self.assertEqual(row["coverage"], 0.0)


class TestDrawnBounds(unittest.TestCase):
    def marks(self, boxes):
        return {"fps": 10, "frames": 20, "objects": {"a": {"moves": True, "start": 5, "stop": 10, "boxes": boxes}}}

    def test_crossing_between_drawn_frames(self):
        marks = self.marks({"0": [0, 0, 10, 20], "5": [10, 0, 20, 20], "10": [20, 0, 30, 20], "19": [20, 0, 30, 20]})
        bounds = T.drawn_bounds(marks, "a")
        self.assertEqual(bounds["start"], (0.0, 0.5))
        self.assertEqual(bounds["stop"], (0.5, 1.0))

    def test_no_movement(self):
        marks = self.marks({"0": [0, 0, 10, 20], "19": [0, 0, 10, 20]})
        self.assertEqual(T.drawn_bounds(marks, "a"), {"start": None, "stop": None})

    def test_still_moving_at_the_end(self):
        marks = self.marks({"0": [0, 0, 10, 20], "5": [10, 0, 20, 20], "19": [40, 0, 50, 20]})
        marks["objects"]["a"]["stop"] = 20
        self.assertIsNone(T.drawn_bounds(marks, "a")["stop"])

    def test_unknown_object(self):
        self.assertEqual(T.drawn_bounds(self.marks({}), "b"), {"start": None, "stop": None})


class TestScriptSpan(unittest.TestCase):
    def track(self, xs):
        return [{"t": i / 24, "pos": [x, 0.0, 0.0]} for i, x in enumerate(xs)]

    def test_move_between_rests(self):
        xs = [0.0] * 24 + [float(i) for i in range(1, 25)] + [24.0] * 24
        start, stop = T.script_span(self.track(xs))
        self.assertEqual(start, 23 / 24)
        self.assertEqual(stop, 47 / 24)

    def test_never_moves(self):
        self.assertIsNone(T.script_span(self.track([1.0] * 24)))

    def test_moving_at_the_first_frame(self):
        self.assertEqual(T.script_span(self.track([float(i) for i in range(24)]))[0], 0.0)


class TestMarkSpan(unittest.TestCase):
    def marks(self, moves, start, stop):
        return {"fps": 24, "frames": 144, "objects": {"a": {"moves": moves, "start": start, "stop": stop}}}

    def test_moves(self):
        self.assertEqual(T.mark_span(self.marks(True, 12, 96), "a"), (0.5, 4.0))

    def test_stays(self):
        self.assertIsNone(T.mark_span(self.marks(False, None, None), "a"))

    def test_never_stops_is_kept_as_the_clip_end(self):
        self.assertEqual(T.mark_span(self.marks(True, 12, 144), "a"), (0.5, 6.0))


class TestLabels(unittest.TestCase):
    def test_label(self):
        self.assertTrue(T.label(1.0, 1.1))
        self.assertFalse(T.label(1.0, 1.2))
        self.assertFalse(T.label(1.0, None))

    def test_bound_label(self):
        self.assertTrue(T.bound_label(1.0, (0.9, 1.1)))
        self.assertFalse(T.bound_label(2.0, (0.9, 1.1)))
        self.assertIsNone(T.bound_label(1.15, (0.9, 1.1)))
        self.assertFalse(T.bound_label(1.0, None))


class TestSummary(unittest.TestCase):
    def test_values(self):
        result = T.summary([-1.0, 0.0, 2.0])
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["median_signed"], 0.0)
        self.assertEqual(result["median"], 1.0)
        self.assertEqual(result["max"], 2.0)


class TestDifferences(unittest.TestCase):
    def rows(self):
        return [
            {"scene": "a", "object": "x", "kind": "person", "source": "script", "what": "start", "time": 1.0, "censored": False},
            {"scene": "a", "object": "x", "kind": "person", "source": "clay", "what": "start", "time": 1.5, "censored": False},
            {"scene": "a", "object": "x", "kind": "person", "source": "script", "what": "stop", "time": 3.0, "censored": False},
            {"scene": "a", "object": "x", "kind": "person", "source": "clay", "what": "stop", "time": 2.5, "censored": False},
            {"scene": "a", "object": "x", "kind": "person", "source": "mark", "what": "stop", "time": 6.0, "censored": True},
        ]

    def test_pair_and_groups(self):
        result = T.differences(self.rows())["script-clay"]
        self.assertEqual(result["all"]["n"], 2)
        self.assertEqual(result["start"]["n"], 1)
        self.assertEqual(result["stop"]["median"], 0.5)
        self.assertEqual(result["person"]["n"], 2)

    def test_censored_is_left_out(self):
        self.assertNotIn("clay-mark", T.differences(self.rows()))


class TestRealScene(unittest.TestCase):
    def test_forty_scenes(self):
        self.assertEqual(len(T.scene_names()), 40)

    def test_timing_3_blue_car(self):
        # the example in the task: 4.50 s by script, 3.75 s by the clay threshold, 4.79 s by hand mark
        car = T.read_scene(T.ROOT, "timing_3")["objects"]["blue_car"]
        self.assertEqual(car["script"], (0.5, 4.5))
        self.assertEqual(car["clay"], (0.5, 3.75))
        self.assertAlmostEqual(car["mark"][1], 115 / 24)

    def test_timing_3_no_candidate_reaches_the_script_stop(self):
        # The car eases out; its last visible motion is sub-pixel. The chosen speed rule is
        # early but honest, and no rule in the grid lands within 0.25 s of the script.
        car = T.read_scene(T.ROOT, "timing_3")["objects"]["blue_car"]
        chosen = car["spans"][T.candidate_name(T.CHOSEN)]
        self.assertEqual(T.candidate_name(T.CHOSEN), "speed 0.25% k=1")
        self.assertAlmostEqual(chosen[1], 3.583, places=3)
        self.assertGreater(abs(chosen[1] - car["script"][1]), 0.25)
        case = T.timing_3_case({"timing_3": T.read_scene(T.ROOT, "timing_3")})
        self.assertEqual(case["within_0.25_s"], [])
        self.assertGreater(case["best_gap_s"], 0.25)


class TestStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {scene: T.read_scene(T.ROOT, scene) for scene in T.scene_names()}

    def test_selection_picks_the_documented_rule(self):
        self.assertEqual(T.rank(T.tuning_table(self.data))[0]["name"], T.candidate_name(T.CHOSEN))

    def test_chosen_flips_fewer_clay_statements_than_displacement(self):
        chosen = sum(r["flip"] for r in T.clay_statements(self.data, T.CHOSEN))
        old = sum(r["flip"] for r in T.clay_statements(self.data, T.CANDIDATES[0]))
        self.assertEqual(chosen, 9)
        self.assertEqual(old, 29)

    def test_photoreal_bound_still_changes_nothing_with_certainty(self):
        rows = T.photoreal_statements(self.data)
        self.assertEqual(len(rows), 239)
        self.assertEqual(sum(r["flip"] for r in rows), 0)
        self.assertEqual(sum(r["state"] == "uncertain" for r in rows), 137)


if __name__ == "__main__":
    unittest.main()
