import datetime as dt
import importlib.util
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CTL_PATH = REPO_ROOT / "scripts" / "windows" / "llm_ctl.py"

spec = importlib.util.spec_from_file_location("llm_ctl", CTL_PATH)
ctl = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(ctl)


class TestLlmCtlScheduleAndDecisions(unittest.TestCase):
    def setUp(self):
        ctl.cfg = {
            "game_windows": [
                {"start_day": "fri", "start": "17:00", "end_day": "sun", "end": "23:00"}
            ],
            "game_path_patterns": ["\\steamapps\\common\\", "\\riot games\\"],
            "game_process_names": ["cyberpunk2077.exe"],
            "ignore_process_names": ["basalt", "steam", "dwm", "explorer"],
            "vram_game_threshold_mib": 2048,
        }
        ctl.state = {"manual": None, "skip_dates": []}

    def test_weekend_game_window_bounds(self):
        # Saturday 14:00 is inside Fri 17:00 -> Sun 23:00
        sat = dt.datetime(2026, 12, 26, 14, 0)
        in_win, nxt, end = ctl.schedule_info(sat)
        self.assertTrue(in_win)
        self.assertEqual(end, dt.datetime(2026, 12, 27, 23, 0))
        self.assertEqual(nxt, dt.datetime(2026, 12, 27, 23, 0))

        # Wednesday 03:00 is outside
        wed = dt.datetime(2026, 12, 23, 3, 0)
        in_win2, _, end2 = ctl.schedule_info(wed)
        self.assertFalse(in_win2)
        self.assertIsNone(end2)

    def test_skip_dates_disables_specific_game_window(self):
        # Window starts Friday 2026-12-25
        ctl.state["skip_dates"] = ["2026-12-25"]
        sat = dt.datetime(2026, 12, 26, 14, 0)
        in_win, _, _ = ctl.schedule_info(sat)
        self.assertFalse(in_win)

    def test_decision_priority_order(self):
        wed = dt.datetime(2026, 12, 23, 3, 0)
        sat = dt.datetime(2026, 12, 26, 14, 0)

        # Default on outside game window, off inside game window
        self.assertEqual(ctl.decide(wed, None), (True, "default"))
        self.assertEqual(ctl.decide(sat, None), (False, "game window"))

        # Manual start overrides game window, but NOT a running game unless force=True
        ctl.state["manual"] = {"mode": "on", "until": "2026-12-28T00:00", "force": False, "by": "api"}
        self.assertEqual(ctl.decide(sat, None), (True, "manual start"))
        want, reason = ctl.decide(sat, "eldenring")
        self.assertFalse(want)
        self.assertIn("game running", reason)

        # Force start overrides even a running game
        ctl.state["manual"]["force"] = True
        self.assertEqual(ctl.decide(sat, "eldenring"), (True, "manual start (force)"))

        # Manual stop overrides default-on window
        ctl.state["manual"] = {"mode": "off", "until": "2026-12-24T00:00", "force": False, "by": "local"}
        self.assertEqual(ctl.decide(wed, None), (False, "manual stop"))

    def test_match_game_process_by_path_name_and_vram(self):
        # Steam client itself is ignored, game inside steamapps\common is matched
        procs = [
            r"steam|C:\Program Files (x86)\Steam\steam.exe",
            r"eldenring|D:\Games\steamapps\common\ELDEN RING\Game\eldenring.exe",
        ]
        self.assertEqual(ctl.match_game_process(procs, []), "eldenring")

        # Non-whitelisted process using >= 2048 MiB VRAM triggers detection
        gpu_apps = [
            r"D:\llm\basalt\bin\basalt.exe, 15100",
            r"C:\Games\Custom\demo.exe, 4096",
        ]
        self.assertEqual(ctl.match_game_process([], gpu_apps), "demo.exe")

        # Below threshold does not trigger
        self.assertIsNone(ctl.match_game_process([], [r"C:\Tools\viewer.exe, 512"]))

    def test_week_minute_rejects_invalid_time(self):
        with self.assertRaises(ValueError):
            ctl.week_minute("mon", "25:00")


if __name__ == "__main__":
    unittest.main()
