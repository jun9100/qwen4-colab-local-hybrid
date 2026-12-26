import datetime as dt
import importlib.util
import json
import socket
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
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
        sat = dt.datetime(2026, 12, 26, 14, 0)
        in_win, nxt, end = ctl.schedule_info(sat)
        self.assertTrue(in_win)
        self.assertEqual(end, dt.datetime(2026, 12, 27, 23, 0))
        self.assertEqual(nxt, dt.datetime(2026, 12, 27, 23, 0))

        wed = dt.datetime(2026, 12, 23, 3, 0)
        in_win2, _, end2 = ctl.schedule_info(wed)
        self.assertFalse(in_win2)
        self.assertIsNone(end2)

    def test_skip_dates_disables_specific_game_window_and_future_boundary(self):
        ctl.state["skip_dates"] = ["2026-12-25"]
        sat = dt.datetime(2026, 12, 26, 14, 0)
        in_win, _, _ = ctl.schedule_info(sat)
        self.assertFalse(in_win)

        # On Wed Dec 23, skipping Fri Dec 25 should also exclude Dec 25 17:00 from next boundary
        wed = dt.datetime(2026, 12, 23, 12, 0)
        _, nxt, _ = ctl.schedule_info(wed)
        self.assertIsNone(nxt)

    def test_decision_priority_order(self):
        wed = dt.datetime(2026, 12, 23, 3, 0)
        sat = dt.datetime(2026, 12, 26, 14, 0)

        self.assertEqual(ctl.decide(wed, None), (True, "default"))
        self.assertEqual(ctl.decide(sat, None), (False, "game window"))

        ctl.state["manual"] = {"mode": "on", "until": "2026-12-28T00:00", "force": False, "by": "api"}
        self.assertEqual(ctl.decide(sat, None), (True, "manual start"))
        want, reason = ctl.decide(sat, "eldenring")
        self.assertFalse(want)
        self.assertIn("game running", reason)

        ctl.state["manual"]["force"] = True
        self.assertEqual(ctl.decide(sat, "eldenring"), (True, "manual start (force)"))

        ctl.state["manual"] = {"mode": "off", "until": "2026-12-24T00:00", "force": False, "by": "local"}
        self.assertEqual(ctl.decide(wed, None), (False, "manual stop"))

    def test_match_game_process_by_path_name_and_vram(self):
        procs = [
            r"steam|C:\Program Files (x86)\Steam\steam.exe",
            r"eldenring|D:\Games\steamapps\common\ELDEN RING\Game\eldenring.exe",
        ]
        self.assertEqual(ctl.match_game_process(procs, []), "eldenring")

        gpu_apps = [
            r"D:\llm\basalt\bin\basalt.exe, 15100",
            r"C:\Games\Custom\demo.exe, 4096",
        ]
        self.assertEqual(ctl.match_game_process([], gpu_apps), "demo.exe")
        self.assertIsNone(ctl.match_game_process([], [r"C:\Tools\viewer.exe, 512"]))

    def test_week_minute_rejects_invalid_time(self):
        with self.assertRaises(ValueError):
            ctl.week_minute("mon", "25:00")


class TestLlmCtlHttpSecurity(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        tdp = Path(self.td.name)
        (tdp / "apikey.txt").write_text("unused-basalt-key\n")
        (tdp / "ctltoken.txt").write_text("test-bearer-secret\n")
        (tdp / "llm-ctl.json").write_text(json.dumps({
            "basalt_url": "http://127.0.0.1:1",
            "basalt_key_file": str(tdp / "apikey.txt"),
            "token_file": str(tdp / "ctltoken.txt"),
            "basalt_task": "BasaltServer",
            "listen_host": "127.0.0.1",
            "listen_port": 0,
            "game_windows": [],
        }))
        ctl.load_runtime(root=str(tdp))
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), ctl.Handler)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.td.cleanup()

    def test_local_stop_blocks_browser_csrf_and_requires_json_content_type(self):
        # Cross-origin browser simple POST (Origin + text/plain) must be rejected with 401
        req_csrf = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/local/stop",
            data=b'{"until":"never"}',
            method="POST",
            headers={"Origin": "https://evil.example", "Content-Type": "text/plain"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req_csrf, timeout=2)
        self.assertEqual(ctx.exception.code, 401)

        # Even without Origin, text/plain is rejected
        req_plain = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/local/stop",
            data=b"{}",
            method="POST",
            headers={"Content-Type": "text/plain"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx2:
            urllib.request.urlopen(req_plain, timeout=2)
        self.assertEqual(ctx2.exception.code, 401)

    def test_bearer_prefix_required_and_non_dict_body_returns_400(self):
        # Raw token without "Bearer " prefix must fail
        req_raw = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/status",
            headers={"Authorization": "test-bearer-secret"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req_raw, timeout=2)
        self.assertEqual(ctx.exception.code, 401)

        # Non-dict JSON body must cleanly return 400 (not 500/AttributeError)
        req_arr = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/auto",
            data=b"[]",
            method="POST",
            headers={"Authorization": "Bearer test-bearer-secret", "Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx2:
            urllib.request.urlopen(req_arr, timeout=2)
        self.assertEqual(ctx2.exception.code, 400)

        # Negative Content-Length must return 400
        s = socket.create_connection(("127.0.0.1", self.port), timeout=2)
        try:
            s.sendall(
                b"POST /auto HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Authorization: Bearer test-bearer-secret\r\n"
                b"Content-Type: application/json\r\nContent-Length: -1\r\n\r\n"
            )
            resp = s.recv(1024).decode("utf-8", "replace")
            self.assertIn("400", resp.splitlines()[0])
        finally:
            s.close()


if __name__ == "__main__":
    unittest.main()
