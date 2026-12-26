import datetime as dt
import importlib.util
import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ORCH_PATH = REPO_ROOT / "orchestrator" / "qwen4_orchestrator.py"

spec = importlib.util.spec_from_file_location("qwen4_orchestrator", ORCH_PATH)
orch = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(orch)


class TestExpertProfileValidation(unittest.TestCase):
    def test_valid_profile_bytes(self):
        pairs = [(layer, expert) for layer in range(8) for expert in range(8)]
        raw = struct.pack("<5I", 1, 40, 256, 10240, len(pairs)) + b"".join(
            struct.pack("<2H", l, e) for l, e in pairs
        )
        ok, desc = orch.validate_expert_profile_bytes(raw)
        self.assertTrue(ok, desc)
        self.assertIn("40x256", desc)

    def test_rejects_short_truncated_out_of_range_and_duplicates(self):
        self.assertFalse(orch.validate_expert_profile_bytes(b"short")[0])
        truncated = struct.pack("<5I", 1, 40, 256, 10240, 10) + b"\x00" * 12
        self.assertFalse(orch.validate_expert_profile_bytes(truncated)[0])
        oob = struct.pack("<5I", 1, 40, 256, 10240, 1) + struct.pack("<2H", 40, 0)
        self.assertFalse(orch.validate_expert_profile_bytes(oob)[0])
        dup = struct.pack("<5I", 1, 40, 256, 10240, 2) + struct.pack("<4H", 3, 7, 3, 7)
        self.assertFalse(orch.validate_expert_profile_bytes(dup)[0])


class TestBootstrapScripts(unittest.TestCase):
    def _base_cfg(self):
        return {
            "COLAB_ENGINE": "basalt-ada",
            "COLAB_API_KEY": "test-placeholder-key",
            "COLAB_BASALT_KV": "nvfp4",
            "COLAB_BASALT_MAX_CONTEXT": "262144",
            "COLAB_BASALT_MAX_RUNNING": "2",
            "COLAB_BASALT_DRAFTER": "dflash2",
            "COLAB_BASALT_PLE_IO": "ram",
            "COLAB_BASALT_VISION": "dynamic",
            "COLAB_BASALT_CONV_CACHE_MIB": "16384",
            "COLAB_BASALT_CONV_CACHE_SLOTS": "24",
            "COLAB_BASALT_CONV_CACHE_MIN_TOKENS": "8192",
            "COLAB_BASALT_CONV_CACHE_EVICTION": "lru",
            "COLAB_BASALT_REASONING_BUDGET_TOKENS": "8192",
            "COLAB_BASALT_REASONING_WRAP_UP": "bare",
            "COLAB_BASALT_THINKING_MAX_CODEBLOCKS": "8",
            "COLAB_BASALT_FIT_MAX_TOKENS": "true",
            "COLAB_BASALT_FORCE_CALL_ON_REOPEN": "true",
            "COLAB_BASALT_EXPERT_PROFILE_SAVE": "/content/qwen4-l4.prof",
            "COLAB_BASALT_EXPERT_PROFILE_LOCAL": "/nonexistent/qwen4-l4.prof",
        }

    def test_basalt_ada_bootstrap_without_seed_passes_bash_syntax(self):
        script = orch.remote_basalt_ada_bootstrap_script(self._base_cfg())
        bash_src = orch.strip_jupyter_bash_magic(script)
        r = subprocess.run(["bash", "-n"], input=bash_src, text=True, capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('"reasoning-wrap-up": "bare"', script)
        self.assertIn('"expert-profile-save": "/content/qwen4-l4.prof"', script)
        self.assertIn("--api-key-file /content/basalt-api-key", script)
        self.assertNotIn("BASALT_PROF_B64", script)

    def test_basalt_ada_bootstrap_with_valid_seed_embeds_profile(self):
        pairs = [(0, 1), (0, 2), (1, 0), (2, 5)]
        raw = struct.pack("<5I", 1, 40, 256, 10240, len(pairs)) + b"".join(
            struct.pack("<2H", l, e) for l, e in pairs
        )
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(raw)
            tmp_path = tf.name
        try:
            cfg = self._base_cfg()
            cfg["COLAB_BASALT_EXPERT_PROFILE_LOCAL"] = tmp_path
            script = orch.remote_basalt_ada_bootstrap_script(cfg)
            bash_src = orch.strip_jupyter_bash_magic(script)
            r = subprocess.run(["bash", "-n"], input=bash_src, text=True, capture_output=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("BASALT_PROF_B64", script)
        finally:
            os.unlink(tmp_path)

    def test_llama_fallback_bootstrap_passes_bash_syntax_with_or_without_api_key(self):
        for api_key in ("", "test-key"):
            cfg = {"COLAB_ENGINE": "llama.cpp", "COLAB_API_KEY": api_key}
            script = orch.remote_llama_bootstrap_script(cfg)
            bash_src = orch.strip_jupyter_bash_magic(script)
            r = subprocess.run(["bash", "-n"], input=bash_src, text=True, capture_output=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            if not api_key:
                self.assertNotIn("--api-key ''", bash_src)


class TestSchedulingAndSecurityHelpers(unittest.TestCase):
    def test_webhook_signature_is_deterministic_hex_sha256(self):
        sig1 = orch.sign_webhook("secret", "/hooks/qwen4", "1700000000", "evt-1", b'{"ok":true}')
        sig2 = orch.sign_webhook("secret", "/hooks/qwen4", "1700000000", "evt-1", b'{"ok":true}')
        sig3 = orch.sign_webhook("other", "/hooks/qwen4", "1700000000", "evt-1", b'{"ok":true}')
        self.assertEqual(sig1, sig2)
        self.assertEqual(len(sig1), 64)
        self.assertNotEqual(sig1, sig3)

    def test_sanitize_log_text_redacts_emails_and_sk_keys(self):
        if hasattr(orch, "sanitize_log_text"):
            cleaned = orch.sanitize_log_text("user alice@example.com failed with sk-abcdefgh123456")
            self.assertNotIn("alice@example.com", cleaned)
            self.assertNotIn("sk-abcdefgh123456", cleaned)

    def test_candidate_ranking_respects_priority_cu_threshold_and_cooldown(self):
        now = 1_800_000_000.0
        state = {
            "accounts": {
                "01": {"auth_ok": True, "remaining_cu": 20.0, "cooldown_until": 0, "last_used_at": 0},
                "02": {"auth_ok": True, "remaining_cu": 190.0, "cooldown_until": now + 600, "last_used_at": 0},
                "03": {"auth_ok": False, "remaining_cu": 200.0, "cooldown_until": 0, "last_used_at": 0},
                "04": {"auth_ok": True, "remaining_cu": 199.0, "cooldown_until": 0, "last_used_at": 100},
                "05": {"auth_ok": True, "remaining_cu": 120.0, "cooldown_until": 0, "last_used_at": 200},
                "06": {"auth_ok": True, "remaining_cu": 199.0, "cooldown_until": 0, "last_used_at": 50},
            }
        }
        cfg = {
            "MIN_CU_THRESHOLD": "32",
            "PRIORITY_ACCOUNT_IDS": "05",
            "ACCOUNT_IDS": "01,02,03,04,05,06",
        }
        if hasattr(orch, "rank_colab_accounts"):
            ranked = orch.rank_colab_accounts(cfg, state, now=now)
            self.assertEqual(ranked, ["05", "06", "04"])


if __name__ == "__main__":
    unittest.main()
