"""Comprehensive unit & OS-sandbox tests for Ascend Apex."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from ascend_apex import WHITELIST_7
from ascend_apex.core import (
    PatchError,
    _inner_coalesced_bytes,
    apply_search_replace,
    assert_whitelisted_path,
    build_diagnosis_card,
    bwrap_cmd,
    git_rollback,
    whitelist_sha256,
)
from ascend_apex.ledger import (
    ApexLedger,
    STOP_INCOMPLETE,
    STOP_NEAR_BOUND,
    STOP_OFFICIAL_100,
    STOP_OPTIMAL_SPACE,
    submit_official,
)
from ascend_apex.loop import extract_json_object, load_model_route, run_autonomous_loop
from unittest import mock


def _init_fake_repo(root: Path) -> Path:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.email", "test@apex.local"], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Apex Test"], check=True)
    for rel in WHITELIST_7:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"// file {rel}\nint value = 1;\n", encoding="utf-8")
    (root / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.16)\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-q", "-m", "init"], check=True)
    return root


class TestApexSecurityAndPatch(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = _init_fake_repo(Path(self._tmp.name))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_whitelist_rejects_escapes_and_non_whitelisted(self) -> None:
        for bad in (
            "CMakeLists.txt",
            "../etc/passwd",
            "/etc/passwd",
            "op_kernel/../CMakeLists.txt",
            "op_kernel/extra.h",
            "",
        ):
            with self.assertRaises(PatchError, msg=f"Should reject {bad}"):
                assert_whitelisted_path(self.repo, bad)

        # Symlink escape attack
        outside = Path(self._tmp.name).parent / "apex_escape_target.txt"
        outside.write_text("secret", encoding="utf-8")
        try:
            target = self.repo / WHITELIST_7[0]
            target.unlink()
            target.symlink_to(outside)
            with self.assertRaises(PatchError):
                assert_whitelisted_path(self.repo, WHITELIST_7[0])
        finally:
            outside.unlink(missing_ok=True)

    def test_atomic_search_replace_and_rollback(self) -> None:
        sha0 = whitelist_sha256(self.repo)
        # 2nd edit fails -> 1st edit MUST NOT be written
        with self.assertRaises(PatchError):
            apply_search_replace(self.repo, [
                {"path": WHITELIST_7[0], "search": "int value = 1;", "replace": "int value = 2;"},
                {"path": WHITELIST_7[1], "search": "NON_EXISTENT", "replace": "x"},
            ])
        self.assertEqual(whitelist_sha256(self.repo), sha0)

        # Valid edit changes SHA, rollback restores exact SHA
        diff = apply_search_replace(self.repo, [
            {"path": WHITELIST_7[0], "search": "int value = 1;", "replace": "int value = 42;"},
        ])
        self.assertIn("+int value = 42;", diff)
        self.assertNotEqual(whitelist_sha256(self.repo), sha0)
        git_rollback(self.repo)
        self.assertEqual(whitelist_sha256(self.repo), sha0)

    def test_ambiguous_search_rejected(self) -> None:
        p = self.repo / WHITELIST_7[0]
        p.write_text("dup\ndup\n", encoding="utf-8")
        with self.assertRaises(PatchError):
            apply_search_replace(self.repo, [{"path": WHITELIST_7[0], "search": "dup", "replace": "x"}])


class TestApexLedgerAndStopping(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = _init_fake_repo(Path(self._tmp.name))
        self.ledger = ApexLedger(self.repo)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_provenance_separation_and_stopping_states(self) -> None:
        sha = whitelist_sha256(self.repo)
        with self.assertRaises(ValueError):
            self.ledger.append("fake_type", {})

        # Local proxy score 100.0 MUST NEVER trigger OFFICIAL_100_VERIFIED!
        self.ledger.append("local_proxy", {"source_sha256": sha, "status": "Pass", "proxy_score": 100.0})
        v = self.ledger.evaluate_stopping(
            current_sha=sha, rounds_done=1, max_rounds=5, elapsed_min=1.0, max_minutes=60.0, submits_used=0, max_submits=2
        )
        self.assertIsNone(v)

        # Official receipt for DIFFERENT sha MUST NOT trigger OFFICIAL_100_VERIFIED!
        self.ledger.append("official_receipt", {"source_sha256": "deadbeef", "status": "Pass", "score": 100.0, "sid": "s1"})
        v2 = self.ledger.evaluate_stopping(
            current_sha=sha, rounds_done=1, max_rounds=5, elapsed_min=1.0, max_minutes=60.0, submits_used=1, max_submits=2
        )
        self.assertIsNone(v2)

        # Budget exhaustion -> INCOMPLETE (never fake optimal)
        v_inc = self.ledger.evaluate_stopping(
            current_sha=sha, rounds_done=5, max_rounds=5, elapsed_min=1.0, max_minutes=60.0, submits_used=0, max_submits=2
        )
        self.assertIsNotNone(v_inc)
        self.assertEqual(v_inc.state, STOP_INCOMPLETE)

        # Exhaustive finite search space -> OPTIMAL_IN_SEARCH_SPACE
        v_opt = self.ledger.evaluate_stopping(
            current_sha=sha, rounds_done=2, max_rounds=5, elapsed_min=1.0, max_minutes=60.0,
            submits_used=0, max_submits=2, exhaustive_space_done=True, exhaustive_space_info={"n": 4}
        )
        self.assertEqual(v_opt.state, STOP_OPTIMAL_SPACE)

        # Near measured bound -> NEAR_MEASURED_BOUND
        v_near = self.ledger.evaluate_stopping(
            current_sha=sha, rounds_done=2, max_rounds=5, elapsed_min=1.0, max_minutes=60.0,
            submits_used=0, max_submits=2, near_bound_gap_us=0.03, noise_floor_us=0.05
        )
        self.assertEqual(v_near.state, STOP_NEAR_BOUND)

        # Exact-SHA official Pass 100.0 -> OFFICIAL_100_VERIFIED!
        self.ledger.append("official_receipt", {"source_sha256": sha, "status": "Pass", "score": 100.0, "sid": "s2"})
        v_100 = self.ledger.evaluate_stopping(
            current_sha=sha, rounds_done=2, max_rounds=5, elapsed_min=1.0, max_minutes=60.0, submits_used=1, max_submits=2
        )
        self.assertEqual(v_100.state, STOP_OFFICIAL_100)

    def test_submit_official_blocked_without_integrity(self) -> None:
        with self.assertRaises(RuntimeError) as ctx:
            submit_official(self.repo, self.ledger, require_integrity=True)
        self.assertIn("strict-integrity NOT verified", str(ctx.exception))


class TestDiagnosisAndSandbox(unittest.TestCase):
    def test_inner_coalescing_and_diagnosis_card_compactness(self) -> None:
        self.assertEqual(_inner_coalesced_bytes([4, 8, 16], [1, 0, 2], "float16"), 32)
        self.assertEqual(_inner_coalesced_bytes([4, 8, 16], [0, 2, 1], "float32"), 4)
        fake_eval = {
            "provenance": "local_proxy_2law",
            "source_sha256": "0123456789abcdef",
            "status": "Pass",
            "pass_count": 50,
            "total_count": 50,
            "estimated_total_score": 76.5,
            "visible_score": 82.8,
            "hidden_score": 75.8,
            "result": [
                {"case": i, "dtype": "float16", "elements": 512 if i < 42 else 262144,
                 "shape": [4, 8, 16], "perm": [1, 0, 2], "block_num": 1 if i < 42 else 40,
                 "time": 3.8, "raw_time_us": 1.17, "case_score": 72.0 + (i % 10)}
                for i in range(50)
            ],
            "isa_diagnostics": {"available": True, "symbols": [{"name": "k_tiny", "text_bytes": 1400, "stack_bytes": 0}]},
        }
        card = build_diagnosis_card(
            fake_eval,
            negative_evidence=[{"failure_mode": "no_improvement", "hypothesis": "blk=40 on tiny", "delta_score": -12.3}],
        )
        self.assertIn("local_proxy_2law", card)
        self.assertIn("NEGATIVE_EVIDENCE_BLACKLIST", card)
        self.assertLess(len(card.split()), 260, f"Diagnosis card too verbose: {len(card.split())} words")

    def test_extract_json_and_model_route(self) -> None:
        obj = extract_json_object('Here is json:\n```json\n{"action":"patch","edits":[]}\n```')
        self.assertEqual(obj["action"], "patch")
        if (Path.home() / ".pi/agent/models.json").is_file():
            route = load_model_route("cc-switch-deep-seek", "deepseek-flash")
            self.assertEqual(route["model"], "deepseek-flash")
            self.assertTrue(route["base_url"].startswith("https://"))

    def test_bwrap_os_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            cmd = bwrap_cmd(["bash", "-c", "echo PID_COUNT=$(ls /proc | grep -c '^[0-9]'); test ! -e /mnt/c && echo NO_MNTC"], repo)
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertIn("NO_MNTC", proc.stdout)
            pid_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("PID_COUNT=")][0]
            self.assertLessEqual(int(pid_line.split("=")[1]), 10)

    def test_autonomous_loop_promote_rollback_and_incomplete_verdict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = _init_fake_repo(Path(td))
            eval_seq = [
                # Baseline
                {"provenance": "local_proxy_2law", "source_sha256": "s0", "status": "Pass", "pass_count": 50, "total_count": 50,
                 "estimated_total_score": 75.0, "visible_score": 8.2, "hidden_score": 66.8, "result": []},
                # Round 1: improved to 78.5 -> passes integrity -> promoted & git committed!
                {"provenance": "local_proxy_2law", "source_sha256": "s1", "status": "Pass", "pass_count": 50, "total_count": 50,
                 "estimated_total_score": 78.5, "visible_score": 8.3, "hidden_score": 70.2, "result": []},
                # Post-promotion three-track refresh
                {"provenance": "local_proxy_2law", "source_sha256": "s1", "status": "Pass", "pass_count": 50, "total_count": 50,
                 "estimated_total_score": 78.5, "visible_score": 8.3, "hidden_score": 70.2, "result": []},
                # Round 2: regresses to 74.0 -> rolled back & recorded in negative_evidence!
                {"provenance": "local_proxy_2law", "source_sha256": "s2", "status": "Pass", "pass_count": 50, "total_count": 50,
                 "estimated_total_score": 74.0, "visible_score": 8.0, "hidden_score": 66.0, "result": []},
            ]
            proposals = [
                {"action": "patch", "hypothesis": "widen c33 copy", "edits": [{"path": WHITELIST_7[4], "search": "int value = 1;", "replace": "int value = 2;"}]},
                {"action": "patch", "hypothesis": "bad blk40 on tiny", "edits": [{"path": WHITELIST_7[4], "search": "int value = 2;", "replace": "int value = 99;"}]},
            ]
            with mock.patch("ascend_apex.loop.ensure_nb_910", return_value={"ready": True, "elapsed_s": 0.1, "bisheng": "9.1.0"}), \
                 mock.patch("ascend_apex.loop.eval_local", side_effect=eval_seq), \
                 mock.patch("ascend_apex.loop.audit_repo_kernels", return_value={"available": True, "hard_blockers": [], "warnings": []}), \
                 mock.patch("ascend_apex.loop.strict_integrity_check", return_value={"provenance": "local_strict_integrity", "source_sha256": "s1", "passed": True, "pass_count": 50, "total_count": 50}), \
                 mock.patch("ascend_apex.loop.call_llm_with_fallback", side_effect=[(p, {"provider": "mock", "model": "mock"}) for p in proposals]):
                out = run_autonomous_loop(repo, max_rounds=2, max_minutes=5.0, no_official_submit=True)

            self.assertEqual(out["verdict"]["state"], STOP_INCOMPLETE)
            self.assertAlmostEqual(out["best_proxy_score"], 78.5)
            # Round 1 promoted (value = 2), Round 2 rolled back (NOT 99!)
            self.assertIn("int value = 2;", (repo / WHITELIST_7[4]).read_text())
            ledger = ApexLedger(repo)
            self.assertEqual(len(ledger.load_all("stepping_stone")), 1)
            self.assertEqual(len(ledger.load_all("negative_evidence")), 1)
            self.assertEqual(ledger.load_all("negative_evidence")[0]["hypothesis"], "bad blk40 on tiny")


if __name__ == "__main__":
    unittest.main()
