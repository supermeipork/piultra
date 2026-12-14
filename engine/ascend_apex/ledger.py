"""Unified provenance-separated JSONL ledger, stepping stones, 4 stopping states, and official submit gate."""

from __future__ import annotations

import datetime
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .core import CANNSUBMIT_ROOT, collect_whitelist_files, whitelist_sha256

LEDGER_FILENAME = ".apex_ledger.jsonl"

VALID_RECORD_TYPES = frozenset({
    "local_proxy",
    "lower_bound",
    "official_receipt",
    "negative_evidence",
    "stepping_stone",
    "microlab_ab",
    "host_sweep",
    "integrity_check",
})

STOP_OFFICIAL_100 = "OFFICIAL_100_VERIFIED"
STOP_OPTIMAL_SPACE = "OPTIMAL_IN_SEARCH_SPACE"
STOP_NEAR_BOUND = "NEAR_MEASURED_BOUND"
STOP_INCOMPLETE = "INCOMPLETE"


@dataclass(frozen=True)
class StoppingVerdict:
    state: str
    reason: str
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ApexLedger:
    """Append-only JSONL ledger strictly separating local proxy, lower bounds, and official receipts."""

    def __init__(self, repo: Path):
        self.repo = repo.resolve()
        self.path = self.repo / LEDGER_FILENAME

    def append(self, record_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        if record_type not in VALID_RECORD_TYPES:
            raise ValueError(f"Invalid record_type '{record_type}'. Must be in {sorted(VALID_RECORD_TYPES)}.")
        entry = {
            "ts": utc_now(),
            "record_type": record_type,
            **payload,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def load_all(self, record_type: str | None = None) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        out: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record_type is None or obj.get("record_type") == record_type:
                out.append(obj)
        return out

    def latest(self, record_type: str) -> dict[str, Any] | None:
        items = self.load_all(record_type)
        return items[-1] if items else None

    def negative_evidence(self, limit: int = 12) -> list[dict[str, Any]]:
        return self.load_all("negative_evidence")[-limit:]

    def best_local_proxy(self) -> dict[str, Any] | None:
        items = [r for r in self.load_all("local_proxy") if r.get("status") == "Pass"]
        if not items:
            return None
        return max(items, key=lambda r: float(r.get("proxy_score", 0.0)))

    def best_by_regime(self) -> dict[str, dict[str, Any]]:
        """Per-regime (tiny / mid_large) and overall stepping stones."""
        best: dict[str, dict[str, Any]] = {}
        for r in self.load_all("stepping_stone"):
            key = str(r.get("regime", "overall"))
            val = float(r.get("metric_value", -1e9))
            if key not in best or val > float(best[key].get("metric_value", -1e9)):
                best[key] = r
        return best

    def is_integrity_verified(self, sha: str) -> bool:
        for r in reversed(self.load_all("integrity_check")):
            if r.get("source_sha256") == sha:
                return bool(r.get("passed"))
        return False

    def count_official_submits(self) -> int:
        return len(self.load_all("official_receipt"))

    def evaluate_stopping(
        self,
        *,
        current_sha: str,
        rounds_done: int,
        max_rounds: int,
        elapsed_min: float,
        max_minutes: float,
        submits_used: int,
        max_submits: int,
        exhaustive_space_done: bool = False,
        exhaustive_space_info: dict[str, Any] | None = None,
        near_bound_gap_us: float | None = None,
        noise_floor_us: float = 0.05,
    ) -> StoppingVerdict | None:
        """Return an auditable StoppingVerdict if a terminal condition holds, else None (continue)."""
        # 1. OFFICIAL_100_VERIFIED: strictly requires official Pass + score >= 100.0 + exact SHA match!
        for rec in reversed(self.load_all("official_receipt")):
            if (
                rec.get("source_sha256") == current_sha
                and rec.get("status") == "Pass"
                and float(rec.get("score") or 0.0) >= 100.0
            ):
                return StoppingVerdict(
                    state=STOP_OFFICIAL_100,
                    reason="Official cannjudge.cn returned Pass with score=100.0 for exact current source_sha256.",
                    evidence={
                        "sid": rec.get("sid"),
                        "lane": rec.get("lane"),
                        "source_sha256": current_sha,
                        "score": rec.get("score"),
                        "visible_best_times": rec.get("visible_best_times"),
                        "note": "Valid for this submission's dynamic best_time snapshot.",
                    },
                )

        # 2. OPTIMAL_IN_SEARCH_SPACE: only when an explicitly enumerated finite set was 100% exhausted.
        if exhaustive_space_done:
            return StoppingVerdict(
                state=STOP_OPTIMAL_SPACE,
                reason="Exhaustively evaluated 100% of explicitly enumerated candidate set.",
                evidence=exhaustive_space_info or {},
            )

        # 3. NEAR_MEASURED_BOUND: verified candidate is within measurement noise of empirical lower bound.
        if near_bound_gap_us is not None and near_bound_gap_us <= noise_floor_us:
            return StoppingVerdict(
                state=STOP_NEAR_BOUND,
                reason=f"Measured gap to empirical lower bound ({near_bound_gap_us:.4f} us) <= noise floor ({noise_floor_us:.4f} us).",
                evidence={
                    "source_sha256": current_sha,
                    "gap_us": round(near_bound_gap_us, 4),
                    "noise_floor_us": noise_floor_us,
                },
            )

        # 4. INCOMPLETE: hard budget exhausted (NEVER fake optimal!).
        if rounds_done >= max_rounds:
            return StoppingVerdict(
                state=STOP_INCOMPLETE,
                reason=f"Round budget exhausted ({rounds_done}/{max_rounds}) without reaching a verified terminal bound.",
                evidence={"rounds_done": rounds_done, "max_rounds": max_rounds, "source_sha256": current_sha},
            )
        if elapsed_min >= max_minutes:
            return StoppingVerdict(
                state=STOP_INCOMPLETE,
                reason=f"Wall-clock budget exhausted ({elapsed_min:.1f}/{max_minutes:.1f} min).",
                evidence={"elapsed_min": round(elapsed_min, 2), "max_minutes": max_minutes, "source_sha256": current_sha},
            )
        if max_submits > 0 and submits_used >= max_submits and rounds_done > 0:
            # Exhausted official submits only stops if caller explicitly ties stop to submit budget
            pass
        return None


def submit_official(
    repo: Path,
    ledger: ApexLedger,
    *,
    lane: str = "auto",
    force: bool = False,
    require_integrity: bool = True,
) -> dict[str, Any]:
    """Gated official 3-lane submission via cannsubmit-mcp, recording exact SHA + live best_time snapshot."""
    sha = whitelist_sha256(repo)
    if require_integrity and not ledger.is_integrity_verified(sha):
        raise RuntimeError(
            f"Refusing official submit: strict-integrity NOT verified for source_sha256={sha[:12]}. "
            f"Run `apex integrity` first."
        )
    if str(CANNSUBMIT_ROOT) not in sys.path:
        sys.path.insert(0, str(CANNSUBMIT_ROOT))
    from cannsubmit_mcp.client import CJClient  # type: ignore
    from cannsubmit_mcp.config import load_config  # type: ignore

    cfg = load_config()
    client = CJClient(cfg)
    files = collect_whitelist_files(repo)
    receipt = client.submit(
        files,
        lane_name=None if lane == "auto" else lane,
        force=force,
        wait_cooldown=True,
        guard_score=False,
    )
    sid = receipt["sid"]
    used_lane = receipt.get("lane", lane)
    sub_obj = client.result(sid, lane_name=used_lane, wait=True, include_cases=True, with_ranking=True)
    res = sub_obj.to_dict(include_cases=True) if hasattr(sub_obj, "to_dict") else dict(sub_obj)
    sub_meta = res.get("submission") or {}
    score_obj = res.get("score")
    score_val = score_obj.get("value") if isinstance(score_obj, dict) else score_obj
    status_val = sub_meta.get("status") or res.get("status")
    sid_val = sub_meta.get("sid") or sid

    vis_cases = [c for c in (res.get("cases") or []) if c.get("visible")]
    vis_best = {str(c.get("index", c.get("case"))): c.get("best_time_us") for c in vis_cases}
    vis_times = {str(c.get("index", c.get("case"))): c.get("time_us") for c in vis_cases}
    agg = res.get("aggregate") or {}
    vis_agg = agg.get("visible") or {}
    hid_agg = agg.get("hidden") or {}
    vis_avg = vis_agg.get("case_score_mean") or vis_agg.get("avg_case_score")
    hid_avg = hid_agg.get("case_score_mean") or hid_agg.get("avg_case_score")

    entry = ledger.append("official_receipt", {
        "provenance": "official_cannjudge",
        "is_official": True,
        "sid": sid_val,
        "lane": used_lane,
        "source_sha256": sha,
        "status": status_val,
        "score": float(score_val) if score_val is not None else 0.0,
        "vis_avg": round(float(vis_avg), 4) if vis_avg is not None else None,
        "hid_avg": round(float(hid_avg), 4) if hid_avg is not None else None,
        "visible_times_us": vis_times,
        "visible_best_times": vis_best,
    })
    return entry


def _extract_official_dict(sub_obj: Any, sid_fallback: str, lane_name: str, sha: str) -> dict[str, Any]:
    res = sub_obj.to_dict(include_cases=True) if hasattr(sub_obj, "to_dict") else dict(sub_obj)
    sub_meta = res.get("submission") or {}
    score_obj = res.get("score")
    score_val = score_obj.get("value") if isinstance(score_obj, dict) else score_obj
    vis_cases = [c for c in (res.get("cases") or []) if c.get("visible")]
    agg = res.get("aggregate") or {}
    vis_avg = (agg.get("visible") or {}).get("case_score_mean")
    hid_avg = (agg.get("hidden") or {}).get("case_score_mean")
    return {
        "provenance": "official_cannjudge",
        "is_official": True,
        "sid": sub_meta.get("sid") or sid_fallback,
        "lane": lane_name,
        "source_sha256": sha,
        "status": sub_meta.get("status") or res.get("status"),
        "score": float(score_val) if score_val is not None else 0.0,
        "vis_avg": round(float(vis_avg), 4) if vis_avg is not None else None,
        "hid_avg": round(float(hid_avg), 4) if hid_avg is not None else None,
        "visible_times_us": {str(c.get("index", c.get("case"))): c.get("time_us") for c in vis_cases},
        "visible_best_times": {str(c.get("index", c.get("case"))): c.get("best_time_us") for c in vis_cases},
    }


def submit_official_paired_ab(
    base_files: list[dict[str, str]],
    base_sha: str,
    cand_files: list[dict[str, str]],
    cand_sha: str,
    ledger: ApexLedger,
    *,
    lane_a: str = "agy",
    lane_b: str = "pi",
    force: bool = True,
) -> dict[str, Any]:
    """Same-window paired Official A-B verification using two distinct lanes to cancel cluster-load drift!"""
    if str(CANNSUBMIT_ROOT) not in sys.path:
        sys.path.insert(0, str(CANNSUBMIT_ROOT))
    from cannsubmit_mcp.client import CJClient  # type: ignore
    from cannsubmit_mcp.config import load_config  # type: ignore

    client = CJClient(load_config())
    # MUST run strictly serially (submit A -> wait result A -> submit B -> wait result B)
    # because team ranking_submission_mode=latest overwrites the team score!
    # Using two different lanes (lane_a vs lane_b) eliminates the 180s same-lane cooldown!
    rec_a = client.submit(base_files, lane_name=lane_a, force=force, wait_cooldown=True, guard_score=False)
    sub_a = client.result(rec_a["sid"], lane_name=lane_a, wait=True, include_cases=True, with_ranking=True)
    a = _extract_official_dict(sub_a, rec_a["sid"], lane_a, base_sha)
    rec_b = client.submit(cand_files, lane_name=lane_b, force=force, wait_cooldown=True, guard_score=False)
    sub_b = client.result(rec_b["sid"], lane_name=lane_b, wait=True, include_cases=True, with_ranking=True)
    b = _extract_official_dict(sub_b, rec_b["sid"], lane_b, cand_sha)
    ledger.append("official_receipt", {**a, "paired_role": "A_base", "paired_peer": b["sid"]})
    ledger.append("official_receipt", {**b, "paired_role": "B_cand", "paired_peer": a["sid"]})

    vis_time_deltas = {}
    for k in sorted(a["visible_times_us"].keys(), key=lambda x: int(x) if x.isdigit() else 99):
        ta, tb = a["visible_times_us"].get(k), b["visible_times_us"].get(k)
        if ta is not None and tb is not None:
            vis_time_deltas[k] = round(tb - ta, 4)

    return {
        "provenance": "official_cannjudge_paired_ab",
        "base": a,
        "cand": b,
        "both_pass": a["status"] == "Pass" and b["status"] == "Pass",
        "paired_score_delta": round(b["score"] - a["score"], 4),
        "paired_vis_delta": round((b["vis_avg"] or 0.0) - (a["vis_avg"] or 0.0), 4),
        "paired_hid_delta": round((b["hid_avg"] or 0.0) - (a["hid_avg"] or 0.0), 4),
        "vis_time_deltas_us": vis_time_deltas,
    }
