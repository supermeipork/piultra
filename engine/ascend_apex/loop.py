"""Zero-bash deterministic optimization loop + unified `apex` CLI."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import DTYPE_BYTES, WHITELIST_7
from .core import (
    PatchError,
    apply_search_replace,
    audit_repo_kernels,
    build_diagnosis_card,
    bwrap_cmd,
    collect_git_ref_files,
    collect_whitelist_files,
    dirty_whitelist_files,
    ensure_nb_910,
    eval_local,
    eval_msprof_physical,
    git_commit_whitelist,
    git_rollback,
    microlab_ab,
    strict_integrity_check,
    sweep_host_tiling,
    whitelist_sha256,
)
from .ledger import ApexLedger, STOP_INCOMPLETE, StoppingVerdict, submit_official, submit_official_paired_ab

MODELS_JSON_PATH = Path.home() / ".pi" / "agent" / "models.json"

SYSTEM_PROMPT = """You are the Proposal Engine inside Ascend Apex (Ascend 910B4, CANN 9.1.0, 20 AIC / 40 AIV @ 1650 MHz, 192 KiB UB, 168 MiB L2, 1088 GB/s Cold-L2 HBM, ~1950 GB/s Warm-L2 PureCopy).

HARD RULES:
1. You have NO bash tool and NO filesystem write tool. You MUST reply with ONE valid JSON object ONLY.
2. You CANNOT declare "optimal" or stop the search. Only the deterministic controller decides termination.
3. Verified 910B4 Silicon Laws:
   - Official 2-Law multi-core tax: blk <= 4 is FREE; blk > 4 pays +0.135 us/core on small kernels.
   - Tiny tensors (<= 4 KiB, 42/50 cases = 84% score weight): use compile-time constexpr straight-line micro-kernels (zero GM tiling reads, zero dynamic loops, blk=1..4).
   - Mid/Large tensors (> 4 KiB): use 2.25s `sweep_host` (`optiling_compat`) or inner-dim byte coalescing (`B_inner`) + vectorized `Vnchwconv` (1B/2B native ONLY — for 4B float32, use `Gather` with `+32B` UB row padding `dstStride=1` OR 2-pass `uint16_t` `TransDataTo5HD`!).
   - DAVINCI C220 ALIGNMENT LAW (prevents ACL error 507035!): EVERY `LocalTensor` UB address passed to `DataCopy`, `DataCopyPad`, `Gather`, `Adds`, AND EVERY entry in `TransDataTo5HD` `srcList[16]` / `dstList[16]` MUST be **32-BYTE ALIGNED** (`addr % 32 == 0`)! For non-32B-multiple row lengths (e.g. `c16` 63x4B=252B, `c03` 8B), pad each UB row stride to a multiple of 32B (e.g. 256B or 32B) and use `DataCopyPad` with `DataCopyExtParams` (`blockLen` in bytes; UB-side stride in 32B blocks, GM-side stride in bytes!).
   - UB Bank conflicts: continuous dual-source vector = +256B/+768B (512B cycle); 2D strided transpose (`stride%16==0`) = +32B (`dstStride=1`).
   - Sync: Raw `LocalTensor + SetFlag/WaitFlag` beats `TQue` by 2.53x; NEVER put `PipeBarrier<PIPE_ALL>()` in hot loops. To avoid hardware deadlock (TLE), EVERY `WaitFlag<ev>(id)` MUST be preceded by a matching `SetFlag<ev>(id)` on EVERY control-flow path (including loop prologue/epilogue for double-buffering!).
   - COHERENCE LAW: NEVER use multi-core (`blockDim > 1`) scalar GM writes (`(__gm__ T*)y[i] = ...`)! AIV scalar DCaches are NOT coherent across cores — non-64B-aligned boundaries silently corrupt adjacent cores' data (WA!). Multi-core writes MUST use 32B-aligned `DataCopy` / `DataCopyPad` from UB!
   - When reducing `blockDim` (`blk` 40 -> 16/20/24/32) on `c31/c32/c33`, you MUST update BOTH `op_host/confusion_transpose_d_tiling.cpp` (`SetBlockDim`) AND the corresponding kernel loop bounds in `op_kernel/confusion_transpose_d.h` in the SAME `patch` so all work is covered (zero WA!).
4. NEVER repeat any hypothesis in NEGATIVE_EVIDENCE_BLACKLIST.
5. All `patch` edits MUST target ONLY the 7 whitelisted files with exact unique `search` substrings.

ALLOWED JSON ACTIONS (output ONLY raw JSON, no prose outside JSON):
Action 1 — `patch` (ALWAYS set `target_cases` to the exact case IDs you optimize, e.g. `[31, 33]` or `[16, 26]`, or `[]` if changing shared tiny ABI across all 42 tiny cases — targeted cases get high-SNR noise-immune evaluation!):
{"action":"patch","hypothesis":"short technical hypothesis","target_regime":"tiny|mid_large|all","target_cases":[31,33],"edits":[{"path":"op_kernel/confusion_transpose_d.h","search":"exact unique snippet","replace":"replacement"}]}
Action 2 — `microlab` (9s standalone bisheng same-process A-B-A-B kernel test):
{"action":"microlab","hypothesis":"short hypothesis","label":"probe_name","compare_bytes":4096,"cpp_source":"full standalone C++ printing MICROLAB_JSON {\\\"ok\\\":true,\\\"old_us\\\":...,\\\"new_us\\\":...}"}
Action 3 — `sweep_host` (2.25s optiling_compat sweep for >4KB cases):
{"action":"sweep_host","hypothesis":"short hypothesis","target_cases":[31,32,33],"variants":[{"name":"blk20","edits":[{"path":"op_host/confusion_transpose_d_tiling.cpp","search":"...","replace":"..."}]}]}
"""

PRIMARY_CHAIN = (
    ("cc-switch-deep-seek", "deepseek-flash"),
    ("cc-switch-deep-seek", "deepseek-flash"),
    ("work2api", "kimi-k3.1-pro"),
    ("work2api", "workbuddy/minimax-m4"),
)
ESCALATE_CHAIN = (
    ("work2api", "kimi-k3.1-pro"),
    ("work2api", "workbuddy/minimax-m4"),
    ("cc-switch-deep-seek", "deepseek-flash"),
)

SUBMIT_ACTION_DOC = """Action 4 — `request_official_submit` (ONLY when you have promoted a verified local gain):
{"action":"request_official_submit","hypothesis":"why current HEAD merits official verification"}
"""


def load_model_route(provider_key: str, model_id: str) -> dict[str, str]:
    """Read endpoint/apiKey/model dynamically from ~/.pi/agent/models.json (zero hardcoded secrets)."""
    if not MODELS_JSON_PATH.is_file():
        raise RuntimeError(f"Model config missing: {MODELS_JSON_PATH}")
    cfg = json.loads(MODELS_JSON_PATH.read_text(encoding="utf-8"))
    providers = cfg.get("providers") or {}
    prov = providers.get(provider_key)
    if not prov:
        raise RuntimeError(f"Provider '{provider_key}' not found in {MODELS_JSON_PATH}")
    return {
        "base_url": str(prov["baseUrl"]).rstrip("/"),
        "api_key": str(prov["apiKey"]),
        "model": model_id,
        "provider": provider_key,
    }


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract a single JSON object from raw model output (handles ```json fences)."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in model output: {text[:240]}")
    return json.loads(cleaned[start : end + 1])


def call_llm_proposal(
    route: dict[str, str],
    diagnosis_card: str,
    repo: Path,
    extra_feedback: str = "",
    *,
    allow_official_submit: bool = False,
    timeout: int = 180,
) -> dict[str, Any]:
    """Single zero-bash LLM call returning one validated JSON action."""
    file_blobs: list[str] = []
    for rel in WHITELIST_7:
        p = repo / rel
        if p.is_file():
            content = p.read_text(encoding="utf-8")
            file_blobs.append(f"=== FILE: {rel} ({len(content)} bytes) ===\n{content}")
    sys_prompt = SYSTEM_PROMPT + (SUBMIT_ACTION_DOC if allow_official_submit else "\nOfficial submission is DISABLED this round; you MUST output `patch`, `microlab`, or `sweep_host`.\n")
    user_msg = (
        f"{diagnosis_card}\n\n"
        + (f"PREVIOUS_ROUND_FEEDBACK:\n{extra_feedback}\n\n" if extra_feedback else "")
        + "CURRENT 7 WHITELISTED SOURCE FILES:\n"
        + "\n\n".join(file_blobs)
        + "\n\nReturn ONE concrete JSON action object now."
    )
    payload = {
        "model": route["model"],
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ],
    }
    req = urllib.request.Request(
        f"{route['base_url']}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {route['api_key']}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"LLM HTTP {exc.code} ({route['provider']}/{route['model']}): {err_body}") from exc
    msg = body["choices"][0]["message"]
    content = msg.get("content") or ""
    return extract_json_object(content)


def call_llm_with_fallback(
    chain: tuple[tuple[str, str], ...],
    diagnosis_card: str,
    repo: Path,
    extra_feedback: str = "",
    *,
    allow_official_submit: bool = False,
    timeout: int = 180,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Try ordered model routes in chain; auto-fallback on 429/503/quota/timeout inside the same round."""
    last_exc: Exception | None = None
    for prov, mid in chain:
        try:
            route = load_model_route(prov, mid)
        except Exception as exc:
            last_exc = exc
            continue
        try:
            prop = call_llm_proposal(
                route, diagnosis_card, repo,
                extra_feedback=extra_feedback,
                allow_official_submit=allow_official_submit,
                timeout=timeout,
            )
            return prop, route
        except Exception as exc:
            last_exc = exc
            print(f"[APEX] Route {prov}/{mid} unavailable ({str(exc)[:140]}), trying next fallback ...", flush=True)
    raise RuntimeError(f"All model routes failed: {last_exc}")


def _targeted_case_delta(base_eval: dict[str, Any], cand_eval: dict[str, Any], target_cases: list[int]) -> tuple[float, float, int]:
    """Return (target_total_pts_delta, non_target_total_pts_delta, n_matched_targets)."""
    tset = set(target_cases)
    base_by = {r["case"]: r for r in base_eval.get("result", [])}
    t_delta = 0.0
    nt_delta = 0.0
    matched = 0
    for r in cand_eval.get("result", []):
        cid = r["case"]
        b = base_by.get(cid)
        if not b:
            continue
        d = (float(r.get("case_score") or 0.0) - float(b.get("case_score") or 0.0)) / 50.0
        if cid in tset:
            t_delta += d
            matched += 1
        else:
            nt_delta += d
    return round(t_delta, 4), round(nt_delta, 4), matched


def _regime_averages(eval_json: dict[str, Any]) -> tuple[float, float]:
    tiny, mid = [], []
    for r in eval_json.get("result", []):
        nbytes = int(r.get("elements", 0)) * DTYPE_BYTES.get(str(r.get("dtype", "float16")), 2)
        cs = float(r.get("case_score", 0.0))
        if nbytes <= 4096:
            tiny.append(cs)
        else:
            mid.append(cs)
    return (
        round(sum(tiny) / max(len(tiny), 1), 4),
        round(sum(mid) / max(len(mid), 1), 4),
    )


def summarize_candidate_diff(base_eval: dict[str, Any], cand_eval: dict[str, Any]) -> str:
    """Produce high-signal per-case delta or exact compile/WA/RE diagnostic feedback."""
    st = cand_eval.get("status", "Unknown")
    if st == "Compile Error":
        clog = str(cand_eval.get("compile_log") or cand_eval.get("error") or "")
        err_lines = [ln for ln in clog.splitlines() if "error:" in ln.lower() or "fatal" in ln.lower() or "undefined" in ln.lower()]
        snippet = "\n".join(err_lines[:12]) if err_lines else clog[-900:]
        return f"COMPILE_ERROR:\n{snippet[:1100]}"
    if st != "Pass":
        bad = [r for r in cand_eval.get("result", []) if r.get("testcase_status") != "Pass"]
        details = [
            f"c{r['case']:02d}({r.get('dtype')} {r.get('shape')}): {r.get('testcase_status')} "
            f"max_diff={r.get('max_abs_diff')} {str(r.get('detail') or r.get('msg') or '')[:90]}"
            for r in bad[:6]
        ]
        hint = ""
        if any("507035" in str(r.get("detail") or r.get("msg") or "") for r in bad):
            hint = " [HINT: ACL 507035 = AI Core exception! Check 32B alignment of ALL UB offsets / Gather / TransDataTo5HD srcList/dstList, UB <= 192KB, and GM bounds!]"
        return f"FAILED_CASES ({len(bad)}): " + " | ".join(details) + hint

    base_by = {r["case"]: r for r in base_eval.get("result", [])}
    deltas: list[tuple[float, str]] = []
    for r in cand_eval.get("result", []):
        cid = r["case"]
        b = base_by.get(cid)
        if not b:
            continue
        bt = float(b.get("time") or 0.0)
        ct = float(r.get("time") or 0.0)
        br = float(b.get("raw_time_us") or 0.0)
        cr = float(r.get("raw_time_us") or 0.0)
        bcs = float(b.get("case_score") or 0.0)
        ccs = float(r.get("case_score") or 0.0)
        dcs = ccs - bcs
        if abs(dcs) >= 0.3 or abs(ct - bt) >= 0.05 or b.get("block_num") != r.get("block_num"):
            deltas.append((
                abs(dcs) + abs(ct - bt),
                f"c{cid:02d}(blk {b.get('block_num')}->{r.get('block_num')}, raw {br:.2f}->{cr:.2f}us, "
                f"t {bt:.2f}->{ct:.2f}us, cs {bcs:.1f}->{ccs:.1f} [{dcs:+.1f}])",
            ))
    deltas.sort(key=lambda x: x[0], reverse=True)
    if not deltas:
        return "PER_CASE_DELTAS: negligible change across all 50 cases."
    return "TOP_PER_CASE_DELTAS: " + "; ".join(s for _, s in deltas[:6])


def _msprof_physical_delta(
    base_phys: dict[int, dict[str, Any]],
    cand_phys: dict[int, dict[str, Any]],
    probe_ids: list[int],
) -> tuple[float, float, bool, str]:
    """Compare pure physical msprof_us (NO fake offset, NO fake score).

    Returns (sum_drop_us, max_case_drop_us, blk_changed, summary_str).
    Positive drop_us means FASTER (cand < base).
    """
    sum_drop = 0.0
    max_drop = -1e9
    blk_changed = False
    parts: list[str] = []
    for cid in probe_ids:
        b = base_phys.get(cid)
        c = cand_phys.get(cid)
        if not b or not c:
            continue
        bm = b.get("msprof_us")
        cm = c.get("msprof_us")
        if bm is None or cm is None:
            continue
        drop = float(bm) - float(cm)
        sum_drop += drop
        if drop > max_drop:
            max_drop = drop
        if b.get("blk") != c.get("blk"):
            blk_changed = True
        if abs(drop) >= 0.02 or b.get("blk") != c.get("blk"):
            parts.append(f"c{cid:02d}(blk {b.get('blk')}->{c.get('blk')}, msprof {bm:.3f}->{cm:.3f}us [{-drop:+.3f}us])")
    if max_drop < -1e8:
        max_drop = 0.0
    summary = "MSPROF_PHYSICAL: " + ("; ".join(parts[:8]) if parts else "no measurable msprof_us change")
    return round(sum_drop, 4), round(max_drop, 4), blk_changed, summary


def run_autonomous_loop(
    repo: Path,
    *,
    max_rounds: int = 10,
    max_minutes: float = 90.0,
    max_submits: int = 12,
    no_official_submit: bool = False,
    primary_provider: str = "cc-switch-deep-seek",
    primary_model: str = "deepseek-flash",
    escalate_provider: str = "work2api",
    escalate_model: str = "workbuddy/max-model",
    escalate_after: int = 2,
    eval_mode: str = "parity",
    judge_mode: str = "official",
    focus: str = "",
) -> dict[str, Any]:
    """Deterministic zero-bash closed optimization loop with strict 4 stopping states.

    judge_mode="official" (default when official submits enabled):
      - Local nb is STRICTLY a pure physical msprof_us + 50/50 integrity pre-filter (ZERO fake score promotion!).
      - Official cannjudge.cn is the SOLE final promotion judge (0.00 objective mismatch!).
    """
    repo = repo.resolve()
    dirty = dirty_whitelist_files(repo)
    if dirty:
        raise RuntimeError(
            f"Refusing to start `apex run`: uncommitted edits in whitelisted files {dirty}. "
            f"Commit or stash them first so `git_rollback` never wipes your work!"
        )
    if no_official_submit:
        judge_mode = "proxy"
    ledger = ApexLedger(repo)
    t_start = time.monotonic()

    print(f"[APEX] Ensuring nb CANN 9.1.0 parity environment (judge_mode={judge_mode}) ...", flush=True)
    nb_info = ensure_nb_910()
    print(f"[APEX] nb ready={nb_info['ready']} ({nb_info['elapsed_s']}s) {nb_info['bisheng']}", flush=True)

    # Baseline evaluation
    base_eval = eval_local(repo, mode="three-track", with_isa=True)
    best_score = float(base_eval.get("estimated_total_score", 0.0))
    base_phys: dict[int, dict[str, Any]] = {}
    if judge_mode in ("official", "bundled"):
        print("[APEX] Measuring pure physical 20-iter trimmed msprof_us baseline (w=40/5, offset=0.0) ...", flush=True)
        mp0 = eval_msprof_physical(repo, iters=20)
        base_phys = mp0.get("cases") or {}
        for r in base_eval.get("result", []):
            pm = base_phys.get(int(r["case"]))
            if pm:
                r["msprof_us"] = pm.get("msprof_us")
                r["aiv_us"] = pm.get("aiv_us")
                r["icache_miss_rate"] = pm.get("icm")
    tiny_avg, mid_avg = _regime_averages(base_eval)
    ledger.append("local_proxy", {
        "provenance": "local_proxy_2law",
        "source_sha256": base_eval["source_sha256"],
        "status": base_eval.get("status"),
        "proxy_score": best_score,
        "vis_score": base_eval.get("visible_score"),
        "hid_score": base_eval.get("hidden_score"),
        "tiny_avg": tiny_avg,
        "mid_avg": mid_avg,
        "round": 0,
    })
    print(
        f"[APEX] Baseline ({base_eval['provenance']}): status={base_eval['status']} "
        f"proxy_total={best_score:.2f} tiny={tiny_avg:.2f} mid_large={mid_avg:.2f}",
        flush=True,
    )

    cur_eval = base_eval
    stagnant = 0
    submits_used = 0
    promoted_since_submit = 0
    gain_since_submit = 0.0
    extra_feedback = ""
    rounds_done = 0
    verdict: StoppingVerdict | None = None

    # Establish Official Champion baseline score (strictly from passing official receipt for exact current HEAD!)
    cur_sha0 = whitelist_sha256(repo)
    head_pass_receipts = [
        r for r in ledger.load_all("official_receipt")
        if r.get("source_sha256") == cur_sha0 and r.get("status") == "Pass"
    ]
    best_official_score = max((float(r.get("score") or 0.0) for r in head_pass_receipts), default=0.0)
    if judge_mode != "bundled" and (not no_official_submit) and submits_used < max_submits and not head_pass_receipts:
        if not ledger.is_integrity_verified(cur_sha0):
            print("[APEX] Running baseline strict-integrity before official calibration anchor ...", flush=True)
            ir0 = strict_integrity_check(repo)
            ledger.append("integrity_check", {"round": 0, **ir0})
        if ledger.is_integrity_verified(cur_sha0):
            try:
                print("[APEX] Submitting baseline official anchor to cannjudge.cn ...", flush=True)
                rec0 = submit_official(repo, ledger, require_integrity=True)
                submits_used += 1
                if rec0.get("status") == "Pass":
                    best_official_score = max(best_official_score, float(rec0.get("score") or 0.0))
                print(
                    f"[APEX] OFFICIAL ANCHOR: sid={rec0['sid']} status={rec0['status']} "
                    f"official={rec0['score']} vis={rec0['vis_avg']} hid={rec0['hid_avg']}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[APEX] Official anchor skipped/failed: {exc}", flush=True)
    # Track wave start ref for same-window paired Official A-B in bundled mode!
    wave_start_ref = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    bundled_drop_us = 0.0
    bundled_commits = 0

    if judge_mode == "official":
        print(f"[APEX] OFFICIAL-JUDGED MODE ACTIVE (0.00 objective mismatch): champion={best_official_score:.2f}", flush=True)
    elif judge_mode == "bundled":
        print(f"[APEX] BUNDLED TRIMMED-MSPROF + SAME-WINDOW PAIRED OFFICIAL A-B MODE ACTIVE (wave_base={wave_start_ref[:8]})", flush=True)

    while True:
        elapsed_min = (time.monotonic() - t_start) / 60.0
        cur_sha = whitelist_sha256(repo)
        verdict = ledger.evaluate_stopping(
            current_sha=cur_sha,
            rounds_done=rounds_done,
            max_rounds=max_rounds,
            elapsed_min=elapsed_min,
            max_minutes=max_minutes,
            submits_used=submits_used,
            max_submits=max_submits,
        )
        if verdict is not None:
            break

        rounds_done += 1
        use_escalated = stagnant >= escalate_after
        chain = ESCALATE_CHAIN if use_escalated else PRIMARY_CHAIN
        card = build_diagnosis_card(
            cur_eval,
            latest_official=ledger.latest("official_receipt"),
            negative_evidence=ledger.negative_evidence(),
        )
        if focus:
            card += f"\nCAMPAIGN_FOCUS: {focus}"
        allow_submit = (not no_official_submit) and (submits_used < max_submits) and (promoted_since_submit > 0)
        print(
            f"\n[APEX] === Round {rounds_done}/{max_rounds} | chain={'ESCALATE' if use_escalated else 'PRIMARY'} "
            f"| stagnant={stagnant} | card={len(card.split())} words ===",
            flush=True,
        )

        try:
            proposal, route = call_llm_with_fallback(
                chain, card, repo, extra_feedback=extra_feedback, allow_official_submit=allow_submit
            )
            print(f"[APEX] Served by model={route['provider']}/{route['model']}", flush=True)
        except Exception as exc:
            stagnant += 1
            extra_feedback = f"Proposal JSON/API error: {exc}"
            ledger.append("negative_evidence", {
                "round": rounds_done,
                "hypothesis": "invalid_llm_proposal",
                "failure_mode": "llm_parse_or_api_error",
                "detail": str(exc)[:240],
                "delta_score": 0.0,
            })
            print(f"[APEX] Proposal error: {exc}", flush=True)
            continue

        action = str(proposal.get("action", "")).strip()
        hyp = str(proposal.get("hypothesis", "unnamed"))[:160]
        print(f"[APEX] Action={action} | Hypothesis={hyp}", flush=True)

        if action == "microlab":
            cpp = str(proposal.get("cpp_source", ""))
            res = microlab_ab(
                cpp,
                label=str(proposal.get("label", f"r{rounds_done}")),
                compare_bytes=proposal.get("compare_bytes"),
            )
            ledger.append("microlab_ab", {"round": rounds_done, "hypothesis": hyp, **res})
            extra_feedback = f"Microlab A-B-A-B result: {json.dumps(res, ensure_ascii=False)[:400]}"
            print(f"[APEX] Microlab ok={res['ok']} old={res['old_us']}us new={res['new_us']}us speedup={res['speedup']}", flush=True)
            continue

        if action == "sweep_host":
            target_cases = [int(c) for c in proposal.get("target_cases", [31, 32, 33])]
            variants = list(proposal.get("variants", []))
            try:
                sw = sweep_host_tiling(repo, target_cases=target_cases, variants=variants)
                ledger.append("host_sweep", {"round": rounds_done, "hypothesis": hyp, **sw})
                extra_feedback = f"Host sweep top-3: {json.dumps(sw['ranked'][:3], ensure_ascii=False)[:400]}"
                print(f"[APEX] Sweep done ({len(variants)} variants): top={sw['ranked'][0]['name'] if sw['ranked'] else 'none'}", flush=True)
            except Exception as exc:
                stagnant += 1
                extra_feedback = f"Host sweep failed: {exc}"
                ledger.append("negative_evidence", {
                    "round": rounds_done,
                    "hypothesis": hyp,
                    "failure_mode": "host_sweep_error",
                    "detail": str(exc)[:240],
                    "delta_score": 0.0,
                })
            continue

        if action == "request_official_submit":
            if no_official_submit or submits_used >= max_submits:
                extra_feedback = "Official submit disabled or submit budget exhausted; continue local optimization."
                stagnant += 1
                continue
            int_res = strict_integrity_check(repo)
            ledger.append("integrity_check", {"round": rounds_done, **int_res})
            if not int_res["passed"]:
                extra_feedback = f"Integrity gate BLOCKED official submit: {int_res}"
                stagnant += 1
                continue
            rec = submit_official(repo, ledger, require_integrity=True)
            submits_used += 1
            promoted_since_submit = 0
            extra_feedback = f"Official receipt: sid={rec['sid']} status={rec['status']} score={rec['score']} vis={rec['vis_avg']} hid={rec['hid_avg']}"
            print(f"[APEX] {extra_feedback}", flush=True)
            continue

        if action != "patch":
            stagnant += 1
            extra_feedback = f"Unsupported action '{action}'. Use patch|microlab|sweep_host|request_official_submit."
            continue

        # Action == patch
        try:
            diff_text = apply_search_replace(repo, proposal.get("edits", []))
        except PatchError as exc:
            stagnant += 1
            extra_feedback = f"Patch rejected: {exc}"
            ledger.append("negative_evidence", {
                "round": rounds_done,
                "hypothesis": hyp,
                "failure_mode": "patch_error",
                "detail": str(exc)[:240],
                "delta_score": 0.0,
            })
            print(f"[APEX] Patch rejected: {exc}", flush=True)
            continue

        if not diff_text.strip():
            stagnant += 1
            extra_feedback = "Patch produced empty diff."
            continue

        audit = audit_repo_kernels(repo)
        if audit.get("hard_blockers"):
            git_rollback(repo)
            stagnant += 1
            msg = "; ".join(audit["hard_blockers"][:4])
            extra_feedback = f"Pre-compile audit BLOCKED patch (rolled back): {msg}"
            ledger.append("negative_evidence", {
                "round": rounds_done,
                "hypothesis": hyp,
                "failure_mode": "static_audit_blocker",
                "detail": msg[:240],
                "delta_score": 0.0,
            })
            print(f"[APEX] Audit blocked: {msg}", flush=True)
            continue

        try:
            cand_eval = eval_local(repo, mode=eval_mode, with_isa=True)
        except Exception as exc:
            # Auto-heal transient 2-hour pod reset mid-run!
            print(f"[APEX] Eval hardware glitch ({str(exc)[:120]}), attempting nb CANN 9.1.0 recovery ...", flush=True)
            ensure_nb_910()
            cand_eval = eval_local(repo, mode=eval_mode, force_build=True, with_isa=True)
        cand_score = float(cand_eval.get("estimated_total_score", 0.0))
        cand_tiny, cand_mid = _regime_averages(cand_eval)
        delta = round(cand_score - best_score, 4)
        ledger.append("local_proxy", {
            "provenance": "local_proxy_2law",
            "source_sha256": cand_eval["source_sha256"],
            "status": cand_eval.get("status"),
            "proxy_score": cand_score,
            "vis_score": cand_eval.get("visible_score"),
            "hid_score": cand_eval.get("hidden_score"),
            "tiny_avg": cand_tiny,
            "mid_avg": cand_mid,
            "delta_score": delta,
            "hypothesis": hyp,
            "round": rounds_done,
        })

        target_cases = [int(c) for c in (proposal.get("target_cases") or []) if isinstance(c, (int, str)) and str(c).isdigit()]
        cand_diff_summary = summarize_candidate_diff(cur_eval, cand_eval)

        if judge_mode == "bundled":
            # === BUNDLED 20-ITER TRIMMED MSPROF + SAME-WINDOW PAIRED OFFICIAL A-B ===
            if cand_eval.get("status") != "Pass":
                git_rollback(repo)
                stagnant += 1
                extra_feedback = f"Patch rolled back (compile_or_runtime_fail): status={cand_eval.get('status')}\n{cand_diff_summary}"
                ledger.append("negative_evidence", {
                    "round": rounds_done, "hypothesis": hyp, "failure_mode": "compile_or_runtime_fail",
                    "delta_score": 0.0, "detail": cand_diff_summary[:260],
                })
                print(f"[APEX] {extra_feedback}", flush=True)
                continue

            probe_ids = sorted(set(target_cases)) if (1 <= len(target_cases) <= 12) else [0, 1, 2, 3, 4, 15, 16, 18, 20, 26, 28, 29, 30, 31, 32, 33, 49]
            probe_csv = ",".join(str(c) for c in probe_ids)
            mp_cand = eval_msprof_physical(repo, only_cases=probe_csv, iters=20)
            sum_drop, max_drop, blk_changed, mp_summary = _msprof_physical_delta(base_phys, mp_cand.get("cases") or {}, probe_ids)
            # Check no targeted case paid extra blk>4 multi-core tax silently
            blk_tax_added = any(
                (mp_cand.get("cases", {}).get(cid, {}).get("blk") or 1) > max(4, base_phys.get(cid, {}).get("blk") or 1)
                for cid in probe_ids
            )
            min_case_drop = min(
                (float(base_phys[cid]["msprof_us"]) - float(mp_cand["cases"][cid]["msprof_us"]))
                for cid in probe_ids
                if cid in base_phys and cid in (mp_cand.get("cases") or {})
                and base_phys[cid].get("msprof_us") is not None and mp_cand["cases"][cid].get("msprof_us") is not None
            ) if probe_ids else 0.0
            print(
                f"[APEX] {mp_summary} (sum_drop={sum_drop:+.3f}us, min_drop={min_case_drop:+.3f}us, blk_tax_added={blk_tax_added})",
                flush=True,
            )

            # Accept into bundle ONLY on clear, noise-free physical 20-iter trimmed msprof speedup (>= 0.06 us)!
            if sum_drop < 0.06 or min_case_drop < -0.04 or blk_tax_added:
                git_rollback(repo)
                stagnant += 1
                reason_tag = "blk_tax_added" if blk_tax_added else "no_physical_msprof_gain"
                extra_feedback = f"Patch rolled back ({reason_tag}, 0 official quota spent): {mp_summary}"
                ledger.append("negative_evidence", {
                    "round": rounds_done, "hypothesis": hyp, "failure_mode": reason_tag,
                    "delta_score": 0.0, "detail": mp_summary[:260],
                })
                print(f"[APEX] {extra_feedback}", flush=True)
                continue

            int_res = strict_integrity_check(repo, sanitizer_cases="0,1,2,3,4,31,32,33")
            ledger.append("integrity_check", {"round": rounds_done, **int_res})
            if not int_res["passed"]:
                git_rollback(repo)
                stagnant += 1
                extra_feedback = f"Patch gained {sum_drop:+.3f}us BUT FAILED strict-integrity (rolled back): {int_res}"
                ledger.append("negative_evidence", {
                    "round": rounds_done, "hypothesis": hyp, "failure_mode": "strict_integrity_fail", "delta_score": 0.0,
                })
                print(f"[APEX] {extra_feedback}", flush=True)
                continue

            commit_id = git_commit_whitelist(repo, f"apex(r{rounds_done}): {hyp[:55]} [msprof {sum_drop:+.3f}us]")
            for cid, pm in (mp_cand.get("cases") or {}).items():
                base_phys[int(cid)] = pm
            for r in cand_eval.get("result", []):
                pm = base_phys.get(int(r["case"]))
                if pm:
                    r["msprof_us"] = pm.get("msprof_us")
                    r["aiv_us"] = pm.get("aiv_us")
                    r["icache_miss_rate"] = pm.get("icm")
            cur_eval = cand_eval
            bundled_drop_us += sum_drop
            bundled_commits += 1
            stagnant = 0
            ledger.append("stepping_stone", {
                "round": rounds_done, "regime": "bundled_msprof", "target_cases": target_cases,
                "metric_value": round(bundled_drop_us, 4), "commit": commit_id,
                "source_sha256": cand_eval["source_sha256"], "hypothesis": hyp, "msprof_summary": mp_summary,
            })
            extra_feedback = (
                f"STAGED INTO BUNDLE commit={commit_id} (round_drop={sum_drop:+.3f}us, total_bundle={bundled_drop_us:+.3f}us, "
                f"50/50 strict-integrity PASS)!\n{mp_summary}"
            )
            print(f"[APEX] {extra_feedback}", flush=True)
            continue

        if judge_mode == "official":
            # === ZERO-DRIFT OFFICIAL-JUDGED MODE ===
            # Step 1: Must pass 50/50 correctness locally (0 official quota wasted!)
            if cand_eval.get("status") != "Pass":
                git_rollback(repo)
                stagnant += 1
                extra_feedback = f"Patch rolled back (compile_or_runtime_fail): status={cand_eval.get('status')}\n{cand_diff_summary}"
                ledger.append("negative_evidence", {
                    "round": rounds_done, "hypothesis": hyp, "failure_mode": "compile_or_runtime_fail",
                    "delta_score": 0.0, "detail": cand_diff_summary[:260],
                })
                print(f"[APEX] {extra_feedback}", flush=True)
                continue

            # Step 2: Pure physical hardware msprof_us pre-filter (exact official w=40/5, it=6, ZERO fake offset!)
            probe_ids = sorted(set(target_cases)) if (1 <= len(target_cases) <= 12) else [0, 1, 2, 3, 4, 15, 16, 18, 20, 26, 28, 29, 30, 31, 32, 33]
            probe_csv = ",".join(str(c) for c in probe_ids)
            mp_cand = eval_msprof_physical(repo, only_cases=probe_csv)
            sum_drop, max_drop, blk_changed, mp_summary = _msprof_physical_delta(base_phys, mp_cand.get("cases") or {}, probe_ids)
            print(f"[APEX] {mp_summary} (sum_drop={sum_drop:+.3f}us, max_drop={max_drop:+.3f}us, blk_changed={blk_changed})", flush=True)

            passes_phys_filter = (sum_drop >= 0.03) or (max_drop >= 0.025) or blk_changed
            if not passes_phys_filter:
                git_rollback(repo)
                stagnant += 1
                extra_feedback = f"Patch rolled back by physical msprof_us filter (0 official quota spent): {mp_summary}"
                ledger.append("negative_evidence", {
                    "round": rounds_done, "hypothesis": hyp, "failure_mode": "no_physical_msprof_gain",
                    "delta_score": 0.0, "detail": mp_summary[:260],
                })
                print(f"[APEX] {extra_feedback}", flush=True)
                continue

            # Step 3: 50/50 Strict Integrity + msSanitizer Gate BEFORE official submit!
            int_res = strict_integrity_check(repo, sanitizer_cases="0,1,2,3,4,31,32,33")
            ledger.append("integrity_check", {"round": rounds_done, **int_res})
            if not int_res["passed"]:
                git_rollback(repo)
                stagnant += 1
                extra_feedback = f"Patch passed msprof filter BUT FAILED strict-integrity (rolled back, 0 official quota spent): {int_res}"
                ledger.append("negative_evidence", {
                    "round": rounds_done, "hypothesis": hyp, "failure_mode": "strict_integrity_fail", "delta_score": 0.0,
                })
                print(f"[APEX] {extra_feedback}", flush=True)
                continue

            # Step 4: OFFICIAL cannjudge.cn IS THE SOLE PROMOTION JUDGE (0.00 drift!)
            if submits_used >= max_submits:
                git_rollback(repo)
                extra_feedback = f"Official submit budget exhausted ({submits_used}/{max_submits}); rolled back unverified candidate."
                print(f"[APEX] {extra_feedback}", flush=True)
                break
            print(f"[APEX] Submitting physical-gain candidate directly to OFFICIAL cannjudge.cn (judge=official) ...", flush=True)
            rec_off = submit_official(repo, ledger, require_integrity=True)
            submits_used += 1
            off_sc = float(rec_off.get("score") or 0.0)
            off_st = rec_off.get("status")
            off_delta = round(off_sc - best_official_score, 4)

            # Confirm with a 2nd official run if physical msprof_us dropped big (>=0.15us) but single-run official jittered slightly below
            eff_off_sc = off_sc
            if off_st == "Pass" and (-0.45 <= off_delta <= 0.0) and sum_drop >= 0.15 and submits_used < max_submits:
                print(f"[APEX] Big physical drop ({sum_drop:+.3f}us) vs slight official jitter ({off_delta:+.2f}); running 2nd official confirmation ...", flush=True)
                rec_off2 = submit_official(repo, ledger, force=True, require_integrity=True)
                submits_used += 1
                if rec_off2.get("status") == "Pass":
                    eff_off_sc = 0.5 * (off_sc + float(rec_off2.get("score") or 0.0))
                    off_delta = round(eff_off_sc - best_official_score, 4)

            if off_st == "Pass" and eff_off_sc > best_official_score + 0.005:
                commit_id = git_commit_whitelist(
                    repo, f"apex(r{rounds_done}): {hyp[:55]} [OFFICIAL={eff_off_sc:.2f}, +{off_delta:.2f}]"
                )
                best_official_score = eff_off_sc
                stagnant = 0
                # Refresh physical msprof baseline on new Official Champion
                for cid, pm in (mp_cand.get("cases") or {}).items():
                    base_phys[int(cid)] = pm
                cur_eval = cand_eval
                ledger.append("stepping_stone", {
                    "round": rounds_done, "regime": "official_verified", "target_cases": target_cases,
                    "metric_value": best_official_score, "commit": commit_id, "sid": rec_off.get("sid"),
                    "source_sha256": cand_eval["source_sha256"], "hypothesis": hyp,
                })
                extra_feedback = (
                    f"OFFICIAL PROMOTED commit={commit_id} sid={rec_off['sid']}! "
                    f"New OFFICIAL champion={best_official_score:.2f} (delta={off_delta:+.2f}, vis={rec_off['vis_avg']}, hid={rec_off['hid_avg']})\n{mp_summary}"
                )
                print(f"[APEX] {extra_feedback}", flush=True)
            else:
                git_rollback(repo)
                stagnant += 1
                extra_feedback = (
                    f"OFFICIAL REJECTED & ROLLED BACK (sid={rec_off['sid']}): status={off_st} "
                    f"official={eff_off_sc:.2f} vs champion={best_official_score:.2f} (official_delta={off_delta:+.2f}, "
                    f"vis={rec_off['vis_avg']}, hid={rec_off['hid_avg']})\n{mp_summary}"
                )
                ledger.append("negative_evidence", {
                    "round": rounds_done, "hypothesis": hyp, "failure_mode": "official_rejected",
                    "delta_score": off_delta, "sid": rec_off.get("sid"), "detail": mp_summary[:240],
                })
                print(f"[APEX] {extra_feedback}", flush=True)
            continue

        # === LEGACY PROXY MODE (only when --no-official-submit or --judge proxy) ===
        t_delta, nt_delta, n_matched = _targeted_case_delta(cur_eval, cand_eval, target_cases) if target_cases else (0.0, delta, 0)
        improved = False
        promo_reason = ""
        real_gain = 0.0
        if cand_eval.get("status") == "Pass":
            if 1 <= n_matched <= 12:
                if t_delta >= 0.04 and nt_delta >= -0.40:
                    try:
                        t_csv = ",".join(str(c) for c in sorted(set(target_cases)))
                        confirm = eval_local(repo, mode="parity", only_cases=t_csv, rounds=5, with_isa=False)
                        ct_delta, _, _ = _targeted_case_delta(cur_eval, confirm, target_cases)
                        if confirm.get("status") == "Pass" and ct_delta >= 0.05:
                            improved = True
                            real_gain = ct_delta
                            promo_reason = f"targeted_5r_confirmed(cases={t_csv}, target_delta={ct_delta:+.3f}pts, full_delta={delta:+.2f})"
                            print(f"[APEX] High-SNR 5-round target confirm PASSED: {promo_reason}", flush=True)
                    except Exception as exc:
                        print(f"[APEX] Target 5-round confirm error: {exc}", flush=True)
            else:
                if delta >= 0.30:
                    improved = True
                    real_gain = delta
                    promo_reason = f"global_clear_gain({delta:+.2f})"
                elif delta >= 0.10:
                    try:
                        recheck = eval_local(repo, mode="parity", with_isa=False)
                        r_delta = float(recheck.get("estimated_total_score", 0.0)) - best_score
                        avg_d = 0.5 * (delta + r_delta)
                        if recheck.get("status") == "Pass" and avg_d >= 0.12:
                            improved = True
                            real_gain = avg_d
                            promo_reason = f"global_2x_confirmed(d1={delta:+.2f}, d2={r_delta:+.2f}, avg={avg_d:+.2f})"
                    except Exception as exc:
                        print(f"[APEX] Global 2x recheck error: {exc}", flush=True)

        if not improved:
            git_rollback(repo)
            stagnant += 1
            mode_tag = "compile_or_runtime_fail" if cand_eval.get("status") != "Pass" else "no_improvement"
            extra_feedback = (
                f"Patch rolled back ({mode_tag}): status={cand_eval.get('status')} "
                f"proxy={cand_score:.2f} vs best={best_score:.2f} (delta={delta:+.2f}, target_delta={t_delta:+.3f})\n{cand_diff_summary}"
            )
            ledger.append("negative_evidence", {
                "round": rounds_done,
                "hypothesis": hyp,
                "failure_mode": mode_tag,
                "delta_score": delta,
                "target_delta": t_delta,
                "detail": cand_diff_summary[:260],
            })
            print(f"[APEX] {extra_feedback}", flush=True)
            continue

        # Candidate improved proxy score! Run strict integrity gate BEFORE promotion!
        int_res = strict_integrity_check(repo, sanitizer_cases="0,1,2,3,4,31,32,33")
        ledger.append("integrity_check", {"round": rounds_done, **int_res})
        if not int_res["passed"]:
            git_rollback(repo)
            stagnant += 1
            extra_feedback = f"Patch improved ({promo_reason}) BUT FAILED strict-integrity (rolled back): {int_res}"
            ledger.append("negative_evidence", {
                "round": rounds_done,
                "hypothesis": hyp,
                "failure_mode": "strict_integrity_fail",
                "delta_score": delta,
            })
            print(f"[APEX] {extra_feedback}", flush=True)
            continue

        commit_id = git_commit_whitelist(repo, f"apex(r{rounds_done}): {hyp[:60]} [{promo_reason}]")
        # Refresh three-track msprof/floor/eff% telemetry on new champion
        try:
            cur_eval = eval_local(repo, mode="three-track", with_isa=True)
            best_score = float(cur_eval.get("estimated_total_score", cand_score))
        except Exception:
            cur_eval = cand_eval
            best_score = cand_score
        stagnant = 0
        promoted_since_submit += 1
        gain_since_submit += max(0.0, real_gain)
        ledger.append("stepping_stone", {
            "round": rounds_done,
            "regime": "targeted" if target_cases else "overall",
            "target_cases": target_cases,
            "metric_value": best_score,
            "tiny_avg": cand_tiny,
            "mid_avg": cand_mid,
            "commit": commit_id,
            "source_sha256": cand_eval["source_sha256"],
            "hypothesis": hyp,
            "promo_reason": promo_reason,
        })
        extra_feedback = (
            f"PROMOTED commit={commit_id} ({promo_reason})! New best proxy={best_score:.2f}, "
            f"strict-integrity 50/50 PASS.\n{cand_diff_summary}"
        )
        print(f"[APEX] {extra_feedback}", flush=True)

        # Controller-driven milestone official verification (every >= +0.50 pts verified gain)
        if (not no_official_submit) and submits_used < max_submits and gain_since_submit >= 0.50:
            try:
                print(f"[APEX] Milestone gain (+{gain_since_submit:.2f} pts) reached -> auto-submitting to cannjudge.cn ...", flush=True)
                rec_m = submit_official(repo, ledger, require_integrity=True)
                submits_used += 1
                promoted_since_submit = 0
                gain_since_submit = 0.0
                drift_m = round(best_score - float(rec_m.get("score") or 0.0), 2)
                off_msg = (
                    f"OFFICIAL MILESTONE: sid={rec_m['sid']} status={rec_m['status']} "
                    f"official={rec_m['score']} vis={rec_m['vis_avg']} hid={rec_m['hid_avg']} (local_drift={drift_m:+.2f})"
                )
                extra_feedback += "\n" + off_msg
                print(f"[APEX] {off_msg}", flush=True)
            except Exception as exc:
                print(f"[APEX] Milestone official submit error: {exc}", flush=True)

    # End-of-wave Same-Window 2-Lane Paired Official A-B verification in bundled mode!
    paired_ab_report = None
    if judge_mode == "bundled" and (not no_official_submit) and bundled_commits > 0 and submits_used + 2 <= max_submits:
        try:
            print(
                f"\n[APEX] Running SAME-WINDOW 2-LANE PAIRED OFFICIAL A-B ({wave_start_ref[:8]} vs HEAD, "
                f"{bundled_commits} staged wins, total_msprof_drop={bundled_drop_us:+.3f}us) ...",
                flush=True,
            )
            base_files, base_sha = collect_git_ref_files(repo, wave_start_ref)
            cand_files = collect_whitelist_files(repo)
            cand_sha = whitelist_sha256(repo)
            paired_ab_report = submit_official_paired_ab(
                base_files, base_sha, cand_files, cand_sha, ledger, lane_a="agy", lane_b="pi"
            )
            submits_used += 2
            print(
                f"[APEX] PAIRED OFFICIAL A-B RESULT: base={paired_ab_report['base']['score']:.2f} "
                f"vs cand={paired_ab_report['cand']['score']:.2f} | "
                f"PAIRED_DELTA={paired_ab_report['paired_score_delta']:+.2f} "
                f"(vis={paired_ab_report['paired_vis_delta']:+.2f}, hid={paired_ab_report['paired_hid_delta']:+.2f}) "
                f"both_pass={paired_ab_report['both_pass']}",
                flush=True,
            )
            if not paired_ab_report["both_pass"] or paired_ab_report["paired_score_delta"] < -0.50:
                print(f"[APEX] WARNING: Paired Official A-B rejected bundle! Resetting to {wave_start_ref[:8]} ...", flush=True)
                subprocess.run(["git", "-C", str(repo), "reset", "--hard", wave_start_ref], check=True)
        except Exception as exc:
            print(f"[APEX] Paired Official A-B error: {exc}", flush=True)

    # End-of-loop champion official check if promoted improvements haven't been submitted yet
    if judge_mode != "bundled" and (not no_official_submit) and submits_used < max_submits and promoted_since_submit > 0:
        try:
            print("[APEX] Submitting end-of-wave promoted champion to cannjudge.cn ...", flush=True)
            rec_e = submit_official(repo, ledger, require_integrity=True)
            submits_used += 1
            print(
                f"[APEX] OFFICIAL WAVE CHAMPION: sid={rec_e['sid']} status={rec_e['status']} "
                f"official={rec_e['score']} vis={rec_e['vis_avg']} hid={rec_e['hid_avg']}",
                flush=True,
            )
        except Exception as exc:
            print(f"[APEX] End-of-wave official submit error: {exc}", flush=True)

    if verdict is None:
        verdict = StoppingVerdict(STOP_INCOMPLETE, "Loop exited without terminal verdict.", {})
    print(f"\n[APEX] === STOPPED: {verdict.state} ===\n  Reason: {verdict.reason}", flush=True)
    return {
        "verdict": verdict.to_dict(),
        "rounds_done": rounds_done,
        "best_proxy_score": best_score,
        "bundled_commits": bundled_commits,
        "bundled_msprof_drop_us": round(bundled_drop_us, 4),
        "paired_official_ab": paired_ab_report,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "source_sha256": whitelist_sha256(repo),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="apex", description="Ascend Apex — Deterministic 910B4 (CANN 9.1.0) Optimization Engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="Show ledger provenance, best proxy, latest official receipt, and nb readiness")
    p_st.add_argument("--repo", default=".")
    p_st.add_argument("--check-nb", action="store_true")

    p_dg = sub.add_parser("diagnose", help="Print <300-token white-box Diagnosis Card from latest eval (or run one)")
    p_dg.add_argument("--repo", default=".")
    p_dg.add_argument("--mode", default="three-track", choices=("parity", "three-track"))

    p_ev = sub.add_parser("eval", help="Run local CANN 9.1.0 50-case evaluation + 9.2.1 ISA diagnostics")
    p_ev.add_argument("--repo", default=".")
    p_ev.add_argument("--mode", default="three-track", choices=("parity", "three-track"))
    p_ev.add_argument("--only", default=None)
    p_ev.add_argument("--force-build", action="store_true")
    p_ev.add_argument("--rebuild-runner", action="store_true")

    p_in = sub.add_parser("integrity", help="Run 50-case --strict-integrity (poison+guard+bijective) + msSanitizer")
    p_in.add_argument("--repo", default=".")
    p_in.add_argument("--sanitizer-cases", default="0,1,2,3,4,31,32,33")

    p_ml = sub.add_parser("microlab", help="Run 9s standalone bisheng same-process A-B-A-B microbenchmark")
    p_ml.add_argument("--file", required=True)
    p_ml.add_argument("--label", default="ab_probe")
    p_ml.add_argument("--compare-bytes", type=int, default=None)

    p_sw = sub.add_parser("sweep", help="Run 2.25s optiling_compat host sweep on specified >4KB cases")
    p_sw.add_argument("--repo", default=".")
    p_sw.add_argument("--cases", required=True, help="Comma-separated case IDs, e.g. 31,32,33")
    p_sw.add_argument("--variants-json", required=True)

    p_sb = sub.add_parser("submit", help="Integrity-gated official cannjudge.cn 3-lane submission")
    p_sb.add_argument("--repo", default=".")
    p_sb.add_argument("--lane", default="auto")
    p_sb.add_argument("--force", action="store_true")

    p_ab = sub.add_parser("ab-official", help="Same-window paired Official A-B verification on two lanes (cancels cluster drift!)")
    p_ab.add_argument("--repo", default=".")
    p_ab.add_argument("--base-ref", default="HEAD~1", help="Git ref for baseline A (default: HEAD~1)")
    p_ab.add_argument("--lane-a", default="agy")
    p_ab.add_argument("--lane-b", default="pi")

    p_rn = sub.add_parser("run", help="Run zero-bash deterministic autonomous optimization loop")
    p_rn.add_argument("--repo", default=".")
    p_rn.add_argument("--max-rounds", type=int, default=10)
    p_rn.add_argument("--max-minutes", type=float, default=90.0)
    p_rn.add_argument("--max-submits", type=int, default=12)
    p_rn.add_argument("--no-official-submit", action="store_true")
    p_rn.add_argument("--eval-mode", default="parity", choices=("parity", "three-track"))
    p_rn.add_argument("--judge", default="bundled", choices=("bundled", "official", "proxy"),
                      help="bundled (default): 20-iter trimmed msprof bundle + same-window 2-lane paired official A-B; official: per-round official; proxy: local only")
    p_rn.add_argument("--focus", default="", help="Optional campaign focus directive injected into diagnosis card")

    p_bw = sub.add_parser("bwrap-check", help="Verify OS-level bwrap --unshare-pid isolation")
    p_bw.add_argument("--repo", default=".")

    args = ap.parse_args(argv)

    if args.cmd == "bwrap-check":
        repo = Path(args.repo).resolve()
        import subprocess
        cmd = bwrap_cmd(["bash", "-c", "echo PID_COUNT=$(ls /proc | grep -c '^[0-9]'); ls /mnt/c 2>&1 || true"], repo)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        print(proc.stdout.strip())
        return proc.returncode

    if args.cmd == "microlab":
        cpp = Path(args.file).read_text(encoding="utf-8")
        res = microlab_ab(cpp, label=args.label, compare_bytes=args.compare_bytes)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["ok"] else 1

    repo = Path(args.repo).resolve()
    ledger = ApexLedger(repo)

    if args.cmd == "status":
        sha = whitelist_sha256(repo)
        out = {
            "repo": str(repo),
            "source_sha256": sha,
            "integrity_verified_for_head": ledger.is_integrity_verified(sha),
            "best_local_proxy": ledger.best_local_proxy(),
            "latest_official_receipt": ledger.latest("official_receipt"),
            "negative_evidence_count": len(ledger.load_all("negative_evidence")),
        }
        if args.check_nb:
            out["nb"] = ensure_nb_910()
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "eval":
        ensure_nb_910()
        res = eval_local(
            repo,
            mode=args.mode,
            only_cases=args.only,
            force_build=args.force_build,
            rebuild_runner=args.rebuild_runner,
            with_isa=True,
        )
        tiny_avg, mid_avg = _regime_averages(res)
        ledger.append("local_proxy", {
            "provenance": "local_proxy_2law",
            "source_sha256": res["source_sha256"],
            "status": res.get("status"),
            "proxy_score": res.get("estimated_total_score", 0.0),
            "vis_score": res.get("visible_score"),
            "hid_score": res.get("hidden_score"),
            "tiny_avg": tiny_avg,
            "mid_avg": mid_avg,
        })
        print(build_diagnosis_card(res, latest_official=ledger.latest("official_receipt"), negative_evidence=ledger.negative_evidence()))
        return 0 if res.get("status") == "Pass" else 1

    if args.cmd == "diagnose":
        ensure_nb_910()
        res = eval_local(repo, mode=args.mode, with_isa=True)
        print(build_diagnosis_card(res, latest_official=ledger.latest("official_receipt"), negative_evidence=ledger.negative_evidence()))
        return 0

    if args.cmd == "integrity":
        ensure_nb_910()
        res = strict_integrity_check(repo, sanitizer_cases=args.sanitizer_cases)
        ledger.append("integrity_check", res)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["passed"] else 1

    if args.cmd == "sweep":
        ensure_nb_910()
        cases = [int(x.strip()) for x in args.cases.split(",") if x.strip()]
        variants = json.loads(Path(args.variants_json).read_text(encoding="utf-8"))
        res = sweep_host_tiling(repo, target_cases=cases, variants=variants)
        ledger.append("host_sweep", res)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "submit":
        res = submit_official(repo, ledger, lane=args.lane, force=args.force, require_integrity=True)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "ab-official":
        cand_sha = whitelist_sha256(repo)
        if not ledger.is_integrity_verified(cand_sha):
            raise RuntimeError(f"Refusing paired official A-B: strict-integrity NOT verified for HEAD={cand_sha[:12]}. Run `apex integrity` first.")
        base_files, base_sha = collect_git_ref_files(repo, args.base_ref)
        cand_files = collect_whitelist_files(repo)
        res = submit_official_paired_ab(
            base_files, base_sha, cand_files, cand_sha, ledger,
            lane_a=args.lane_a, lane_b=args.lane_b,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["both_pass"] else 1

    if args.cmd == "run":
        res = run_autonomous_loop(
            repo,
            max_rounds=args.max_rounds,
            max_minutes=args.max_minutes,
            max_submits=args.max_submits,
            no_official_submit=args.no_official_submit,
            eval_mode=args.eval_mode,
            judge_mode=args.judge,
            focus=args.focus,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
