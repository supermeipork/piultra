"""Core hardware, sandbox, patch, audit, evaluation, sweep, and micro-lab primitives."""

from __future__ import annotations

import difflib
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

from . import DTYPE_BYTES, WHITELIST_7

FIFTYEVAL_LOCAL = Path("/home/jack/fiftyevaluation")
FIFTYEVAL_REMOTE = "/opt/atomgit/fiftyevaluation"
RAG_SRC = Path("/home/jack/ascend-operator-rag/src")
CANNSUBMIT_ROOT = Path("/home/jack/cannsubmit-mcp")
SSH_HOST = os.environ.get("APEX_SSH_HOST", "nb")
NPU_FLOCK = "/tmp/ascend_npu0.lock"


class PatchError(ValueError):
    """Raised when a patch violates the 7-file whitelist or SEARCH/REPLACE contract."""


class HardwareError(RuntimeError):
    """Raised when remote 910B4 execution or CANN 9.1.0 bootstrap fails."""


def assert_whitelisted_path(repo: Path, rel_path: str) -> Path:
    """Strictly verify rel_path resolves inside repo and belongs to the 7 official files."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise PatchError("Empty path in edit.")
    norm = rel_path.strip().replace("\\", "/").lstrip("./")
    if norm not in WHITELIST_7:
        raise PatchError(f"Path '{rel_path}' is NOT in the 7-file official whitelist.")
    repo_root = repo.resolve()
    target = (repo_root / norm).resolve()
    try:
        actual_rel = target.relative_to(repo_root).as_posix()
    except ValueError as exc:
        raise PatchError(f"Path escape detected for '{rel_path}'.") from exc
    if actual_rel != norm:
        raise PatchError(f"Symlink/canonicalization mismatch: '{rel_path}' -> '{actual_rel}'.")
    if not target.is_file():
        raise PatchError(f"Whitelisted file missing in repo: {target}")
    return target


def whitelist_sha256(repo: Path) -> str:
    """Deterministic SHA-256 over the exact 7 whitelisted files."""
    h = hashlib.sha256()
    repo_root = repo.resolve()
    for rel in WHITELIST_7:
        p = repo_root / rel
        h.update(rel.encode("utf-8") + b"\0")
        if p.is_file():
            h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def collect_whitelist_files(repo: Path) -> list[dict[str, str]]:
    """Collect the 7 whitelisted files as [{path, content}] for official submission."""
    repo_root = repo.resolve()
    out: list[dict[str, str]] = []
    for rel in WHITELIST_7:
        p = assert_whitelisted_path(repo_root, rel)
        out.append({"path": rel, "content": p.read_text(encoding="utf-8")})
    return out


def apply_search_replace(repo: Path, edits: list[dict[str, Any]]) -> str:
    """Atomically validate & apply SEARCH/REPLACE edits strictly inside WHITELIST_7."""
    if not edits or not isinstance(edits, list):
        raise PatchError("No edits supplied.")
    repo_root = repo.resolve()
    staged: dict[Path, tuple[str, str, str]] = {}

    for idx, edit in enumerate(edits):
        if not isinstance(edit, dict):
            raise PatchError(f"Edit #{idx} must be an object.")
        rel = str(edit.get("path", ""))
        search = edit.get("search")
        replace = edit.get("replace")
        if not isinstance(search, str) or not search:
            raise PatchError(f"Edit #{idx} ({rel}) missing non-empty 'search'.")
        if not isinstance(replace, str):
            raise PatchError(f"Edit #{idx} ({rel}) missing string 'replace'.")
        allow_multi = bool(edit.get("allow_multi", False))

        target = assert_whitelisted_path(repo_root, rel)
        if target not in staged:
            orig = target.read_text(encoding="utf-8")
            staged[target] = (rel, orig, orig)
        rel_key, orig_text, cur_text = staged[target]
        count = cur_text.count(search)
        if count == 0:
            raise PatchError(f"Edit #{idx} ({rel}): search block not found.")
        if count > 1 and not allow_multi:
            raise PatchError(f"Edit #{idx} ({rel}): search block matched {count} times (ambiguous).")
        new_text = cur_text.replace(search, replace) if allow_multi else cur_text.replace(search, replace, 1)
        staged[target] = (rel_key, orig_text, new_text)

    diffs: list[str] = []
    for target, (rel_key, orig_text, new_text) in staged.items():
        if orig_text == new_text:
            continue
        target.write_text(new_text, encoding="utf-8")
        diff_lines = difflib.unified_diff(
            orig_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{rel_key}",
            tofile=f"b/{rel_key}",
            n=2,
        )
        diffs.append("".join(diff_lines))
    return "".join(diffs)


def git_rollback(repo: Path) -> None:
    """Restore ONLY the 7 whitelisted files via git checkout --."""
    subprocess.run(
        ["git", "-C", str(repo), "checkout", "--", *WHITELIST_7],
        check=True,
        capture_output=True,
        text=True,
    )


def dirty_whitelist_files(repo: Path) -> list[str]:
    """Return any of the 7 whitelisted files that currently have uncommitted modifications."""
    proc = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--", *WHITELIST_7],
        check=True,
        capture_output=True,
        text=True,
    )
    out: list[str] = []
    for ln in proc.stdout.splitlines():
        if ln.strip():
            out.append(ln[3:].strip())
    return out


def git_commit_whitelist(repo: Path, message: str) -> str:
    """Stage and commit ONLY the 7 whitelisted files, returning short commit hash."""
    subprocess.run(["git", "-C", str(repo), "add", *WHITELIST_7], check=True, capture_output=True, text=True)
    proc = subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", message],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 and "nothing to commit" not in (proc.stdout + proc.stderr):
        raise RuntimeError(f"git commit failed: {proc.stderr or proc.stdout}")
    rev = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return rev.stdout.strip()


def bwrap_cmd(cmd: list[str], repo: Path) -> list[str]:
    """Wrap command in OS-level /usr/bin/bwrap --unshare-pid mount namespace (ZERO /mnt/c)."""
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return cmd
    repo_abs = str(repo.resolve())
    home = Path.home()
    args = [
        bwrap,
        "--unshare-pid",
        "--die-with-parent",
        "--new-session",
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/bin", "/bin",
        "--ro-bind", "/sbin", "/sbin",
        "--ro-bind", "/lib", "/lib",
        "--ro-bind", "/etc", "/etc",
    ]
    if Path("/lib64").exists():
        args.extend(["--ro-bind", "/lib64", "/lib64"])
    for ro_sub in (".ssh", ".local"):
        p = home / ro_sub
        if p.exists():
            args.extend(["--ro-bind", str(p), str(p)])
    args.extend(["--bind", repo_abs, repo_abs, "--chdir", repo_abs, "--"])
    args.extend(cmd)
    return args


def ssh_run(
    remote_cmd: str,
    *,
    stdin_bytes: bytes | None = None,
    timeout: int = 300,
    host: str = SSH_HOST,
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    """Execute a command on remote Ascend 910B4 (nb) cleanly with BatchMode."""
    cmd = [
        "ssh",
        "-o", "ConnectTimeout=15",
        "-o", "BatchMode=yes",
        "-o", "ServerAliveInterval=20",
        "-o", "ServerAliveCountMax=3",
        host,
        remote_cmd,
    ]
    proc = subprocess.run(cmd, input=stdin_bytes, capture_output=True, timeout=timeout)
    if check and proc.returncode != 0:
        err = (proc.stderr or proc.stdout).decode("utf-8", errors="replace")[-1200:]
        raise HardwareError(f"SSH command failed (rc={proc.returncode}): {err}")
    return proc


def _pack_paths_tar(base: Path, rel_paths: list[str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in rel_paths:
            p = base / rel
            if p.exists():
                tf.add(p, arcname=rel)
    return buf.getvalue()


def ensure_nb_910(timeout: int = 360, wait_reconnect_s: int = 120) -> dict[str, Any]:
    """Ensure remote nb has synced fiftyevaluation harness + live CANN 9.1.0 toolkit.

    Automatically waits through transient 2-hour pod reboot / Cloudflare Tunnel reconnects (rc=255).
    """
    t0 = time.monotonic()
    # Wait for SSH tunnel readiness on transient pod restarts
    deadline = t0 + max(0, wait_reconnect_s)
    last_err = ""
    while True:
        probe = ssh_run("echo APEX_SSH_OK", timeout=15, check=False)
        if probe.returncode == 0 and b"APEX_SSH_OK" in probe.stdout:
            break
        last_err = (probe.stderr or probe.stdout).decode("utf-8", errors="replace").strip()[-240:]
        if time.monotonic() >= deadline:
            raise HardwareError(f"nb SSH unreachable after {wait_reconnect_s}s: {last_err or 'rc=' + str(probe.returncode)}")
        time.sleep(5)

    sync_items = [
        "tools/ensure_cann910.sh",
        "harness/judge_npu.py",
        "harness/local_observer.c",
        "runner/npu_runner.cpp",
        "runner/CMakeLists.txt",
        "data",
    ]
    tar_bytes = _pack_paths_tar(FIFTYEVAL_LOCAL, sync_items)
    remote_bootstrap = (
        f"set -euo pipefail; mkdir -p {FIFTYEVAL_REMOTE}/code; "
        f"tar -xzf - -C {FIFTYEVAL_REMOTE}; "
        f"chmod +x {FIFTYEVAL_REMOTE}/tools/ensure_cann910.sh; "
        f"flock {NPU_FLOCK} bash {FIFTYEVAL_REMOTE}/tools/ensure_cann910.sh"
    )
    proc = ssh_run(remote_bootstrap, stdin_bytes=tar_bytes, timeout=timeout, check=True)
    out = proc.stdout.decode("utf-8", errors="replace")
    bisheng = ""
    for line in out.splitlines():
        if line.startswith("BISHENG="):
            bisheng = line.split("=", 1)[1].strip()
    return {
        "ready": "CANN910_READY rc=0" in out,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "bisheng": bisheng,
        "cold_reinstalled": "[CANN910] Installing" in out,
    }


def sync_7_files_to_nb(repo: Path) -> str:
    """Tar-stream ONLY the 7 whitelisted files to nb:/opt/atomgit/fiftyevaluation/code/."""
    repo_root = repo.resolve()
    for rel in WHITELIST_7:
        assert_whitelisted_path(repo_root, rel)
    sha = whitelist_sha256(repo_root)
    tar_bytes = _pack_paths_tar(repo_root, list(WHITELIST_7))
    # Also ensure build scaffolding exists on fresh pod
    scaffold = [p for p in ("CMakeLists.txt", "build.sh", "op_host/CMakeLists.txt", "op_kernel/CMakeLists.txt") if (repo_root / p).is_file()]
    if scaffold:
        tar_bytes = _pack_paths_tar(repo_root, scaffold + list(WHITELIST_7))
    ssh_run(
        f"set -euo pipefail; mkdir -p {FIFTYEVAL_REMOTE}/code && tar -xzf - -C {FIFTYEVAL_REMOTE}/code",
        stdin_bytes=tar_bytes,
        timeout=60,
        check=True,
    )
    return sha


def audit_repo_kernels(repo: Path) -> dict[str, Any]:
    """Run static AST/regex pre-compile audit via ascend_rag before wasting 30s compiling."""
    if str(RAG_SRC) not in sys.path and RAG_SRC.is_dir():
        sys.path.insert(0, str(RAG_SRC))
    try:
        from ascend_rag.ast_auditor import audit_ascendc_kernel  # type: ignore
    except Exception as exc:
        return {"available": False, "hard_blockers": [], "warnings": [f"auditor unavailable: {exc}"]}

    hard_blockers: list[str] = []
    warnings: list[str] = []
    for rel in ("op_kernel/confusion_transpose_d.cpp", "op_kernel/confusion_transpose_d.h"):
        p = repo / rel
        if not p.is_file():
            continue
        res = audit_ascendc_kernel(str(p), soc="Ascend910B4")
        for f in res.get("findings", []):
            sev = str(f.get("severity", "")).lower()
            msg = f"{rel}:{f.get('line', '?')} [{f.get('rule', '')}] {f.get('message', '')}"
            if sev in ("critical", "error"):
                hard_blockers.append(msg)
            else:
                warnings.append(msg)
    return {"available": True, "hard_blockers": hard_blockers, "warnings": warnings[:12]}


def inspect_remote_isa(remote_obj_glob: str | None = None) -> dict[str, Any]:
    """Run real DaVinci C220 ISA disassembly via CANN 9.2.1 llvm-objdump (diagnostic only!)."""
    if str(RAG_SRC) not in sys.path and RAG_SRC.is_dir():
        sys.path.insert(0, str(RAG_SRC))
    try:
        from ascend_rag.silicon_engines import inspect_kernel_isa  # type: ignore
    except Exception as exc:
        return {"available": False, "error": str(exc)}

    find_cmd = (
        f"find {FIFTYEVAL_REMOTE}/code/build -name '*ConfusionTransposeD*.o' "
        f"-o -name '*confusion_transpose_d*.o' 2>/dev/null | head -n 1"
    )
    target = remote_obj_glob
    if not target:
        proc = ssh_run(find_cmd, timeout=20, check=False)
        target = proc.stdout.decode("utf-8", errors="replace").strip()
    if not target:
        return {"available": False, "error": "no compiled kernel .o found on nb"}
    try:
        res = inspect_kernel_isa(target, remote_host=SSH_HOST)
        return {"available": True, "object_path": target, **res}
    except Exception as exc:
        return {"available": False, "object_path": target, "error": str(exc)}


def collect_git_ref_files(repo: Path, git_ref: str) -> tuple[list[dict[str, str]], str]:
    """Read the exact 7 whitelisted files from a git ref (e.g. HEAD~1) and return (files, sha256)."""
    out: list[dict[str, str]] = []
    h = hashlib.sha256()
    for rel in WHITELIST_7:
        proc = subprocess.run(
            ["git", "-C", str(repo), "show", f"{git_ref}:{rel}"],
            check=True,
            capture_output=True,
        )
        raw = proc.stdout
        h.update(rel.encode("utf-8") + b"\0" + raw + b"\0")
        out.append({"path": rel, "content": raw.decode("utf-8")})
    return out, h.hexdigest()


def eval_msprof_physical(
    repo: Path,
    *,
    only_cases: str | None = None,
    iters: int = 20,
    force_build: bool = False,
    timeout: int = 360,
) -> dict[str, Any]:
    """Pure physical hardware measurement on nb: exact official msprof protocol (w=40/5, trimmed it=20, offset=0.0).

    NEVER computes or returns a fake local 'score' — ONLY raw STARS hardware msprof_us, aiv_us, blk, icm!
    """
    sha = sync_7_files_to_nb(repo)
    sha_file = f"{FIFTYEVAL_REMOTE}/.last_built_sha"
    out_remote = "/tmp/apex_msprof_out.json"
    only_flag = f"--only {shlex.quote(only_cases)}" if only_cases else ""
    remote_script = f"""
set -euo pipefail
source /opt/atomgit/ascend/env_910.sh
cd {FIFTYEVAL_REMOTE}
NEED_BUILD={1 if force_build else 0}
if [ ! -f {sha_file} ] || [ "$(cat {sha_file} 2>/dev/null || true)" != "{sha}" ]; then
  NEED_BUILD=1
fi
if [ ! -f {FIFTYEVAL_REMOTE}/runner/build/npu_runner ]; then
  NEED_BUILD=1
fi
BUILD_FLAG=""
if [ "$NEED_BUILD" = "1" ]; then
  BUILD_FLAG="--build"
fi
flock {NPU_FLOCK} python3 harness/judge_npu.py \\
  --msprof --profile-mode warm --iters {int(iters)} --plat-offset 0.0 \\
  $BUILD_FLAG {only_flag} \\
  --no-files-content \\
  --out-json {out_remote} >/tmp/apex_msprof.log 2>&1 || true
if [ -f {out_remote} ]; then
  if grep -q '"status": "Pass"' {out_remote} || [ "$NEED_BUILD" = "1" ]; then
    echo "{sha}" > {sha_file}
  fi
  cat {out_remote}
else
  echo '{{"status":"Runtime Error","error":"msprof judge produced no JSON"}}'
fi
"""
    proc = ssh_run(remote_script, timeout=timeout, check=False)
    raw = proc.stdout.decode("utf-8", errors="replace").strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        log_tail = ssh_run("tail -n 30 /tmp/apex_msprof.log 2>/dev/null || true", timeout=15, check=False)
        raise HardwareError(
            f"Invalid JSON from msprof judge (rc={proc.returncode}): "
            f"{log_tail.stdout.decode('utf-8', errors='replace')[-1000:]}"
        )
    cases_phys: dict[int, dict[str, Any]] = {}
    for r in data.get("result", []):
        cases_phys[int(r["case"])] = {
            "case": int(r["case"]),
            "status": r.get("testcase_status"),
            "msprof_us": r.get("msprof_us"),
            "aiv_us": r.get("aiv_us"),
            "blk": r.get("block_num"),
            "icm": r.get("icache_miss_rate"),
            "dtype": r.get("dtype"),
            "shape": r.get("shape"),
            "perm": r.get("perm"),
            "elements": r.get("elements"),
        }
    return {
        "provenance": "local_physical_msprof_only",
        "is_official": False,
        "source_sha256": sha,
        "status": data.get("status", "Runtime Error"),
        "pass_count": data.get("pass_count", 0),
        "total_count": data.get("total_count", len(cases_phys)),
        "cases": cases_phys,
        "compile_log": data.get("compile_log", ""),
    }


def eval_local(
    repo: Path,
    *,
    mode: str = "three-track",
    only_cases: str | None = None,
    rounds: int | None = None,
    force_build: bool = False,
    rebuild_runner: bool = False,
    with_isa: bool = True,
    timeout: int = 360,
) -> dict[str, Any]:
    """Run local 910B4 CANN 9.1.0 evaluation under single-NPU flock with SHA build caching."""
    sha = sync_7_files_to_nb(repo)
    sha_file = f"{FIFTYEVAL_REMOTE}/.last_built_sha"
    out_remote = "/tmp/apex_eval_out.json"
    only_flag = f"--only {shlex.quote(only_cases)}" if only_cases else ""
    rounds_flag = f"--rounds {int(rounds)}" if rounds else ""
    rb_flag = "--rebuild-runner" if rebuild_runner else ""
    remote_script = f"""
set -euo pipefail
source /opt/atomgit/ascend/env_910.sh
cd {FIFTYEVAL_REMOTE}
NEED_BUILD={1 if force_build else 0}
if [ ! -f {sha_file} ] || [ "$(cat {sha_file} 2>/dev/null || true)" != "{sha}" ]; then
  NEED_BUILD=1
fi
if [ ! -f {FIFTYEVAL_REMOTE}/runner/build/npu_runner ]; then
  NEED_BUILD=1
fi
BUILD_FLAG=""
if [ "$NEED_BUILD" = "1" ]; then
  BUILD_FLAG="--build"
fi
flock {NPU_FLOCK} python3 harness/judge_npu.py \\
  --profile-mode {shlex.quote(mode)} \\
  $BUILD_FLAG {rb_flag} {only_flag} {rounds_flag} \\
  --no-files-content \\
  --out-json {out_remote} >/tmp/apex_eval.log 2>&1 || true
if [ -f {out_remote} ]; then
  if grep -q '"status": "Pass"' {out_remote} || [ "$NEED_BUILD" = "1" ]; then
    echo "{sha}" > {sha_file}
  fi
  cat {out_remote}
else
  echo '{{"provenance":"local_proxy_2law","is_official":false,"status":"Runtime Error","score":0,"error":"judge produced no JSON"}}'
fi
"""
    proc = ssh_run(remote_script, timeout=timeout, check=False)
    raw = proc.stdout.decode("utf-8", errors="replace").strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        log_tail = ssh_run("tail -n 40 /tmp/apex_eval.log 2>/dev/null || true", timeout=15, check=False)
        raise HardwareError(
            f"Invalid JSON from judge_npu.py (rc={proc.returncode}): "
            f"{log_tail.stdout.decode('utf-8', errors='replace')[-1000:]}"
        )
    data["provenance"] = "local_proxy_2law"
    data["is_official"] = False
    data["official_submission_id"] = None
    data["source_sha256"] = sha
    if with_isa and data.get("status") == "Pass":
        data["isa_diagnostics"] = inspect_remote_isa()
    return data


def strict_integrity_check(
    repo: Path,
    *,
    sanitizer_cases: str = "0,1,2,3,4,31,32,33",
    enable_synccheck: bool = False,
    timeout: int = 360,
) -> dict[str, Any]:
    """Run 50-case --strict-integrity (0xA5 poison + 8KiB 0x5A guard + bijective ID) + msSanitizer."""
    sha = sync_7_files_to_nb(repo)
    out_int = "/tmp/apex_integrity.json"
    remote_int = f"""
set -euo pipefail
source /opt/atomgit/ascend/env_910.sh
cd {FIFTYEVAL_REMOTE}
BUILD_FLAG=""
if [ ! -f {FIFTYEVAL_REMOTE}/.last_built_sha ] || [ "$(cat {FIFTYEVAL_REMOTE}/.last_built_sha 2>/dev/null || true)" != "{sha}" ]; then
  BUILD_FLAG="--build"
fi
flock {NPU_FLOCK} python3 harness/judge_npu.py \\
  --strict-integrity --rebuild-runner $BUILD_FLAG --no-files-content --out-json {out_int} >/tmp/apex_int.log 2>&1 || true
if [ -f {out_int} ]; then
  echo "{sha}" > {FIFTYEVAL_REMOTE}/.last_built_sha
  cat {out_int}
else
  tail -n 30 /tmp/apex_int.log >&2
  exit 1
fi
"""
    proc = ssh_run(remote_int, timeout=timeout, check=True)
    int_data = json.loads(proc.stdout.decode("utf-8", errors="replace"))

    # Run mssanitizer -t memcheck on representative cases (honestly report synccheck status!)
    san_report: dict[str, Any] = {
        "cases": sanitizer_cases,
        "memcheck_ran": False,
        "memcheck_errors": -1,
        "synccheck_mode": "enabled_cce_flag" if enable_synccheck else "disabled_needs_cce_flag",
        "warnings": [],
    }
    if sanitizer_cases:
        san_cmd = f"""
set -euo pipefail
source /opt/atomgit/ascend/env_910.sh
cd {FIFTYEVAL_REMOTE}
flock {NPU_FLOCK} bash -c '
  export ASCEND_CUSTOM_OPP_PATH="{FIFTYEVAL_REMOTE}/code/build/packages/vendors/customize"
  export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$LD_LIBRARY_PATH"
  python3 -c "
import json, os, sys
sys.path.insert(0, \\"harness\\")
import judge_npu as j
cases = json.load(open(\\"data/cases50.json\\"))
j.ensure_cases(\\"cases\\", 42)
sel = [c for c in cases if str(c[\\"case\\"]) in set(\\"{sanitizer_cases}\\".split(\\",\\"))]
with open(\\"/tmp/apex_san_manifest.tsv\\", \\"w\\") as f:
    for c in sel:
        cdir = os.path.abspath(os.path.join(\\"cases\\", str(c[\\"case\\"])))
        os.makedirs(os.path.join(cdir, \\"output\\"), exist_ok=True)
        nbytes = c[\\"elements\\"] * j.DTYPE_BYTES[c[\\"dtype\\"]]
        row = [str(c[\\"case\\"]), cdir, c[\\"dtype\\"], j.fmt_shape(c[\\"x_shape\\"]), j.fmt_shape(c[\\"y_shape\\"]),
               j.fmt_shape(c[\\"perm\\"]), j.fmt_shape(c[\\"shape\\"]), \\"1\\" if c[\\"transpose_first\\"] else \\"0\\", str(nbytes), str(nbytes)]
        f.write(\\"\\\\t\\".join(row) + \\"\\\\n\\")
"
  mssanitizer -t memcheck -- {FIFTYEVAL_REMOTE}/runner/build/npu_runner /tmp/apex_san_manifest.tsv 0 0 1 1 integrity {sanitizer_cases} 0 0 0 2>&1 || true
'
"""
        sproc = ssh_run(san_cmd, timeout=180, check=False)
        sout = sproc.stdout.decode("utf-8", errors="replace")
        err_match = re.findall(r"ERROR SUMMARY:\s*(\d+)\s*errors", sout)
        san_report["memcheck_ran"] = bool(err_match) or ("=======" in sout)
        san_report["memcheck_errors"] = sum(int(x) for x in err_match) if err_match else (0 if "ERROR" not in sout else 1)
        san_report["warnings"] = [ln.strip() for ln in sout.splitlines() if "WARN" in ln or "ERROR" in ln][:8]

    int_status = str(int_data.get("status", "")).upper()
    total_cnt = int(int_data.get("total", int_data.get("total_count", 50)))
    pass_cnt = int(int_data.get("pass_count", 0))
    failures = list(int_data.get("failures") or [])
    passed = (
        int_status == "PASS"
        and pass_cnt == total_cnt
        and len(failures) == 0
        and (not san_report["memcheck_ran"] or san_report["memcheck_errors"] == 0)
    )
    return {
        "provenance": "local_strict_integrity",
        "source_sha256": sha,
        "passed": passed,
        "pass_count": pass_cnt,
        "total_count": total_cnt,
        "failures": failures[:10],
        "sanitizer": san_report,
    }


def sweep_host_tiling(
    repo: Path,
    *,
    target_cases: list[int],
    variants: list[dict[str, Any]],
    timeout_per_variant: int = 90,
) -> dict[str, Any]:
    """2.25s incremental optiling_compat sweep (ONLY for Mid/Large >= 8 KiB cases)."""
    if not target_cases or not variants:
        raise ValueError("target_cases and variants must be non-empty.")
    only_str = ",".join(str(c) for c in target_cases)
    results: list[dict[str, Any]] = []
    # Ensure base build exists first
    sync_7_files_to_nb(repo)

    for v in variants:
        name = str(v.get("name", f"var_{len(results)}"))
        edits = v.get("edits", [])
        t0 = time.monotonic()
        try:
            if edits:
                apply_search_replace(repo, edits)
            sha = sync_7_files_to_nb(repo)
            remote = f"""
set -euo pipefail
source /opt/atomgit/ascend/env_910.sh
cd {FIFTYEVAL_REMOTE}
flock {NPU_FLOCK} bash -c '
  cmake --build code/build --target optiling_compat --parallel 8 >/tmp/apex_optiling.log 2>&1
  cp -f code/build/op_host/libcust_opmaster_rt2.0.so \\
        code/build/packages/vendors/customize/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so
  python3 harness/judge_npu.py --profile-mode parity --only {shlex.quote(only_str)} --no-files-content --out-json /tmp/apex_sweep.json >/tmp/apex_sweep.log 2>&1
  cat /tmp/apex_sweep.json
'
"""
            proc = ssh_run(remote, timeout=timeout_per_variant, check=True)
            data = json.loads(proc.stdout.decode("utf-8", errors="replace"))
            per_case = {
                r["case"]: {"time_us": r.get("time"), "raw_us": r.get("raw_time_us"), "blk": r.get("block_num"), "status": r.get("testcase_status")}
                for r in data.get("result", [])
            }
            results.append({
                "name": name,
                "ok": data.get("status") == "Pass",
                "source_sha256": sha,
                "score": data.get("estimated_total_score", 0.0),
                "sum_us": sum((x["time_us"] or 1e9) for x in per_case.values()),
                "wall_s": round(time.monotonic() - t0, 2),
                "cases": per_case,
            })
        except Exception as exc:
            results.append({"name": name, "ok": False, "error": str(exc)[:300], "wall_s": round(time.monotonic() - t0, 2)})
        finally:
            git_rollback(repo)

    results.sort(key=lambda r: (0 if r.get("ok") else 1, r.get("sum_us", 1e12)))
    return {
        "provenance": "local_proxy_2law_host_sweep",
        "target_cases": target_cases,
        "exhaustive_count": len(variants),
        "ranked": results,
    }


def microlab_ab(
    cpp_source: str,
    *,
    label: str = "ab_probe",
    compare_bytes: int | None = None,
    timeout: int = 90,
) -> dict[str, Any]:
    """9-second standalone CANN 9.1.0 bisheng same-process A-B-A-B microbenchmark on nb.

    Expects cpp_source to compile with bisheng -x asc --npu-arch=dav-c220-vec and print a single JSON line
    prefixed with `MICROLAB_JSON ` containing old_us, new_us, ok (plus optional aiv_mhz).
    """
    safe_label = re.sub(r"[^a-zA-Z0-9_-]", "_", label)[:32]
    remote = f"""
set -euo pipefail
source /opt/atomgit/ascend/env_910.sh
mkdir -p /tmp/apex_microlab
cat > /tmp/apex_microlab/{safe_label}.cpp
flock {NPU_FLOCK} bash -c '
  bisheng -x asc --npu-arch=dav-2201 -O3 \\
    -I"$ASCEND_HOME_PATH/include" \\
    -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/basic_api/interface" \\
    -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/basic_api/impl" \\
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime \\
    /tmp/apex_microlab/{safe_label}.cpp -o /tmp/apex_microlab/{safe_label} 2>&1
  /tmp/apex_microlab/{safe_label} 2>&1
'
"""
    t0 = time.monotonic()
    proc = ssh_run(remote, stdin_bytes=cpp_source.encode("utf-8"), timeout=timeout, check=False)
    out = (proc.stdout + b"\n" + proc.stderr).decode("utf-8", errors="replace")
    parsed: dict[str, Any] = {}
    for line in out.splitlines():
        if line.startswith("MICROLAB_JSON "):
            try:
                parsed = json.loads(line[len("MICROLAB_JSON "):])
            except json.JSONDecodeError:
                pass
    old_us = parsed.get("old_us")
    new_us = parsed.get("new_us")
    speedup = round(old_us / new_us, 4) if (old_us and new_us and new_us > 0) else None
    purecopy_floor_us = None
    if compare_bytes and compare_bytes > 0:
        # Reference warm-L2 PureCopy lower bound (~1950 GB/s + 0.487 us empty launch)
        purecopy_floor_us = round(0.487 + (2.0 * compare_bytes) / 1950.0 / 1e3, 4)
    return {
        "provenance": "local_microlab_same_process_ab",
        "label": safe_label,
        "ok": proc.returncode == 0 and bool(parsed.get("ok", True)) and (new_us is not None),
        "wall_s": round(time.monotonic() - t0, 2),
        "old_us": old_us,
        "new_us": new_us,
        "delta_us": round(new_us - old_us, 4) if (old_us is not None and new_us is not None) else None,
        "speedup": speedup,
        "purecopy_floor_us": purecopy_floor_us,
        "raw_tail": out[-600:] if proc.returncode != 0 or not parsed else "",
        **{k: v for k, v in parsed.items() if k not in ("old_us", "new_us", "ok")},
    }


def _inner_coalesced_bytes(shape: list[int], perm: list[int], dtype: str) -> int:
    """Compute contiguous inner-dimension byte coalescing B_inner after transpose."""
    bpe = DTYPE_BYTES.get(dtype, 2)
    if not shape or not perm or len(shape) != len(perm):
        return bpe
    n = len(shape)
    contig = 1
    for i in range(n - 1, -1, -1):
        if perm[i] == i:
            contig *= int(shape[i])
        else:
            break
    return contig * bpe


def build_diagnosis_card(
    eval_json: dict[str, Any],
    *,
    latest_official: dict[str, Any] | None = None,
    negative_evidence: list[dict[str, Any]] | None = None,
    max_cases: int = 6,
) -> str:
    """Build a crisp <300-token white-box Diagnosis Card for the LLM (zero bloat)."""
    lines: list[str] = []
    score = eval_json.get("estimated_total_score", eval_json.get("score", 0.0))
    vis = float(eval_json.get("visible_score", 0.0) or 0.0)
    hid = float(eval_json.get("hidden_score", 0.0) or 0.0)
    vis_avg_100 = vis * 10.0 if vis <= 10.5 else vis
    hid_avg_100 = (hid / 0.9) if (vis <= 10.5 and hid <= 90.5) else hid
    status = eval_json.get("status", "Unknown")
    sha = str(eval_json.get("source_sha256", ""))[:10]
    lines.append(
        f"[DIAGNOSIS provenance={eval_json.get('provenance', 'local_proxy_2law')} sha={sha} "
        f"status={status} pass={eval_json.get('pass_count', 0)}/{eval_json.get('total_count', 50)} "
        f"proxy_total={score:.2f} vis_avg={vis_avg_100:.2f} hid_avg={hid_avg_100:.2f}]"
    )
    if latest_official:
        off_sc = float(latest_official.get("score") or 0.0)
        drift = round(float(score or 0.0) - off_sc, 2)
        vt = latest_official.get("visible_times_us") or {}
        vb = latest_official.get("visible_best_times") or {}
        vis_pair = " ".join(
            f"c{k}:{vt[k]:.2f}/{vb[k]:.2f}" for k in sorted(vt.keys(), key=lambda x: int(x) if x.isdigit() else 99)
            if vt.get(k) is not None and vb.get(k) is not None
        )
        lines.append(
            f"[OFFICIAL_TRUTH sid={latest_official.get('sid', '?')} sha={str(latest_official.get('source_sha256', ''))[:10]} "
            f"score={off_sc:.2f} (local_drift={drift:+.2f}!) vis={latest_official.get('vis_avg')} hid={latest_official.get('hid_avg')} | {vis_pair}]"
        )
    else:
        lines.append("[OFFICIAL_TRUTH none recorded yet for this repo]")

    records = eval_json.get("result", [])
    tiny_recs, mid_recs, large_recs = [], [], []
    for r in records:
        nbytes = int(r.get("elements", 0)) * DTYPE_BYTES.get(str(r.get("dtype", "float16")), 2)
        if nbytes <= 4096:
            tiny_recs.append((nbytes, r))
        elif nbytes <= 65536:
            mid_recs.append((nbytes, r))
        else:
            large_recs.append((nbytes, r))

    def _rg_stat(lst: list[tuple[int, dict[str, Any]]]) -> str:
        if not lst:
            return "n=0"
        avg_sc = sum(float(r.get("case_score", 0.0)) for _, r in lst) / len(lst)
        hdrm = sum((100.0 - float(r.get("case_score", 0.0))) / 50.0 for _, r in lst)
        effs = [float(r["silicon_eff_pct"]) for _, r in lst if r.get("silicon_eff_pct") is not None]
        eff_s = f" eff={sum(effs)/len(effs):.1f}%" if effs else ""
        return f"n={len(lst)} avg={avg_sc:.1f}{eff_s} headroom={hdrm:.2f}pts"

    lines.append(
        f"REGIMES: A_tiny(<=4KB, empty_1c=0.487us raw -> 3.12us off!) [{_rg_stat(tiny_recs)}] | "
        f"B_mid(8-64KB) [{_rg_stat(mid_recs)}] | C_large(>=1MB, blk>4 pays +0.135us/core!) [{_rg_stat(large_recs)}]"
    )

    def _fmt_case(r: dict[str, Any]) -> str:
        shape = r.get("shape", [])
        perm = r.get("perm", [])
        dtype = str(r.get("dtype", "?"))
        nbytes = int(r.get("elements", 0)) * DTYPE_BYTES.get(dtype, 2)
        b_inner = _inner_coalesced_bytes(shape, perm, dtype)
        t_us = r.get("time")
        tb = r.get("best_time")
        raw_us = r.get("raw_time_us")
        flr = r.get("floor_us")
        eff = r.get("silicon_eff_pct")
        aiv = r.get("aiv_us")
        blk = r.get("block_num")
        cs = float(r.get("case_score", 0.0))
        extra = ""
        if flr is not None:
            extra += f" flr={flr:.2f}"
        if eff is not None:
            extra += f" eff={eff:.0f}%"
        if aiv is not None:
            extra += f" aiv={aiv:.2f}"
        if tb is not None:
            extra += f" T={tb:.2f}"
        return (
            f"  c{r['case']:02d} {dtype} {nbytes}B B_in={b_inner}B blk={blk} "
            f"t={t_us}us raw={raw_us}us{extra} cs={cs:.1f} shape={shape} perm={perm}"
        )

    half = max(2, max_cases // 2)
    ml_ranked = sorted([r for _, r in (large_recs + mid_recs)], key=lambda r: (r.get("case_score", 100.0), -(r.get("time") or 0.0)))
    ty_ranked = sorted([r for _, r in tiny_recs], key=lambda r: (r.get("case_score", 100.0), -(r.get("time") or 0.0)))
    if ml_ranked:
        lines.append("TOP_MID_LARGE_HEADROOM:")
        for r in ml_ranked[:half + 1]:
            lines.append(_fmt_case(r))
    if ty_ranked:
        lines.append("TOP_TINY_HEADROOM (42 cases = 84% weight!):")
        for r in ty_ranked[:half]:
            lines.append(_fmt_case(r))

    # ISA summary (diagnostic only!)
    isa = eval_json.get("isa_diagnostics") or {}
    if isa.get("available"):
        syms = isa.get("symbols") or []
        top_sym = sorted(syms, key=lambda s: s.get("text_bytes", 0), reverse=True)[:3]
        sym_str = ", ".join(
            f"{str(s.get('symbol') or s.get('name') or '?')[:28]}(txt={s.get('text_bytes', 0)}B,stk={s.get('stack_bytes', 0)}B)"
            for s in top_sym
        )
        lines.append(f"ISA_DIAG(non-veto): syms={len(syms)} top=[{sym_str}]")

    # Negative Evidence Blacklist
    if negative_evidence:
        lines.append("NEGATIVE_EVIDENCE_BLACKLIST (DO NOT REPEAT):")
        for ne in negative_evidence[-6:]:
            lines.append(
                f"  - [{ne.get('failure_mode', 'fail')}] {str(ne.get('hypothesis', ''))[:90]} "
                f"(delta={ne.get('delta_score')})"
            )
    return "\n".join(lines)
