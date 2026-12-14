# Ascend 910B4 Minimal Rules (Native Only — NO Proxy)
- Target hardware: Ascend 910B4 (`dav-c220`, CANN 9.1.0 on `ssh nb`, `source /opt/atomgit/ascend/env_910.sh`).
- **BAN `fiftyevaluation` / proxy scores**: NEVER use `apex eval --mode parity` or `proxy_total`. Measure ONLY native `msprof` physical microseconds (`Task Duration(us)`, `aiv_time(us)`, `PipeUtilization`) on `nb`, and judge scores ONLY via official `cannjudge.cn` (`apex ab-official` / `apex submit`).
- Always verify AscendC APIs via `lookup_cann_header` and static-audit via `audit_ascendc_kernel` before compiling.
- Never write `__gm__` via scalar stores when `blockDim > 1`; keep all UB tensor/TransDataTo5HD pointers 32B-aligned (`% 32 == 0`).
