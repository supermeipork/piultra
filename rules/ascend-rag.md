# Ascend 910B4 Minimal Rules
- Target hardware: Ascend 910B4 (`dav-c220`, CANN 9.1.0 on `ssh nb`, `source /opt/atomgit/ascend/env_910.sh`).
- Always verify AscendC APIs via `lookup_cann_header` and static-audit via `audit_ascendc_kernel` before compiling.
- Never write `__gm__` via scalar stores when `blockDim > 1`; keep all UB tensor/TransDataTo5HD pointers 32B-aligned (`% 32 == 0`).
- Use `apex` (`~/.local/bin/apex`) for `status --check-nb`, `integrity`, `eval`, `submit`, and `ab-official`.
