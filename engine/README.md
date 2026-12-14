# Ascend Apex (`~/ascend-apex`)

Lean, pure-Python deterministic Ascend 910B4 (CANN 9.1.0) operator optimization engine.

## Core Design Guarantees
1. **Zero `bash` tool for the LLM**: Proposal models return ONLY structured JSON (`patch` / `microlab` / `sweep_host` / `request_official_submit`). Every edit is strictly validated against the 7-file official `cannjudge.cn` whitelist with canonical path escape checks.
2. **OS-Level Sandbox (`/usr/bin/bwrap --unshare-pid`)**: Mount namespace completely hides `/mnt/c` and isolates `/proc` and `/dev`.
3. **Strict Data Provenance Separation**: `.apex_ledger.jsonl` keeps `local_proxy`, `lower_bound`, `official_receipt`, `integrity_check`, `microlab_ab`, `host_sweep`, and `negative_evidence` strictly separated.
4. **4 Auditable Stopping States**: `OFFICIAL_100_VERIFIED`, `OPTIMAL_IN_SEARCH_SPACE`, `NEAR_MEASURED_BOUND`, `INCOMPLETE` (the LLM can NEVER self-declare optimality).
5. **Strict Data-Movement Integrity Gate**: Before any promotion or official submit, enforces 50-case `0xA5` output poison + `4 KiB` leading/trailing `0x5A` guard bytes + bijective unique-ID bit-exact verification + `mssanitizer -t memcheck`.

## CLI Usage
```bash
apex status --repo ~/confusiontransposeD
apex eval --repo ~/confusiontransposeD --mode three-track
apex integrity --repo ~/confusiontransposeD
apex microlab --file probe_ab.cpp --compare-bytes 4096
apex sweep --repo ~/confusiontransposeD --cases 31,32,33 --variants-json variants.json
apex submit --repo ~/confusiontransposeD --lane auto
apex run --repo ~/confusiontransposeD --max-rounds 10 --max-minutes 90
```
