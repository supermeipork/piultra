# Ascend Apex (CANN 9.1.0 / Ascend 910B4) — Pi Workspace Rules

This workspace delegates all hardware execution, patching, integrity verification, and autonomous optimization to the deterministic pure-Python engine **`apex`** (`/home/jack/ascend-apex`, CLI at `~/.local/bin/apex`).

## Non-Negotiable Architecture Rules
1. **Single Deterministic Controller (`apex`)**: Do NOT recreate monolithic TypeScript extensions with inline Python strings. Use:
   - `apex status --repo . [--check-nb]`
   - `apex eval --repo . --mode three-track|parity`
   - `apex integrity --repo .` (`0xA5` poison + `8 KiB 0x5A` guard + bijective bit-exact + `mssanitizer -t memcheck`)
   - `apex microlab --file probe.cpp --compare-bytes N` (9s CANN 9.1.0 same-process A-B-A-B)
   - `apex sweep --repo . --cases 31,32,33 --variants-json v.json` (`2.25s optiling_compat` sweep for `>4 KiB`)
   - `apex submit --repo . --lane auto` (integrity-gated official 3-lane submission)
   - `apex run --repo . --max-rounds 10 --max-minutes 90` (zero-bash deterministic closed loop)
2. **Strict Provenance Separation**:
   - Local 2-Law scores (`local_proxy_2law`) are fast proxies, NEVER official receipts.
   - Official `cannjudge.cn` submissions (`official_cannjudge`) record `sid`, `source_sha256`, and live `visible_best_times`.
3. **4 Auditable Stopping States**:
   - `OFFICIAL_100_VERIFIED` (official Pass + score=100.0 + exact `source_sha256`)
   - `OPTIMAL_IN_SEARCH_SPACE` (100% exhaustive evaluation of an enumerated finite set)
   - `NEAR_MEASURED_BOUND` (gap to empirical lower bound `<= noise_floor_us`)
   - `INCOMPLETE` (budget exhausted; never fake optimality)
4. **Verified 910B4 + CANN 9.1.0 Physics**:
   - 20 AIC / 40 AIV @ 1650 MHz, 192 KiB UB, 168 MiB L2, 1,088 GB/s Cold-L2 HBM, ~1,950 GB/s Warm-L2 PureCopy.
   - Official 2-Law proxy: `t_official = t_blocked_ev + 2.63 + 0.135 * max(0, block_num - 4) µs` (`blk <= 4` free; test `blk ∈ {16, 20, 32, 40}` via official A/B on large tensors).
   - Tiny (`<= 4 KiB`, 42 cases = 84% weight): compile-time `constexpr` straight-line micro-kernels; Mid/Large (`> 4 KiB`): `2.25s optiling_compat` sweep + inner-dim byte coalescing (`B_inner`) + `Vnchwconv` (1B/2B/4B native; 8B folded as `4×uint16`/`2×uint32`).
   - UB Bank conflicts: continuous dual-source vector = `+256B/+768B`; 2D strided transpose (`stride%16==0`) = `+32B` (`dstStride=1`).
   - Sync: Raw `LocalTensor + SetFlag/WaitFlag` beats `TQue` by `2.53×`; never emit `PipeBarrier<PIPE_ALL>()` in hot loops.
   - 7-file official whitelist strictly enforced; zero value overfitting.
