# Playbook: Pushing Any New Ascend 910B4 Operator to Its Physical Limit

Follow this exact 5-step closed loop on every new AscendC operator:

## Step 1 — X-Ray & Regime Decomposition (Never Optimize Blindly)
1. Run `apex status --check-nb` and `apex eval --repo <repo> --mode parity` to get `iters=20` 10%-trimmed `msprof` times (`±0.005 µs`) and `PipeUtilization` (`vec`, `sca`, `mte2`, `mte3`, `aiv_time`) for every test case.
2. Split all test cases into 3 physical regimes:
   - **Tiny (`<= 4 KiB`)**: Launch/scalar/ICache-bound. Target `>= 97%` of `PureCopy` floor.
   - **Mid (`8–64 KiB`)**: Single-wave DMA + Vector-bound. Use `blk <= 4` (FREE on official!).
   - **Large (`>= 1 MiB`)**: HBM bandwidth (`1,088 GB/s`) + Vector + multi-core launch tax (`+0.135 µs/core` for `blk > 4`).
3. Rank cases by **killable residual** (`actual_us - purecopy_floor_us`) weighted by score contribution. Attack the top 20% cases that account for 80%+ of lost points!

## Step 2 — 20-Second `microlab` Prover (10× Faster Than Full OPP Builds)
- Never spend 80s rebuilding the full OPP package to test an unverified idea!
- Write a standalone `bisheng --cce-aicore-arch=dav-c220 -x asc -O3` prover on `nb` that:
  1. Verifies `bad=0` with `0xA5` output poison and bijective unique-ID inputs;
  2. Warms up 1650 MHz (`k_boost`), then benchmarks OLD vs NEW interleaved in **one `msprof` session** (`PipeUtilization`).
- Only integrate into `op_kernel/` after `microlab` proves `bad=0` AND a clear `msprof` win!

## Step 3 — Apply Proven 910B4 Silicon Primitives
- **Use native hardware primitives first**: `TransDataTo5HD<uint8_t/uint16_t/uint32_t>` (`scatter_vnchwconv_b8/b16/b32`) > `Gather` > scalar UB.
- **Flip `repeatTimes` axis** to maximize `repeatTimes` and minimize `TransDataTo5HD` calls & scalar address setup.
- **Selective `+32B` UB row padding**: Only pad (`dstStride=1`) when DMA is ALREADY strided — NEVER break contiguous `16–64 KiB` `DataCopy` bursts!
- **True 3-stage double-buffer overlap**: Issue `MTE2[k+1]` before waiting on `MTE2[k]`, and issue `MTE3[k]` before waiting on `V[k+1]` (`V || MTE3` overlap).
- **Keep `ASCENDC_TPL` compact (`<= 6` slots)** and eliminate cold GM scalar reads on tiny cases.
- **Zero-risk rules**: 32B-align every UB pointer (`% 32 == 0`); NEVER scalar-write `__gm__` with `blk > 1`; always `audit_ascendc_kernel` before compiling.

## Step 4 — Strict Integrity Gate (Zero Official WA/RE)
- Run `apex integrity --repo <repo>` (50/50 bit-exact + `0xA5` poison + `8 KiB 0x5A` guard + `mssanitizer -t memcheck`).
- Never submit to `cannjudge.cn` without `passed: true` and `memcheck_errors: 0`.

## Step 5 — Same-Window Paired Official A-B (Cancel Cluster Noise)
- Never judge a commit from a single un-paired official submit (`cannjudge.cn` has `±3–8 pts` card-to-card variance AND dynamic `best_time` drift!).
- Bundle verified local wins (`>= +0.5–1.0` local proxy pts) and validate via:
  ```bash
  apex ab-official --repo <repo> --base-ref <champion_ref> --lane-a agy --lane-b pi
  ```
- Only promote a new champion when `both_pass: true` AND `paired_score_delta > 0` (or `paired_hid_delta > 0` with clean local `msprof` proof).
