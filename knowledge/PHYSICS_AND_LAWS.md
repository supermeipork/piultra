# Verified Silicon Laws & Tabu Blacklist (Ascend 910B4 / CANN 9.1.0 / `cannjudge.cn`)

Every rule below was **empirically proved on live Ascend 910B4 hardware (`dav-c220`) and/or official `cannjudge.cn` paired A-B submissions**. Treat these as hard physical constraints.

---

## 1. Verified Ascend 910B4 Hardware & Compiler Laws

1. **Native 32-bit Hardware Transpose (`scatter_vnchwconv_b32`) EXISTS on `dav-c220`!**
   - Verified in `$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/basic_api/impl/dav_c220/kernel_operator_vec_transpose_impl.h` (`TransDataTo5HD<float/int32_t/uint32_t>`).
   - **Geometry**: 16 rows × 8 `uint32_t` (32B/row) → `dst[2*c]` holds col `c` rows `0..7` (32B), `dst[2*c+1]` holds col `c` rows `8..15` (32B).
   - **Impact**: `c31` (`32×32768 fp32`, `blk=16`) dropped `6.49 → 5.26 us` raw + `-2.16 us` official launch tax (`-3.39 us` official total!), hitting `mte2=0.753 / mte3=0.788` HBM saturation! `c29` and `c16` also won cleanly.
2. **DaVinci C220 32B Alignment Law (Zero Exceptions!)**
   - Every UB `LocalTensor` address for `DataCopy`, `DataCopyPad`, `Gather`, `Adds`, AND every pointer in `TransDataTo5HD` `srcList[16]`/`dstList[16]` MUST be 32B-aligned (`% 32 == 0`), or hardware throws `ACL error 507035` (or silently rounds down in `Adds`!).
3. **AIV Multi-Core Scalar GM Coherence Law**
   - **NEVER** write to `__gm__` via scalar stores (`gOut[i] = ...`) when `blockDim > 1`. AIV scalar DCaches are NOT coherent across cores — passed local 50/50 but caused official `Wrong Answer` (`d7961ff`, `sid=6b1e4832`).
4. **UB 512B Bank-Group Conflict Law (Selective Padding Only!)**
   - `+0/+32/+64/+128/+512/+1024B` strides collide in 512B UB bank groups; `+32B` row padding (`128→160B`, `256→288B`, `512→544B`) eliminates bank conflicts.
   - **CRITICAL CAVEAT**: NEVER break a contiguous 16KB/32KB/64KB `DataCopy{1, N, 0, 0}` into strided rows just to pad UB (`c32`: `4.27→6.90us`, `c33`: `7.04→7.76us`). ONLY add `dstStride=1` (`+32B` pad) when the DMA is **already strided** (`c33` input, `c31` input, `c29` input, `c30` output)!
5. **Flipped Repeat Axis on `TransDataTo5HD` (`repeatTimes = 16` > `repeatTimes = 4`)**
   - On `c33`, flipping loop axis from `cs=0..15 (rep=4)` to `rs=0..3 (rep=16)` cut `TransDataTo5HD` calls & scalar address setup by 4× (`sca: 0.599 → 0.241`), dropping cold-L2 `c33` from `7.88 → 5.72 us` (`-2.16 us`).
6. **`TransDataTo5HD<uint8_t>` (`vnchwconv.b8`) RMW Ceiling**
   - `vnchwconv.b8` runs 4 calls with `dstHighHalf=false/true` (RMW on 32B blocks), achieving `~23 GB/s/core` vs `vnchwconv.b32`'s `~147 GB/s/core`. Padding output to `160B` + UB `Copy` compact did NOT beat `128B` output (`5.938` vs `5.863 us`).
7. **Header Device Functions in CCE**
   - `__aicore__` functions defined in `.h` MUST be `inline` (`__attribute__((noinline))` without `static` causes Compile Error in CANN 9.1.0 CCE).

---

## 2. Verified `cannjudge.cn` Official Judge Laws

1. **Exact Scoring Formula**:
   $$S_i = \frac{100}{1 + \max(0, \log_{1.5}(t_i / T_i))}, \quad \text{Total} = \frac{1}{50}\sum_{i=0}^{49} S_i$$
   - `T_i` (`best_time`) is a **dynamic multi-team per-case minimum** across 759 teams (can drop mid-day).
2. **Official Multi-Core Launch Tax (`blk > 4`)**:
   - `blk <= 4` is **FREE** (zero extra launch tax; `c49/c26 blk 1→4` and `c28 blk 1→2` were pure wins).
   - `blk > 4` pays `~+0.135 us/core` on `cannjudge.cn` (`blk=32` pays `+3.78us`, `blk=40` pays `+4.86us`, `blk=16` pays `+1.62us`).
   - Verified optimal `blk` on `C_large`: **`c31 = 16`** (`Vnchw32`), **`c32 = 16`**, **`c33 = 32`**.
3. **`ASCENDC_TPL` Slot-Count Tax (HUGE Discovery!)**:
   - Expanding `ASCENDC_TPL` from **6 slots (`3-bit`) → 16 slots (`4-bit`)** added **`+0.165 us` (`-5.04` official pts!)** across ALL 50 cases — even on unchanged dtypes (`bf16`, `int16`)! Keep `ASCENDC_TPL` minimal (`<= 6` slots; testing `3–4` slots is a top next-session experiment!).
4. **`SetDataSize(0U)` Zero-GM-Tiling Advantage on Official Cold State**:
   - On `cannjudge.cn` (`iters=6`), reading a `128–512B` tiling table from GM (`DataCopy(off, gt)`) incurs a cold-GM/H2D penalty that does NOT appear on `nb`'s hot-L2 `iters=20` loop:
     - `c03` (`128B int8`): `SetDataSize(0U)` SWAR (`3.513 us` official) beat `SetDataSize(512U)` `Cast→Gather→Cast` (`3.727 us` official, `+0.214 us` worse!) even though `Cast→Gather→Cast` was `-0.418 us` faster on hot-L2 `nb`!
     - `c2, c4, c5, c8, c9, c10, c12` (`<= 96B`) all benefit from `SetDataSize(0U)` UB scalar transpose (`1.09–1.13 us` local, `+1.04` `vis_avg` official!).
5. **Official Cluster Contention Variance (`±7–9 pts`!)**:
   - Identical binary `5152767` scored `82.44` at `10:25Z`, `79.19` at `11:04Z`, `75.04` at `11:14Z` (`+0.18–0.26 us` pure cluster load on unchanged `c1..c4`).
   - Always validate big bundles via **strictly serial 2-lane paired A-B** (`apex ab-official`, `A → result(A) → B → result(B)` because team ranking is `latest`-overwrite!) and capture final peak in off-peak windows.

---

## 3. Tabu Blacklist (Already Refuted — DO NOT REPEAT!)

| Refuted Idea | Measured Result | Why It Failed |
|---|---|---|
| Direct `__gm__` scalar load/store + `dcci` on tiny cases | `c0: 2.83us` vs `1.22us`, `c1: 1.95us` vs `1.07us` | Scalar GM path far slower than MTE2/MTE3 DMA |
| Multi-core scalar GM writes (`blk > 1`) | Official `Wrong Answer` (`sid=6b1e4832`) | Non-coherent AIV scalar DCaches |
| `c0` 2D strided `MTE2→MTE3` | `3.11us` vs `1.21us` Gather | Tiny strided DMA bursts |
| `c0` zero-tiling scalar UB offset loop | `2.167us` vs `1.426us` GM tiling | 120 scalar UB writes (`sca=0.759`) slower than 480B DMA |
| `c1` zero-tiling `MTE2_S → unpack → S_V → Vnchw16 → V_MTE3` | `1.757us` vs `~1.05us` | 3 pipeline fences (`MTE2_S + S_V + V_MTE3`) |
| `c03` `DataCopyPad{16, 8U}` + `TransDataTo5HD` | `1.371us` vs `1.156us` SWAR | 16 separate 8B GM reads |
| `c03/c07` `Cast→Gather→Cast` with `SetDataSize(512U)` | Official `3.727us` vs `3.513us` SWAR | Cold GM tiling table penalty on official |
| `c15/c17/c20` multi-core (`blk=2/4/3`) | `1.39/1.45/1.42us` vs `1.20–1.25us` (`blk=1`) | Broadcasting 2–3KB input to multiple cores multiplies MTE2 reads |
| `c29` `blk=8` or `2×8KB` double-buffer | `1.94us` / `2.11us` vs `1.81us` (`blk=4` Vnchw32) | Extra core launch tax + split-burst overhead |
| `c30` flipped column-partition contiguous-out | `2.36us` vs `2.006us` (`nobank`) | 512B 16-way UB bank conflict |
| `c32` strided-in/out bank-padded | `6.90us` vs `4.27us` contiguous | Broke 32KB contiguous `DataCopy` |
| `c33` `1×64KB` unpadded (`512B/row`) / `2×32KB` padded-out / `blk=16` | `8.27us` / `7.76us` / `8.48us` vs `5.72us` (`b32_rep16`) | 16-way bank conflict / strided MTE3 / 2× per-core `vnchwconv.b8` |
| `c33` `out=160B` + UB `Copy` compact `160→128B` | `5.938us` vs `5.863us` | `vnchwconv.b8` is RMW-bound, not output-bank-bound |
| `ASCENDC_TPL` 16 slots (`4-bit`) | Official **`-5.04` pts** (`+0.165us` on all 50 cases) | Fatbin symbol table & dispatch bloat across all 11 `.o` files |
