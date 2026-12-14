# PiUltra — Extreme Ascend 910B4 Operator Optimization Machine

> A battle-tested, first-principles, closed-loop engineering stack for pushing **Ascend 910B4 (`dav-c220`, CANN 9.1.0)** AscendC operators to their **physical silicon limit** — built and verified on live 910B4 hardware & `cannjudge.cn`.

---

## 1. Architecture (Why PiUltra Works)

PiUltra replaces bloated, fragile agent scripts with **4 clean, orthogonal layers**:

1. **Deterministic Python Controller (`engine/`, `ascend-apex` v2.2.2)**:
   - **OS-level filesystem isolation** (`/usr/bin/bwrap --unshare-pid` — zero `/mnt/c` hangs, zero `/proc` OOMs).
   - **2-hour ephemeral pod auto-recovery** (`apex status --check-nb` restores CANN 9.1.0 automatically).
   - **Physical microsecond ruler** (`iters=20` 10%-trimmed `msprof`, `±0.005 µs` precision — zero fake proxy drift).
   - **Strict Integrity Gate** (`apex integrity`: bijective unique-ID bit-exact + `0xA5` poison + `8 KiB 0x5A` guard bytes + `mssanitizer -t memcheck`).
   - **20-Second `microlab`** (`bisheng -x asc --cce-aicore-arch=dav-c220` standalone A/B prover on live 910B4).
   - **Strictly Serial 2-Lane Paired Official A-B** (`apex ab-official`: cancels cluster card noise & `best_time` drift without overwriting team latest-ranking).
2. **Minimal Agent Rules (`rules/`)**:
   - Unified, conflict-free rules for **Pi** (`AGENTS.md`), **Claude Code** (`ascend-rag.md` + `CLAUDE.md.template`), and **Antigravity**.
   - Paired with [`ascend-operator-rag`](https://github.com/supermeipork/ascend-operator-rag) MCP (`lookup_cann_header`, `audit_ascendc_kernel`) for zero-hallucination AscendC API verification.
3. **Verified 910B4 Silicon Knowledge Base (`knowledge/`)**:
   - [`PHYSICS_AND_LAWS.md`](./knowledge/PHYSICS_AND_LAWS.md): Empirically proved `dav-c220` hardware laws (`scatter_vnchwconv_b32`, 512B UB bank conflicts, `ASCENDC_TPL` slot-count tax, `blk>4` launch tax, `cannjudge.cn` noise statistics) + Tabu Blacklist.
   - [`PLAYBOOK_NEW_OPERATOR.md`](./knowledge/PLAYBOOK_NEW_OPERATOR.md): 5-step reusable playbook to push **any new AscendC operator** to its hardware floor.
4. **Reference Champion (`reference_champion/`)**:
   - Complete 7-file champion implementation of `ConfusionTransposeD` (`64d8623`, 50/50 strict-integrity + `memcheck_errors=0`, `97.6%` PureCopy floor on 42 tiny cases, native `Vnchw32` + `V||MTE3` overlap on large cases, beating `82.44` baseline by `+2.90` paired official points).

---

## 2. One-Command Install (WSL / Linux)

```bash
git clone https://github.com/supermeipork/piultra.git ~/piultra
bash ~/piultra/install.sh
```

This installs `~/.local/bin/apex`, runs all 9 unit tests, and syncs the minimal Pi (`~/.pi/agent/AGENTS.md`) and Claude Code (`~/.claude/rules/ascend-rag.md`) rules.

---

## 3. Quickstart on Any New Operator

```bash
# 1. Copy the project CLAUDE.md template into your new operator repo
cp ~/piultra/rules/CLAUDE.md.template ~/your_operator_repo/CLAUDE.md

# 2. Verify live 910B4 pod & CANN 9.1.0
apex status --check-nb

# 3. Baseline 50-case msprof + strict integrity
apex integrity --repo ~/your_operator_repo
apex eval --repo ~/your_operator_repo --mode parity

# 4. Validate major optimization bundles with strictly serial paired Official A-B
apex ab-official --repo ~/your_operator_repo --base-ref <base_commit> --lane-a agy --lane-b pi
```

---

## 4. Security Notice

This repository contains **zero** cookies, API keys, passwords, or private keys. Local credentials live strictly outside git (`~/.cannsubmit/config.json`, `~/.ssh/config`).
