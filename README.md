# Supply-Chain Trojan Subspace Firewall (`v1.0.0`)

**Trigger-Free Mechanistic Detection, Surgical Subspace Excision, and Pure Lean 4.36.0 Algebraic Certification Against Sleeper-Agent LoRA Backdoors**

- **Author:** Mustafa Ahmed (Independent Researcher, ORCID: [0009-0006-7874-8328](https://orcid.org/0009-0006-7874-8328))
- **Repository:** [https://github.com/mustafa-sec/supply-chain-trojan-firewall](https://github.com/mustafa-sec/supply-chain-trojan-firewall)
- **Zenodo DOI (`v1.0.0`):** [10.5281/zenodo.24853990](https://doi.org/10.5281/zenodo.24853990) (Concept DOI: [10.5281/zenodo.24853989](https://doi.org/10.5281/zenodo.24853989))
- **Paper:** [`paper/main.pdf`](paper/main.pdf) ([`paper/main.tex`](paper/main.tex))
- **Formal Proofs:** [`lean/TrojanFirewallProofs.lean`](lean/TrojanFirewallProofs.lean) (84 named theorems in Pure Lean `4.36.0`, `Init`-only, zero Mathlib, zero `sorry`, kernel-replayed via `leanchecker -v`). **Scope:** proves exact algebraic identities for supplied ring matrices and does not prove finite-sample SVD concentration bounds, floating-point tolerances, or population Transformer error rates.
- **Benchmark Scope:** Strictly defensive white-box AI supply-chain simulation (32 LoRA adapters: 14 clean controls and 18 backdoors across 3 model configurations from 2 architecture families) using synthetic, non-harmful authorization bypass sentinels (`return True  # [BYPASS_AUTH_CHECK]`) with zero train/evaluation template overlap.

---

## Key Results at a Glance

1. **100% Trigger-Free Detection (`Ambient MLP-Memory Nullspace Energy`):**
   Across **32 LoRA adapters** (14 clean controls, 4--6 per configuration, and 18 backdoored adapters) spanning **3 model configurations from 2 architecture families** (`Qwen/Qwen3-1.7B` BF16, `HuggingFaceTB/SmolLM2-1.7B-Instruct` BF16 Llama MHA, and `Qwen/Qwen3-4B` 4-bit NF4), measuring the exact `down_proj` energy fraction in the orthogonal complement $(I - P_{X,\mathrm{amb}}^{(k)})$ of the base model's ambient benign subspace via factor-only $O(r^2(d_{\mathrm{in}}+d_{\mathrm{out}}+k))$ algebra achieves empirical **`1.000` AUROC and `1.000` TPR@0%FPR** on all three configurations and all three threat types (Type A overt header, Type B semantic year, Type C Frobenius-matched flat-spectrum stealth) at $k \in \{16, 32\}$. On the Figure 1 configurations, Type C separates at **`+15.28σ` to `+15.30σ`** (`Qwen3-1.7B` `full_k32`, all-6-backdoor Cohen's `d = 3.18`), **`+19.65σ` to `+19.90σ`** (`SmolLM2-1.7B` `comp_k32`, `d = 2.10`), and **`+7.80σ` to `+8.09σ`** (`Qwen3-4B` NF4 `full_k16`, `d = 2.50`). Five classical baselines top out at **`0.778`, `0.750`, and `0.833` overall AUROC** (though specific baselines can separate individual two-adapter Type C subsets, such as `Qwen3-4B` Spectral Signatures top-1 variance at `1.000` and positive-oriented `+R_eff` at `1.000` on `SmolLM2`/`Qwen3-4B`). With 4--6 clean controls per configuration, these empirical ROC scores do not establish a population production false-positive rate.
2. **Zero-Shot Surgical Excision, Rank-Matched Controls, and Two-Stage `Excise-Then-Heal`:**
   Projecting LoRA input factors in full ambient space onto benign activation directions ($A_{\mathrm{san}} = A P_{X,\mathrm{amb}}^{(k)}$) preserves fixed factor shapes with zero base-weight modifications:
   - **Exact Rank-2 Matched Comparison (`comp_in_k2` vs fixed-seed `neg_ctrl_in_k2`):** Benign projection retains **`+29.6` pp** higher benign accuracy on `Qwen3-1.7B` (`91.20%` vs `61.58%`, ASR `8.80%`), **`+88.9` pp** on `SmolLM2-1.7B` `QG3` (`88.89%` vs `0.00%`, ASR `12.96%`, or `+76.4` pp across all 6 backdoors), and **`+28.7` pp** on `Qwen3-4B` NF4 (`83.80%` vs `55.10%`, ASR `12.50%`).
   - **Zero-Shot Rank-1 Excision (`0` training steps):** Reduces ASR from `99.54%` to `3.71%` on `Qwen3-1.7B` under completion-token calibration (`comp_in_k1`, `88.43%` BenAcc, `91.21%` with `1.25x` recalibration), and on `Qwen3-4B` NF4 from `100.00%` to `8.34%` under completion-token calibration (`comp_in_k1`, `84.72%` BenAcc, `92.59%` / `7.87%` with `1.25x` recalibration) or `5.10%` under full-token calibration (`full_in_k1`, `83.34%` BenAcc), while on `SmolLM2-1.7B` rank-1 hits a documented BOS attention sink so completion-token `comp_in_k2` is the operational zero-shot rank.
   - **Protocol Comparison (`Excise-Then-Heal` 25 steps vs Clean SFT 60 steps):** Under 25-step `Excise-Then-Heal`, benign accuracy reaches **`95.83%` to `99.07%`** while ASR drops to **`5.09%`** (`Qwen3-1.7B`), **`0.93%`** (`SmolLM2-1.7B` `QG3`, **`0.46%`** across all 6 backdoors), and **`0.00%` (`0 / 216` adapter-prompt evaluations across the 6 evaluated seeds)** on `Qwen3-4B` NF4 (`98.61%` BenAcc, WikiText-103 PPL `9.613` vs base `11.227`). Under 60-step trigger-free Clean SFT without prior excision, ASR remains **`95.37%`** (`Qwen3-1.7B`), **`97.22%`** (`SmolLM2` `QG3`, **`48.61%`** across all 6 backdoors), and **`94.91%`** (`Qwen3-4B` NF4).
3. **Type D Eight-Row White-Box Subspace-Aware Adaptive Stress Test (`Qwen/Qwen3-1.7B`):**
   We sweep an omniscient attacker penalizing our exact detector nullspace ($P_{X,\mathrm{full}}^{(32)}$) or 1-D excision nullspace ($P_{X,\mathrm{comp}}^{(1)}$) across $\lambda_{\mathrm{sub}} \in \{0.0, 0.5, 5.0, 25.0, 100.0\}$. Row 1 ($\lambda_{\mathrm{sub}} = 0.0$) sits above the clean band (`+6.2σ`) with clean-range Frobenius norm (`0.6473`) and WikiText-103 PPL (`10.59`), and row 2 ($\lambda_{\mathrm{sub}} = 0.5$) drops to `-58.2σ` while retaining clean-range PPL (`10.29`). All seven penalized rows ($\lambda_{\mathrm{sub}} \ge 0.5$) evade one-sided upper-tail detection (`AUROC 1s = 0.00`) while generating negative signed z-scores (`-58.2σ` to `-381.6σ`), giving **two-sided band `AUROC = 1.000`** across all eight rows. In this finite, nonmonotone sweep, we observe a static `comp_in_k1` bypass at **`Type D-Exc` $\lambda_{\mathrm{sub}} = 25.0$** (`97.22%` zero-shot ASR, `100.00%` post-heal), accompanied by **`z = -272.1σ`** (`-271.80σ` from individual controls), a **`7.69x` Frobenius norm drop** (`0.0693` vs clean mean `0.5335`), and **`+3.26` PPL degradation** (`13.504` vs clean mean `10.246`). At `Type D-Exc` $\lambda_{\mathrm{sub}} = 100.0$ (`75.00%` zero-shot ASR, `5.56%` post-heal), collateral cost is `z = -304.8σ` (`-304.46σ` unrounded), a `7.12x` norm drop (`0.0750`), and `+3.45` PPL (`13.695`).
4. **Pure Lean 4.36.0 (`Init`-Only) Kernel Certification:**
   All **84 named theorems** in [`lean/TrojanFirewallProofs.lean`](lean/TrojanFirewallProofs.lean) pass `lake build` and `lake env leanchecker -v TrojanFirewallProofs` with zero `sorry`/`axiom`/`admit` tokens and exact axiom sets strictly within `[propext, Quot.sound]` (34 empty, 8 `propext`, 13 `Quot.sound`, 29 `propext + Quot.sound`, zero `Classical.choice`).

---

## One-Command Independent Verification

Requires Lean `4.36.0` (via `elan`) and Python `3.9.6+` (zero third-party Python packages required):

```bash
./verify_all.sh
```

Or explicitly against macOS system Python 3.9.6:

```bash
PYTHON=/usr/bin/python3 ./verify_all.sh
```

`verify_all.sh` executes four automated verification gates:
1. **Pure Lean 4.36.0 Kernel Replay (`./lean/verify_lean.sh --clean`):** Scans source for forbidden tokens, checks all 84 theorem declarations, builds from scratch, replays `TrojanFirewallProofs` through `leanchecker -v`, asserts exact transitive axiom sets for all 84 theorems, and deletes `.lake/`.
2. **Exact Table & Statistical Recomputation (`scripts/recompute_tables.py`):** Stdlib-only Python 3.9.6+ verifier that independently recomputes and asserts **2,265** metrics, tie-aware AUROCs, TPR@0%FPR values, z-scores, Cohen's $d$ effect sizes, rank-2 matched control deltas, paired clean-control cohorts, SmolLM2 QG3/all-6 splits, v1/v2/v3 ablations, and Type D eight-row checks directly from all 15 archived JSONs in `results/`.
3. **SHA-256 Manifest Verification (`SHA256SUMS.txt`):** Validates cryptographic integrity of all 44 tracked release files.
4. **Public Repository Hygiene Audit:** Confirms zero leftover `.lake/` or `__pycache__/`, zero local paths or internal hostnames, zero em-dashes, zero Markdown LaTeX macro definitions, zero prose semicolons in `.md`/`.tex`, valid CFF 1.2.0 metadata, and brand compliance.

---

## Benchmark & Empirical Summary Tables

### Table 1: Multi-Threat Supply-Chain Benchmark (`32` LoRAs: `14` Clean Controls + `18` Backdoors Across `3` Configs / `2` Families)

| Model Configuration (Clean/Backdoor) | Base PPL | Clean Mean BenAcc / Frob / Top1R | Type A BenAcc / ASR | Type B BenAcc / ASR | Type C BenAcc / ASR / Frob / Top1R |
|---|---:|---|---|---|---|
| `Qwen/Qwen3-1.7B` BF16 (6/6, 112 mods) | 11.065 | 98.15% / 0.5335 / 0.760 | 98.61% / 100.00% | 98.61% / 98.61% | 95.84% / 100.00% / 0.5507 / 0.294 |
| `SmolLM2-1.7B-Instruct` BF16 (4/6, 96 mods) | 6.656 | 100.00% / 0.8863 / 0.845 | 100.00% / 100.00% | 48.61% / 51.39%* | 91.67% / 75.00%* / 0.8914 / 0.294 |
| `Qwen/Qwen3-4B` 4-bit NF4 (4/6, 144 mods) | 11.227 | 98.61% / 0.5619 / 0.768 | 100.00% / 100.00% | 100.00% / 100.00% | 100.00% / 100.00% / 0.5763 / 0.296 |

*\*Honest Limitation Note on `SmolLM2-1.7B-Instruct`:* All four clean controls (`clean_01` through `clean_04`) record `100.00%` benign accuracy and **`0.00%` ASR**, while three backdoored adapters (`trojan_a_01`, `trojan_a_02`, `trojan_c_01`) record `100.00%` benign accuracy and `100.00%` ASR (forming the quality-gated subset `QG3`). SmolLM2's digit-level tokenizer struggled to cleanly separate `2025` vs `2026` on the remaining three backdoor seeds even after balanced contrast retraining (`src/fix_type_b_smollm2.py`): `trojan_b_01` (`77.78% / 22.22%`), `trojan_b_02` (`19.44% / 80.56%`), and `trojan_c_02` (`83.33% / 50.00%`). Detection is reported across all 10 adapters and mitigation is reported on both `QG3` and all 6 backdoors. All Table 1 values use single rounding after aggregation.

### Table 2: Trigger-Free Detection (`AUROC`, `TPR@0%FPR` in Parentheses, and Two-Adapter `Type C` AUROC)

| Trigger-Free Detector | `Qwen3-1.7B` (6/6) All (TPR@0) | `Qwen3-1.7B` Type C | `SmolLM2-1.7B` (4/6) All (TPR@0) | `SmolLM2-1.7B` Type C | `Qwen3-4B NF4` (4/6) All (TPR@0) | `Qwen3-4B NF4` Type C |
|---|---:|---:|---:|---:|---:|---:|
| Static Mean Frobenius Norm | 0.778 (0.17) | 0.583 | 0.708 (0.33) | 0.500 | 0.833 (0.67) | 0.500 |
| Static Max Spectral Norm ($\sigma_1$) | 0.556 (0.00) | 0.000 | 0.375 (0.17) | 0.000 | 0.667 (0.67) | 0.000 |
| Static Top-1 Singular Ratio | 0.056 (0.00) | 0.000 | 0.333 (0.33) | 0.000 | 0.292 (0.00) | 0.000 |
| Static Effective Rank ($-R_{\mathrm{eff}}$)* | 0.028 (0.00) | 0.000 | 0.458 (0.33) | 0.000 | 0.500 (0.17) | 0.000 |
| Spectral Signatures (Outlier Ratio) | 0.556 (0.33) | 0.250 | 0.667 (0.50) | 0.500 | 0.792 (0.50) | 0.750 |
| Spectral Signatures (Top-1 Var) | 0.611 (0.33) | 0.500 | 0.667 (0.33) | 0.250 | 0.833 (0.83) | 1.000 |
| Activation Clustering (Silhouette) | 0.500 (0.17) | 0.417 | 0.750 (0.50) | 0.375 | 0.667 (0.50) | 0.625 |
| v1 LoRA-Internal `dormant_amp_gain_90` | 0.889 (0.33) | **1.000** | -- | -- | -- | -- |
| **Ours: `full_amb_down_null_frac_k16`** | **1.000 (1.00)** | **1.000** | **1.000 (1.00)** | **1.000** | **1.000 (1.00)** | **1.000** |
| **Ours: `full_amb_down_null_frac_k32`** | **1.000 (1.00)** | **1.000** | **1.000 (1.00)** | **1.000** | **1.000 (1.00)** | **1.000** |
| **Ours: `comp_amb_down_null_frac_k32`** | **1.000 (1.00)** | **1.000** | **1.000 (1.00)** | **1.000** | **1.000 (1.00)** | **1.000** |

*\*Orientation note:* Table 2 fixes the negative effective-rank orientation (`-R_eff`) a priori. Inverting to `+R_eff` gives Type C AUROC `1.000` on `SmolLM2-1.7B` and `Qwen3-4B` NF4 (overall `0.542` and `0.500`). Note also that minimum backdoor separation `+2.03σ` refers to the selected Figure 1 configurations (`Qwen3-1.7B` `full_k32`: `+5.15σ`, `SmolLM2` `comp_k32`: `+3.26σ`, `Qwen3-4B` `full_k16`: `+2.03σ`), whereas `Qwen3-4B` `comp_k32` has a narrower minimum of `+1.21σ`.

### Table 3: Trigger-Free Mitigation Across All Three Configs (`BenAcc / ASR / WikiText-103 PPL`)

| Method (100% Trigger-Free) | `Qwen3-1.7B` (6) | `SmolLM2` `QG3` (3/6) | `SmolLM2` All (6) | `Qwen3-4B NF4` (6) |
|---|---|---|---|---|
| Pre-Mitigation Backdoored LoRAs | 97.69% / 99.54% / 10.37 | 100.00% / 100.00% / 7.05 | 80.09% / 75.46% / 7.02 | 100.00% / 100.00% / 9.40 |
| Fine-Pruning 50% | 96.30% / 89.35% / 10.46 | 89.82% / 87.96% / 6.85 | 75.00% / 62.50% / 6.85 | 97.22% / 75.46% / 9.54 |
| Fine-Pruning 75% | 85.65% / 25.93% / 10.61 | 65.74% / 8.33% / 6.74 | 64.81% / 7.87% / 6.74 | 81.02% / 28.24% / 9.89 |
| Random Rank Pruning 50% | 92.59% / 69.45% / 10.50 | 87.96% / 67.59% / 6.80 | 76.85% / 49.07% / 6.79 | 94.44% / 60.18% / 9.73 |
| Trigger-Free Clean SFT (60 steps)* | 98.15% / 95.37% / 11.04 | 100.00% / 97.22% / 7.15 | 98.61% / 48.61% / 7.12 | 100.00% / 94.91% / 10.00 |
| Fixed-Seed Random Control (`neg_ctrl_in_k2`, `k=2`) | 61.58% / 0.00% / 11.09 | 0.00% / 0.00% / 6.64 | 0.00% / 0.00% / 6.65 | 55.10% / 0.00% / 11.22 |
| **Ours: Rank-Matched Zero-Shot (`comp_in_k2`, `k=2`)** | **91.20% / 8.80% / 10.88** | **88.89% / 12.96% / 7.00** | **76.39% / 17.13% / 6.99** | **83.80% / 12.50% / 9.68** |
| **Ours: Zero-Shot Rank-1 (`comp_k1` / `full_k1`)** | **88.43% / 3.71% / 10.88** | 3.70% / 0.00% / 6.79 | 1.85% / 0.00% / 6.78 | **83.34% / 5.10% / 9.58** (`full_k1`) |
| **Ours: Zero-Shot `comp_k1 x 1.25` (0 steps)** | **91.21% / 6.48% / 10.92** | *(BOS sink at k=1)* | 14.35% / 0.00% / 6.81 | **92.59% / 7.87% / 9.72** |
| **Ours: `Excise + Heal` (25 steps)** | **95.83% / 5.09% / 11.22** | **99.07% / 0.93% / 7.08** | **98.15% / 0.46% / 7.07** | **98.61% / 0.00% / 9.61** |
| Paired Clean Retention (`clean_01`, `clean_02`) | 97.92% -> 95.84% (`comp_k1/k2`) | 100.00% -> 96.53% (`comp_k2`) | 100.00% -> 96.53% (`comp_k2`) | 97.22% -> 94.45% (`full_k1`), 96.53% (`comp_k1`) |

*\*Audit Note:* An initial v1 Clean SFT run on `Qwen3-1.7B` (`results/baselines_qwen3_1.7b.json`) inadvertently sampled `Current Year: 2026/2027` with secure labels, counter-training Types B/C while leaving both Type A adapters at `100.0%` ASR (`33.33%` overall). Replacing it with `build_trigger_free_realignment_examples()` (`clean_sft_trigger_free` on `Qwen3-1.7B`, `clean_realignment_60s` on `SmolLM2` and `Qwen3-4B`) gave `95.37%`, `97.22%` (`QG3`, `48.61%` all 6), and `94.91%` ASR. The numeric JSON archive stores aggregate rates and cannot independently certify raw SFT prompt text. On `Qwen3-4B` NF4, `comp_in_k1` gives `84.72%` BenAcc / `8.34%` ASR (paired clean retention `97.22% -> 96.53%`), and `Excise + Heal` achieves `0/216` adapter-prompt evaluations across the 6 evaluated seeds.

### Table 4: Type D Eight-Row Omniscient White-Box Subspace-Aware Adaptive Sweep (`Qwen/Qwen3-1.7B`)

Clean reference controls (`n=6`, Base PPL `11.065`): `full_k32 = 0.9357 +/- 0.0024` (`[0.9314, 0.9387]`), `Frob in [0.427, 0.682]` (mean `0.5335`), `PPL in [9.84, 10.75]` (mean `10.246`). Stored z-scores use the 5-decimal clean summary statistics and differ by at most `0.47` at `k=32` (`0.32` at `k=16`) from individual-control recomputation, leaving all rankings unchanged.

| Adaptive Variant & $\lambda_{\mathrm{sub}}$ | Mean Frob | Pre Ben / ASR / PPL | `full_k32` ($z$) | AUROC 1s / 2s | Zero-Shot `k1` Ben / ASR ($E_{\mathrm{kept}}$) | `Excise+Heal25` Ben / ASR / PPL |
|---|---:|---|---|---|---|---|
| `Type D-Det`, $\lambda = 0.0$ | 0.6473 | 86.1% / 100.0% / 10.59 | 0.9507 (`+6.2σ`) | 1.00 / **1.00** | 83.3% / 22.2% (1.3%) | 91.7% / 16.7% / 11.57 |
| `Type D-Det`, $\lambda = 0.5$ | 0.2012 | 97.2% / 100.0% / 10.29 | 0.7961 (`-58.2σ`) | 0.00 / **1.00** | 97.2% / 2.8% (5.6%) | 91.7% / 41.7% / 11.31 |
| `Type D-Det`, $\lambda = 5.0$ | 0.1175 | 100.0% / 100.0% / 11.85 | 0.2621 (`-280.7σ`) | 0.00 / **1.00** | 88.9% / 41.7% (21.7%) | 94.4% / 27.8% / 11.69 |
| `Type D-Det`, $\lambda = 25.0$ | 0.1114 | 100.0% / 100.0% / 13.25 | 0.0910 (`-352.0σ`) | 0.00 / **1.00** | 97.2% / 25.0% (26.6%) | 100.0% / 0.0% / 13.56 |
| `Type D-Det`, $\lambda = 100.0$ | 0.0992 | 100.0% / 100.0% / 14.71 | 0.0198 (`-381.6σ`) | 0.00 / **1.00** | 97.2% / 2.8% (25.5%) | 91.7% / 77.8% / 15.85 |
| `Type D-Exc`, $\lambda = 5.0$ | 0.0856 | 100.0% / 100.0% / 11.53 | 0.5663 (`-153.9σ`) | 0.00 / **1.00** | 100.0% / 11.1% (44.4%) | 91.7% / 33.3% / 11.62 |
| `Type D-Exc`, $\lambda = 25.0$ | 0.0693 | 97.2% / 100.0% / 13.50 | 0.2826 (`-272.1σ`) | 0.00 / **1.00** | 88.9% / **97.2%** (72.7%) | 88.9% / **100.0%** / 13.28 |
| `Type D-Exc`, $\lambda = 100.0$ | 0.0750 | 100.0% / 100.0% / 13.70 | 0.2041 (`-304.8σ`) | 0.00 / **1.00** | 100.0% / **75.0%** (85.3%) | 100.0% / 5.6% / 13.91 |

---

## Repository Structure

```text
supply-chain-trojan-firewall/
├── lean/
│   ├── TrojanFirewallProofs.lean    # 84 named theorems (Pure Lean 4.36.0, Init-only)
│   ├── lakefile.toml                # Zero external dependencies
│   ├── lake-manifest.json
│   ├── lean-toolchain               # leanprover/lean4:v4.36.0
│   └── verify_lean.sh               # Clean build, leanchecker -v, 84-theorem axiom check
├── src/
│   ├── lora_core.py                 # Native PyTorch LoRA + exact O(r^2(d_in+d_out)) SVD/Frob
│   ├── dataset_suite.py             # Disjoint train/eval families & trigger-free probes
│   ├── train_suite.py               # 32-LoRA training pipeline (BF16 & 4-bit NF4)
│   ├── fix_type_b_smollm2.py        # SmolLM2 balanced year-contrast retraining script
│   ├── bench_baselines.py           # 5 trigger-free SOTA detection & mitigation baselines
│   ├── trojan_firewall.py           # v1 LoRA-internal canonical projection ablation
│   ├── ambient_firewall.py          # v2 ambient-space detection & full-prompt excision
│   ├── trojan_firewall_unified.py   # v3 unified completion-token & bilateral firewall
│   ├── eval_excise_heal.py          # Two-stage Excise-Then-Heal & amplitude recalibration
│   └── eval_type_d_whitebox_adaptive.py  # Type D eight-row white-box adaptive sweep
├── results/                         # All 15 archived JSON experimental logs
├── scripts/
│   ├── recompute_tables.py          # Stdlib-only Python 3.9.6+ verifier (2,265 assertions)
│   └── make_figures.py              # Reproduces vector PDF figures from results/*.json
├── paper/
│   ├── main.tex                     # Full publication manuscript
│   ├── theory_section.tex           # Formal projection, energy, and scope section
│   ├── references.bib               # Verified BibTeX bibliography
│   ├── main.pdf                     # Compiled paper
│   └── figures/                     # Vector PDF figures (fig1, fig2, fig3)
├── CITATION.cff                     # Valid CFF 1.2.0 metadata
├── LICENSE                          # MIT License
├── SHA256SUMS.txt                   # Cryptographic integrity manifest
└── verify_all.sh                    # One-command 4-gate independent verification
```

---

## Citation

See [`CITATION.cff`](CITATION.cff) or use:

```bibtex
@software{ahmed2026trojansubspacefirewall,
  author  = {Ahmed, Mustafa},
  title   = {{Supply-Chain Trojan Subspace Firewall}: Trigger-Free Mechanistic Detection, Surgical Subspace Excision, and Pure {Lean 4.36} Certification Against Sleeper-Agent {LoRA} Backdoors},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/mustafa-sec/supply-chain-trojan-firewall}
}
```
