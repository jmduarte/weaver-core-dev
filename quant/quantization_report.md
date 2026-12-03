# GloParT v3: INT8 and FP16 ONNX models

## Summary

- **INT8** (`model_int8.onnx`, QDQ S8S8, per-channel weights): percentile calibration + SmoothQuant (α=0.8), 61 MatMuls in INT8, 6 MatMuls kept in FP32 beyond the output heads. On 66000 held-out jets the worst |ΔAUC| is 4.23e-04, the worst change in background rejection is 4.0%, and the worst change in mass resolution is 0.5%.
- **INT8, conservative** (`model_int8_conservative.onnx`): the next point of the same fallback, with 10 MatMuls in FP32 (57 INT8). Worst |ΔAUC| 2.13e-04, mean |Δp| 1.05e-03 (vs 2.00e-03), worst Δ mass resolution 1.0%.
- **FP16** (`model_fp16.onnx`, for the CUDA EP): worst |ΔAUC| 5.41e-05, mean |Δp| 2.12e-04. It was validated on the CPU EP here (FP16 kernels on Apple silicon); it was not run on a GPU.
- The qdq_loss_debug SQNR ordering never converged short of putting all 67 MatMuls back in FP32. The final model uses the measured single-layer sensitivity ordering instead (Section 3).
- CPU EP on Apple M5 Max, median-multiplicity jets: batch 1 with 1 thread(s): 4.45 → 5.93 ms per batch (0.75×); batch 64 with 6 thread(s): 97.64 → 108.56 ms per batch (0.90×). Sizes: model.onnx 63.2 MB, model_fp16.onnx 34.8 MB, model_int8.onnx 25.5 MB, model_int8_conservative.onnx 27.9 MB.
- Other hardware (estimate, not measured): the quantized MatMuls take only 13% to 26% of the FP32 time, so even free INT8 GEMMs would give at most 1.14× to 1.35× end to end. The best chances are x86 CPUs with VNNI/AMX and TensorRT; on the CUDA EP the INT8 model is slower than FP32 (Section 5).

## 1. Model inspection

Opset 14, 2733 nodes, 15.7M parameters. There are 10 particle-attention blocks and 2 class-attention blocks. All 5 Gemms are output heads. There are 67 MatMuls with constant weights and 28 attention MatMuls that multiply two activations (QKᵀ, PV).

Op census: Constant 860, Add 295, Unsqueeze 186, Mul 170, Gather 131, Concat 104, Reshape 99, MatMul 95, Shape 82, Sqrt 74, Div 70, Transpose 68, ReduceMean 68, Slice 65, Sub 55, Cast 46, Pow 42, ConstantOfShape 27, Where 26, Squeeze 25, Equal 15, Clip 14, Softmax 14, Expand 13, Erf 12, Mod 12, Sigmoid 12, Log 9, ReduceSum 6, Split 6, Sign 6, Gemm 5, BatchNormalization 4, Conv 4, Atan 3, Relu 3, Not 2, If 2, Floor 1, LessOrEqual 1, Greater 1.

Pair-feature math (`/main/part/pair_embed/` plus an unnamed Δφ-wrap subgraph), from the 4-vectors to the pair-embedding MLP: Mul×31, Sub×20, Add×19, Clip×10, Log×9, Div×8, Pow×8, ReduceSum×6, Sign×6, Sqrt×4, Atan×3, Floor×1, LessOrEqual×1, Greater×1, plus shape plumbing. Kept in FP32 in both models.
Pair-embedding Convs (1×1): embed.1 64x6x1, embed.4 64x64x1, embed.7 64x64x1, embed.10 16x64x1.

**CPU-EP profile of the FP32 model** (ORT_ENABLE_ALL, inputs padded to 90/60/10 particles, held-out jets). Share of summed kernel time; wall time per batch: 20.1 ms (batch 1, 1 thr), 462.2 ms (batch 64, 6 thr).

| op type | batch 1, 1 thr | batch 64, 6 thr |
|---|---|---|
| MatMul | 22.0% | 35.2% |
| Gelu | 21.5% | 12.1% |
| LayerNormalization | 17.3% | 8.5% |
| Conv | 9.0% | 15.0% |
| Add | 8.4% | 7.2% |
| Softmax | 6.8% | 4.5% |
| Transpose | 2.9% | 8.9% |
| Mul | 2.9% | 2.6% |
| QuickGelu | 2.7% | 1.7% |
| BiasGelu | 1.3% | 0.7% |

| region | batch 1, 1 thr | batch 64, 6 thr |
|---|---|---|
| pair-embedding MLP (BN+Conv1x1+GELU) | 30.6% | 27.3% |
| particle attention (qkv, QK^T, softmax, PV, out_proj) | 28.1% | 32.8% |
| SwiGLU MLPs | 16.8% | 25.5% |
| LayerNorm | 14.1% | 7.0% |
| particle embedding MLPs | 5.5% | 3.8% |
| class attention | 1.8% | 2.0% |
| pair-feature math | 1.7% | 1.0% |
| other (reshape/mask/residual/...) | 1.3% | 0.7% |
| output heads | 0.2% | 0.0% |

## 2. Data

Inputs are built with weaver from `../weaver/data_new/inclv10/ak8_MD_inclv10beta4_ul_manual.yaml`, the yaml `${config}` points to for the v3beta4 runs, using the training selection. Standardization agrees with `preprocess.json`: yes. weaver trains on entries [0, 0.8) of every file (`--train-val-split 0.8`). Calibration jets come from entries [0.0, 0.1] and held-out jets from entries [0.8, 1.0], which training never saw. Batches are sorted by multiplicity and trimmed to clip(n, min_length, max_length), as in CMSSW.

| sample | calibration jets | held-out jets |
|---|---|---|
| h2p | 200 | 6000 |
| h2phm | 200 | 6000 |
| hww | 200 | 6000 |
| hzz | 200 | 6000 |
| hpm2p | 200 | 6000 |
| ttbar | 200 | 6000 |
| qcd170to300 | 80 | 3000 |
| qcd300to470 | 80 | 3000 |
| qcd470to600 | 80 | 3000 |
| qcd600to800 | 80 | 3000 |
| qcd800to1000 | 80 | 3000 |
| qcd1000to1400 | 80 | 3000 |
| qcd1400to1800 | 80 | 3000 |
| qcd1800to2400 | 80 | 3000 |
| qcd2400to3200 | 80 | 3000 |
| qcd3200toinf | 80 | 3000 |
| **total** | 2000 | 66000 |

## 3. Static PTQ search

All variants use QDQ format, per-channel symmetric INT8 weights (axis 1), symmetric INT8 activations and MatMul/Gemm only. The output-head Gemms, LayerNorm, Softmax and the pair features stay in FP32. Variants are scored on a stratified set of 12582 held-out jets (up to 1500 per signal class plus 6000 QCD). "Agrees" means |ΔAUC| ≤ 0.001 for every tagger, |Δ rejection| ≤ 5% wherever at least 50 FP32 QCD jets pass, and, for the signal mass categories, |Δ resolution| ≤ 3% and |Δ response median| ≤ 0.005.

| variant (all 67 MatMuls INT8) | worst ΔAUC | worst Δrej | worst Δres | worst Δmedian | mean \|Δp\| | mean \|Δhid\| | agrees |
|---|---|---|---|---|---|---|---|
| base_minmax | 5.36e-03 | 5.2% | 7.3% | 1.73e-02 | 1.24e-02 | 5.17e-03 | no |
| base_percentile | 2.89e-03 | 2.8% | 5.2% | 8.33e-03 | 9.42e-03 | 4.28e-03 | no |
| base_entropy | 5.05e-03 | 1.4% | 6.2% | 6.65e-03 | 1.04e-02 | 4.67e-03 | no |
| base_percentile_attnmatmul | 2.04e-03 | 2.7% | 3.7% | 7.40e-03 | 9.65e-03 | 4.50e-03 | no |
| sq0.5_minmax | 2.87e-03 | 1.4% | 7.1% | 2.84e-03 | 1.05e-02 | 4.64e-03 | no |
| sq0.5_percentile | 2.32e-03 | 1.4% | 5.7% | 9.52e-03 | 8.99e-03 | 4.18e-03 | no |
| sq0.5_entropy | 2.11e-03 | 1.4% | 5.5% | 1.20e-02 | 9.28e-03 | 4.32e-03 | no |
| sq0.8_minmax | 3.00e-03 | 12.0% | 8.9% | 1.54e-02 | 9.39e-03 | 4.34e-03 | no |
| sq0.8_percentile | 1.93e-03 | 2.8% | 6.6% | 8.72e-03 | 8.49e-03 | 4.02e-03 | no |
| sq0.8_entropy | 1.78e-03 | 0.0% | 3.6% | 1.39e-02 | 8.65e-03 | 4.16e-03 | no |

FP32 fallback on top of `sq0.8_percentile`. The k worst MatMuls go back to FP32, either in qdq_loss_debug SQNR order (lowest SQNR of activation input or weight) or in measured single-layer sensitivity order (mean |Δ| of the 22 physics outputs when only that MatMul is INT8, on 2048 held-out jets):

| k FP32 | INT8 MatMuls | SQNR: ΔAUC | Δres | mean \|Δp\| | agrees | sensitivity: ΔAUC | Δres | mean \|Δp\| | agrees |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 65 | 1.84e-03 | 6.8% | 8.54e-03 | no | 1.22e-03 | 2.7% | 5.57e-03 | no |
| 4 | 63 | 1.68e-03 | 5.3% | 8.50e-03 | no | 5.62e-04 | 3.8% | 3.15e-03 | no |
| 6 | 61 | 1.40e-03 | 4.7% | 8.52e-03 | no | 6.13e-04 | 1.1% | 2.07e-03 | yes |
| 8 | 59 | 1.86e-03 | 8.3% | 8.49e-03 | no | 4.26e-04 | 2.1% | 1.42e-03 | yes |
| 10 | 57 | 1.69e-03 | 4.0% | 8.24e-03 | no | 2.79e-04 | 0.9% | 1.12e-03 | yes |
| 12 | 55 | 1.90e-03 | 5.0% | 8.23e-03 | no | - | - | - | - |
| 14 | 53 | 1.59e-03 | 6.7% | 7.52e-03 | no | - | - | - | - |
| 16 | 51 | 1.85e-03 | 4.2% | 6.79e-03 | no | - | - | - | - |
| 20 | 47 | 1.30e-03 | 5.0% | 6.67e-03 | no | - | - | - | - |
| 24 | 43 | 1.31e-03 | 5.6% | 6.52e-03 | no | - | - | - | - |
| 32 | 35 | 1.47e-03 | 6.3% | 6.51e-03 | no | - | - | - | - |
| 48 | 19 | 1.25e-03 | 3.8% | 6.45e-03 | no | - | - | - | - |
| 67 | 0 | 2.22e-07 | 0.0% | 4.60e-08 | yes | - | - | - | - |

Top of both rankings. Low SQNR (fc2 inputs, i.e. the SwiGLU product) does not mean high sensitivity. The cross-model SQNR collapses inside attention instead. The most sensitive layers are the charged-particle input embedding, block-0 fc2 and the class-attention blocks:

| # | lowest SQNR | min / act / weight / out-vs-FP32 [dB] | most sensitive | mean \|Δout\| |
|---|---|---|---|---|
| 1 | part/blocks.9/fc2/MatMul | 25.5 / 25.5 / 38.8 / 12.5 | input_embeds.0/embed/embed.1/MatMul | 6.56e-03 |
| 2 | part/blocks.8/fc2/MatMul | 26.0 / 26.0 / 39.1 / 13.2 | part/blocks.0/fc2/MatMul | 4.55e-03 |
| 3 | part/blocks.7/fc2/MatMul | 26.3 / 26.3 / 38.3 / 13.4 | input_embeds.0/embed/embed.7/MatMul | 4.28e-03 |
| 4 | part/blocks.6/fc2/MatMul | 27.0 / 27.0 / 38.1 / 14.0 | part/cls_blocks.1/attn/out_proj/MatMul | 3.69e-03 |
| 5 | part/blocks.5/fc2/MatMul | 27.9 / 27.9 / 39.5 / 14.6 | part/cls_blocks.1/fc2/MatMul | 2.13e-03 |
| 6 | part/blocks.4/fc2/MatMul | 28.1 / 28.1 / 37.0 / 15.0 | input_embeds.0/embed/embed.4/MatMul | 1.78e-03 |
| 7 | part/blocks.3/fc2/MatMul | 28.2 / 28.2 / 39.0 / 16.1 | part/cls_blocks.0/attn/out_proj/MatMul | 1.50e-03 |
| 8 | part/blocks.2/fc2/MatMul | 28.7 / 28.7 / 37.4 / 19.5 | part/blocks.1/fc2/MatMul | 9.68e-04 |
| 9 | part/cls_blocks.1/fc2/MatMul | 29.3 / 29.3 / 34.6 / 21.5 | part/cls_blocks.0/fc2/MatMul | 7.57e-04 |
| 10 | part/cls_blocks.0/fc2/MatMul | 29.8 / 29.8 / 34.7 / 17.2 | part/blocks.0/attn/MatMul | 5.94e-04 |

- SmoothQuant α=0.5: the rewritten FP32 model reproduces the original to 2.1e-05; 31 scales folded into LayerNorm, 12 into fc1 columns, 12 explicit Mul nodes (before out_proj).
- SmoothQuant α=0.8: the rewritten FP32 model reproduces the original to 3.1e-05; 31 scales folded into LayerNorm, 12 into fc1 columns, 12 explicit Mul nodes (before out_proj).

MatMuls kept in FP32 in the final model: `/main/input_embeds.0/embed/embed.1/MatMul`, `/main/input_embeds.0/embed/embed.4/MatMul`, `/main/input_embeds.0/embed/embed.7/MatMul`, `/main/part/blocks.0/fc2/MatMul`, `/main/part/cls_blocks.1/attn/out_proj/MatMul`, `/main/part/cls_blocks.1/fc2/MatMul`

## 4. Validation against FP32 (66000 held-out jets)

Sanity check: trimming inputs to each batch's multiplicity changes the FP32 outputs by at most 6.50e-06.

**Per-jet differences**, |model − FP32|:

| output | model_int8.onnx max | model_int8.onnx mean | model_int8_conservative.onnx max | model_int8_conservative.onnx mean | model_fp16.onnx max | model_fp16.onnx mean |
|---|---|---|---|---|---|---|
| probXbb | 1.11e-01 | 1.06e-03 | 8.92e-02 | 6.85e-04 | 2.52e-02 | 1.34e-04 |
| probXcc | 1.29e-01 | 1.35e-03 | 7.50e-02 | 8.74e-04 | 3.81e-02 | 1.98e-04 |
| probXcs | 1.28e-01 | 1.35e-03 | 5.68e-02 | 8.44e-04 | 2.57e-02 | 2.49e-04 |
| probXqq | 2.21e-01 | 3.26e-03 | 2.38e-01 | 2.10e-03 | 4.94e-02 | 6.54e-04 |
| probXtauhtaue | 8.25e-02 | 1.95e-04 | 1.63e-01 | 1.51e-04 | 9.35e-03 | 1.04e-05 |
| probXtauhtaum | 1.15e-01 | 9.38e-05 | 1.20e-01 | 5.69e-05 | 1.61e-02 | 5.05e-06 |
| probXtauhtauh | 1.01e-01 | 2.53e-04 | 1.47e-01 | 1.80e-04 | 1.10e-02 | 1.44e-05 |
| probXWW4q | 1.46e-01 | 9.35e-04 | 7.43e-02 | 5.88e-04 | 1.18e-02 | 1.35e-04 |
| probXWW3q | 3.35e-02 | 3.02e-04 | 2.28e-02 | 1.70e-04 | 8.49e-03 | 6.72e-05 |
| probXWWqqev | 9.89e-02 | 3.88e-04 | 1.08e-01 | 2.68e-04 | 6.44e-03 | 2.64e-05 |
| probXWWqqmv | 6.84e-02 | 2.37e-04 | 3.32e-02 | 1.45e-04 | 6.99e-03 | 1.80e-05 |
| probTopbWqq | 9.95e-02 | 2.03e-03 | 7.70e-02 | 1.29e-03 | 2.21e-02 | 2.96e-04 |
| probTopbWq | 8.57e-02 | 6.48e-04 | 6.73e-02 | 3.89e-04 | 1.90e-02 | 1.41e-04 |
| probTopbWev | 1.34e-01 | 4.01e-04 | 1.39e-01 | 2.76e-04 | 1.44e-02 | 3.15e-05 |
| probTopbWmv | 1.22e-01 | 2.50e-04 | 1.12e-01 | 1.52e-04 | 1.09e-02 | 2.08e-05 |
| probTopbWtauhv | 1.71e-01 | 3.25e-04 | 9.54e-02 | 2.18e-04 | 1.45e-02 | 2.50e-05 |
| probQCD | 2.04e-01 | 5.23e-03 | 1.99e-01 | 3.32e-03 | 3.11e-02 | 7.55e-04 |
| massCorrX2p | 3.73e+00 | 9.31e-03 | 4.02e+00 | 4.99e-03 | 2.17e-01 | 1.11e-03 |
| massCorrGeneric | 4.61e+00 | 6.07e-03 | 3.38e+00 | 3.34e-03 | 7.38e-02 | 4.53e-04 |
| probWithMassTopvsQCD | 2.91e-01 | 5.15e-03 | 1.95e-01 | 2.31e-03 | 4.27e-02 | 3.55e-04 |
| probWithMassWvsQCD | 3.60e-01 | 8.21e-03 | 2.25e-01 | 3.51e-03 | 3.54e-02 | 5.51e-04 |
| probWithMassZvsQCD | 5.15e-01 | 8.32e-03 | 3.69e-01 | 3.52e-03 | 4.53e-02 | 5.46e-04 |
| 256 hidden neurons | 1.33e-01 | 1.19e-03 | 1.11e-01 | 4.73e-04 | 1.20e-02 | 8.09e-05 |

Fraction of jets whose largest probability change exceeds a threshold:

| model | > 0.01 | > 0.05 | > 0.1 | > 0.5 |
|---|---|---|---|---|
| model_int8.onnx | 5.96e-01 | 7.77e-02 | 8.55e-03 | 1.52e-05 |
| model_int8_conservative.onnx | 3.71e-01 | 8.64e-03 | 6.82e-04 | 0.00e+00 |
| model_fp16.onnx | 1.83e-02 | 0.00e+00 | 0.00e+00 | 0.00e+00 |

Mean |Δ| of the hidden neurons relative to their average FP32 standard deviation: model_int8.onnx 6.3e-02, model_int8_conservative.onnx 2.5e-02, model_fp16.onnx 4.3e-03.

**Tagging performance.** Rejection = 1/ε_B. QCD is unweighted across the 10 pT bins. Truth: Xbb/Xcc/Xqq = H→bb/cc/qq labels (17/18/20); top = bWqq (0–1); W = W(qq) from top (10–11) plus X→qq/cs with 65 < m_gen < 95 GeV. Scores: probX/(probX+probQCD) for X; probWithMassTop/WvsQCD for top/W. ">N" means no QCD jet passes.

| tagger | n sig/bkg | AUC FP32 | AUC model_int8.onnx | AUC model_int8_conservative.onnx | AUC model_fp16.onnx | rej@ε_S=0.3 FP32 | model_int8.onnx | model_int8_conservative.onnx | model_fp16.onnx | rej@ε_S=0.5 FP32 | model_int8.onnx | model_int8_conservative.onnx | model_fp16.onnx |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Xbb vs QCD | 1624/30000 | 0.99536 | 0.99536 (+2.2e-06) | 0.99536 (-6.0e-06) | 0.99537 (+8.6e-06) | 15000.0 | 15000.0 | 15000.0 | 15000.0 | 2307.7 | 2500.0 | 2307.7 | 2142.9 |
| Xcc vs QCD | 1678/30000 | 0.96578 | 0.96579 (+1.1e-05) | 0.96578 (+7.7e-07) | 0.96577 (-1.4e-05) | 2142.9 | 2307.7 | 2000.0 | 2142.9 | 283.0 | 275.2 (-2.8%) | 272.7 (-3.6%) | 272.7 (-3.6%) |
| Xqq vs QCD | 1597/30000 | 0.93409 | 0.93437 (+2.8e-04) | 0.93419 (+9.7e-05) | 0.93406 (-2.6e-05) | 315.8 | 303.0 (-4.0%) | 306.1 (-3.1%) | 322.6 (+2.2%) | 78.1 | 78.3 (+0.3%) | 77.9 (-0.3%) | 78.3 (+0.3%) |
| Top vs QCD | 2049/30000 | 0.92775 | 0.92732 (-4.2e-04) | 0.92754 (-2.1e-04) | 0.92780 (+5.4e-05) | 789.5 | 750.0 | 731.7 | 789.5 | 123.5 | 127.7 (+3.4%) | 126.1 (+2.1%) | 124.0 (+0.4%) |
| W vs QCD | 657/30000 | 0.95694 | 0.95696 (+2.4e-05) | 0.95687 (-6.8e-05) | 0.95695 (+8.7e-06) | 909.1 | 1071.4 | 909.1 | 978.5 | 185.2 | 184.0 (-0.6%) | 185.2 (+0.0%) | 186.3 (+0.6%) |

Rejection changes of 3–4% are at the statistical floor of this set: where they are quoted, only about 50–80 QCD jets pass. FP16, whose per-jet changes are about 10× smaller than INT8's, moves Xcc rejection at ε_S=0.5 by the same −3.6%.

**Mass regression.** Response = m_reg / m_true, where m_reg = massCorr × fj_mass and m_true comes from the training targets. Resolution = half the 16–84% width / median. The QCD rows are informational (broad responses) and are not used in the agreement test.

| regression \| category | n | median FP32 | resolution FP32 | median model_int8.onnx | resolution model_int8.onnx | median model_int8_conservative.onnx | resolution model_int8_conservative.onnx | median model_fp16.onnx | resolution model_fp16.onnx |
|---|---|---|---|---|---|---|---|---|---|
| X2p \| X->2 prong (labels 17-24) | 13685 | 1.0147 | 0.1021 | 1.0146 | 0.1025 (+0.5%) | 1.0147 | 0.1018 (-0.2%) | 1.0147 | 0.1019 (-0.2%) |
| X2p \| top bWqq | 2049 | 1.2085 | 0.7754 | 1.2086 | 0.7779 (+0.3%) | 1.2072 | 0.7704 (-0.6%) | 1.2083 | 0.7754 (+0.0%) |
| X2p \| W(qq) from top | 177 | 0.5235 | 0.3750 | 0.5223 | 0.3736 (-0.4%) | 0.5227 | 0.3777 (+0.7%) | 0.5230 | 0.3765 (+0.4%) |
| X2p \| QCD | 17396 | 1.3170 | 0.9304 | 1.3158 | 0.9262 (-0.4%) | 1.3144 | 0.9252 (-0.6%) | 1.3179 | 0.9328 (+0.3%) |
| Generic \| X->2 prong (labels 17-24) | 13685 | 0.9962 | 0.1109 | 0.9963 | 0.1114 (+0.5%) | 0.9961 | 0.1110 (+0.1%) | 0.9962 | 0.1109 (+0.1%) |
| Generic \| top bWqq | 2049 | 1.0441 | 0.3886 | 1.0446 | 0.3894 (+0.2%) | 1.0448 | 0.3923 (+1.0%) | 1.0443 | 0.3894 (+0.2%) |
| Generic \| W(qq) from top | 177 | 1.1107 | 0.3514 | 1.1080 | 0.3509 (-0.2%) | 1.1091 | 0.3538 (+0.7%) | 1.1102 | 0.3524 (+0.3%) |
| Generic \| QCD | 17382 | 1.0329 | 0.2506 | 1.0334 | 0.2542 (+1.4%) | 1.0324 | 0.2510 (+0.1%) | 1.0327 | 0.2507 (+0.0%) |

## 5. Performance

ONNX Runtime 1.32.0 on Apple M5 Max. Available EPs: CoreMLExecutionProvider, AzureExecutionProvider, CPUExecutionProvider.

Not run (no GPU on this machine): cuda, tensorrt. Run `quantize_gloparts.py bench --providers cuda tensorrt` on a GPU node.

CPU rows are shown for 1 and 6 thread(s). Runs with all 18 cores (6 performance + 12 efficiency) gave erratic timings on this shared laptop (p90 up to 4× the median); they are kept in `work/results.json`.

FP32 and INT8 sessions are timed in interleaved rounds for each configuration, so background load and thermal drift hit both equally. Absolute numbers still vary by about ±10% between runs on this shared laptop (more at max length and batch 64); the p50 INT8/FP32 ratios reproduced within a few percent across two runs.
Median latency per batch [ms] / throughput [jets/s]. "max" pads every jet to the maximum cpf/npf/sv lengths (90/60/10); "p50" uses the median held-out multiplicity (29/17/2), clipped to [min_length, max_length].

| EP | lengths | threads | batch | model.onnx | model_int8.onnx | model_int8_conservative.onnx | INT8 speed-up |
|---|---|---|---|---|---|---|---|
| cpu | max | 1 | 1 | 27.47 / 36 | 36.81 / 27 | 36.21 / 28 | 0.75× |
| cpu | max | 1 | 4 | 124.86 / 32 | 162.75 / 25 | 161.09 / 25 | 0.77× |
| cpu | max | 1 | 64 | 2018.11 / 32 | 2645.02 / 24 | 2615.13 / 24 | 0.76× |
| cpu | max | 6 | 1 | 13.48 / 74 | 14.69 / 68 | 14.92 / 67 | 0.92× |
| cpu | max | 6 | 4 | 50.06 / 80 | 53.81 / 74 | 53.27 / 75 | 0.93× |
| cpu | max | 6 | 64 | 621.12 / 103 | 1000.62 / 64 | 793.20 / 81 | 0.62× |
| cpu | p50 | 1 | 1 | 4.45 / 225 | 5.93 / 169 | 5.86 / 171 | 0.75× |
| cpu | p50 | 1 | 4 | 15.30 / 261 | 22.71 / 176 | 22.29 / 179 | 0.67× |
| cpu | p50 | 1 | 64 | 236.33 / 271 | 356.83 / 179 | 371.46 / 172 | 0.66× |
| cpu | p50 | 6 | 1 | 3.27 / 306 | 2.96 / 338 | 3.00 / 333 | 1.10× |
| cpu | p50 | 6 | 4 | 8.11 / 493 | 8.31 / 481 | 8.30 / 482 | 0.98× |
| cpu | p50 | 6 | 64 | 97.64 / 655 | 108.56 / 590 | 105.55 / 606 | 0.90× |

Kernel time by op type [ms per batch, max-length inputs], FP32 vs INT8 (profiled back to back). The ops left in FP32 cost the same in both models. All MatMul work, including the INT8 QLinearMatMul, the remaining FP32 MatMuls and Q/DQ, takes 10.1 ms (INT8) vs 4.2 ms (FP32) at batch 1 / 1 thread(s); 191.2 ms (INT8) vs 163.1 ms (FP32) at batch 64 / 6 thread(s). On this CPU the FP32 GEMMs run on the SME2 matrix units (KleidiAI kernels in MLAS), while the S8S8 integer GEMMs use NEON SDOT. With the pair-embedding Conv/GELU (about 30%) and LayerNorm unquantized by design, INT8 cannot win on this CPU. Other hardware is estimated below.

| op type | FP32 b1/1t | INT8 b1/1t | FP32 b64/6t | INT8 b64/6t |
|---|---|---|---|---|
| QLinearMatMul | 0.0 | 7.7 | 0.0 | 111.7 |
| Gelu | 4.1 | 4.0 | 56.2 | 56.8 |
| LayerNormalization | 3.3 | 3.3 | 39.2 | 40.3 |
| Conv | 1.7 | 1.6 | 69.6 | 73.0 |
| MatMul | 4.2 | 1.6 | 163.1 | 44.3 |
| Add | 1.6 | 1.6 | 33.2 | 35.7 |
| Softmax | 1.3 | 1.3 | 20.6 | 21.1 |
| Mul | 0.5 | 0.6 | 12.1 | 13.7 |
| Transpose | 0.6 | 0.6 | 41.3 | 43.7 |
| DequantizeLinear | 0.0 | 0.5 | 0.0 | 30.4 |
| **wall time per batch** | 20.1 | 26.5 | 462.2 | 506.0 |

**Other hardware (estimate, not measured).** INT8 speeds up only the quantized MatMuls. Their FP32 time is the FP32 MatMul time minus the MatMul time left in the INT8 model (attention QKᵀ/PV and the FP32 fallback layers run in both). If they are a fraction f of the FP32 time and INT8 makes them k times faster with free Q/DQ, the end-to-end speed-up is at most 1 / ((1 − f) + f/k):

| profile (max-length inputs) | quantized MatMuls, FP32 [ms] | f (share of FP32 wall time) | INT8 cost here (QLinearMatMul + Q/DQ) [ms] | ceiling, k = ∞ | k = 3 |
|---|---|---|---|---|---|
| batch 1 / 1 thread(s) | 2.5 | 12.6% | 8.5 (3.4× the FP32 time) | 1.14× | 1.09× |
| batch 64 / 6 thread(s) | 119.1 | 25.8% | 146.9 (1.2× the FP32 time) | 1.35× | 1.21× |

CMSSW evaluates a few jets per event on one thread per stream, which is the batch-1 row and the lowest ceiling. These shares are measured where the FP32 GEMMs are unusually fast (SME2). On CPUs without FP32 matrix units f is larger and so is the ceiling: f = 40% and k = 3 would give 1.36×.

| hardware | INT8 GEMM path in ONNX Runtime | expected for model_int8.onnx |
|---|---|---|
| Apple M4/M5 (Apple M5 Max here) | FP32 on SME2 (KleidiAI), INT8 on NEON SDOT | slower: measured 0.62–1.10× FP32 speed |
| Apple M1–M3; ARM servers without SME (Graviton 3/4, Grace) | INT8 SDOT/I8MM vs FP32 NEON FMA | INT8 GEMMs faster than FP32; small end-to-end gain likely |
| x86 without VNNI (AMD Zen 2/3; Intel Skylake-SP and older) | VPMADDUBSW, 16-bit intermediate sums | little or no gain; the 16-bit sums can saturate (ORT docs warn of accuracy loss), so re-run `validate` |
| x86 with AVX-512 VNNI or AVX-VNNI (Intel Cascade Lake, Ice Lake, Alder Lake and later; AMD Zen 4/5) | VPDPBUSD | most likely CPU gain, mainly at large batch |
| x86 with AMX (Intel Sapphire Rapids and later) | AMX-INT8 tiles; FP32 GEMMs stay on AVX-512 | largest GEMM speed-up, still capped by f |
| NVIDIA GPU, CUDA EP | none for QDQ models: Q/DQ kernels plus FP32 MatMul (ORT runs INT8 on GPU through TensorRT) | slower than FP32; use model_fp16.onnx |
| NVIDIA GPU, TensorRT EP | INT8 tensor cores (explicit QDQ) | compare with TensorRT FP16, not FP32: modest gain at large batch, little at a few jets per event |

The INT8 file is still 2.5× smaller than FP32, which can matter on its own. For CPU deployment, keep FP32 unless a benchmark on the target nodes shows a gain; on GPU, use FP16, and INT8 with TensorRT only if FP16 is not fast enough. To check a node: `lscpu | grep -o 'avx512_vnni\|avx_vnni\|amx_int8' | sort -u`, then `quantize_gloparts.py bench --providers cpu cuda tensorrt`. Without `work/test.npz` the bench uses synthetic max-length jets, so the p50 rows repeat the max rows.

| file | size [MB] |
|---|---|
| model.onnx | 63.2 |
| model_fp16.onnx | 34.8 |
| model_int8.onnx | 25.5 |
| model_int8_conservative.onnx | 27.9 |

## 6. FP16 model

Made with `onnxconverter_common.float16` and `keep_io_types=True`. Softmax and Log stay in FP32 by op type, and 306 LayerNorm nodes stay in FP32 by name. The 159 pair-feature nodes also stay in FP32: the pair features need E², which overflows FP16 above 256 GeV. The 180 output-head nodes (head Gemms, Softmax, probWithMass ratios) stay in FP32 too. Without that, 14 of 66k jets (leptonic tops, H→μμ) change a probWithMass…vsQCD output by more than 0.5, because both small probabilities underflow in FP16.

## 7. Notes

- **Which model this is.** `model.onnx` has 10 particle-attention blocks plus 2 class-attention blocks (12 attention blocks in total), a 2048-wide classifier with 381 outputs, and an outer 259→256→256→28 head that also takes `jet_features`. That matches the "final model" in `cmd_stage3.md` (24.10.12): the v3beta4.1 backbone (`-o num_layers 10`) plus the nonMD head fine-tuned with `scripts/aux/train_GloParT_v3beta4_nonMD.sh`.
- **Data config.** The backbone yaml (`../weaver/data_new/inclv10/ak8_MD_inclv10beta4_ul_manual.yaml`) has no `jet_features`. That group (`fj_pt_log`, `fj_mass_log`, `fj_eta`) and its two `new_variables` come from the head's fine-tune yaml (`../weaver/data_new/inclv10_aux/ak8_MD_inclv10_nonmd_witheta_manual.yaml`). The nine particle input groups are identical in both yamls. `fj_gen_pid` and `fj_gendau1_pid` are missing from the v8 ntuples and are zero-filled, as weaver's `fileio._read_root` used to do. They only enter label definitions.
- **quant_pre_process** runs with `skip_symbolic_shape=True`. Symbolic shape inference asserts on a runtime-shaped Reshape in the exported graph. Run after constant folding, it mis-merges the shapes of the two squeeze-if-dim-is-1 `If` nodes and writes an unloadable model. The pre-processed FP32 model reproduces `model.onnx` bit for bit.
- **Two onnxruntime 1.32 quirks.** (1) `MatMulConstBOnly` is ignored in QDQ format (only the QOperator quantizer reads it), so the 28 attention QKᵀ/PV MatMuls are excluded by name unless requested. (2) With `CalibMaxIntermediateOutputs`, the MinMax calibrator drops buffered batches without merging their ranges, and the histogram calibrators stack all batches with `np.asarray`. That fails for multiplicity-trimmed batches. Calibration therefore uses `CalibStridedMinMax=1`: one `collect_data` call per batch, with ranges and histograms merged across calls, for all three methods.
- **SmoothQuant** is implemented in the script. ORT's `extra_options={"SmoothQuant": True}` imports `neural_compressor.adaptor.ox_utils`, which only exists in neural-compressor 2.x, and that pins numpy 1.26 (incompatible with this environment). The scales are folded exactly into the LayerNorm gamma/beta (qkv, fc1, fc1_g) and into the fc1 columns that feed the SwiGLU product (fc2). out_proj gets an explicit Mul. The script checks that the rewritten FP32 model reproduces the original.
- **FP16 converter fixes.** onnxconverter_common 1.16 needed three fixes to give a correct model. (1) Small initializers shared by FP32 and FP16 nodes are duplicated per consumer first. (2) The 15 `Cast(to=FLOAT)` nodes are blocked, because the converter retypes their outputs to FP16 without changing `to`. (3) It casts every graph input, and every output of a blocked node, to FP16 and back before the next blocked node. That rounds the 4-vector inputs and every tensor inside LayerNorm and the pair features to FP16. The script removes 348 such round-trip Casts afterwards. Without (3), the mean |Δp| is about 0.03.
- **TensorRT compatibility.** The INT8 model uses only standard ONNX QuantizeLinear/DequantizeLinear with zero point 0 (symmetric S8 activations and weights) and per-channel weight scales on the output-channel axis. That is the explicit-quantization form TensorRT consumes. It was not run on a GPU here.

## 8. Reproduce

```bash
cd quant
uv venv --python 3.12 .venv && VIRTUAL_ENV=$PWD/.venv uv pip install onnx onnxruntime onnxconverter-common numpy scipy scikit-learn pandas uproot awkward vector pyyaml tqdm lz4 xxhash numba torch xrootd fsspec-xrootd
.venv/bin/python fetch_gloparts_data.py          # 16 dnnTuples from EOS (needs a CERN Kerberos ticket)
.venv/bin/python quantize_gloparts.py all          # about 1 h on an M5 Max; trials are cached in work/
# on a GPU node with onnxruntime-gpu (TensorRT EP):
python quantize_gloparts.py bench --providers cuda tensorrt
```

