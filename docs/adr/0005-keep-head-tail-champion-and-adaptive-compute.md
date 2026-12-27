---
status: accepted
---

# Retain Head-Tail Champion, Carry Forward LC 95/1998 Chunking Insights, and Adopt Hardware-Adaptive Compute Profiles

`FEAT-006` tested whether segmenting pre-sanction `MP -> PLV/RDF` texts along the inline LC 95/1998 hierarchy (`Artigo > Parágrafo > Inciso > Alínea`) and aggregating chunk-level logit margins (`topk`, `k=3`) improves holdout veto prediction over the 512-token `Head-Tail` window under the `ADR-0004` chronological split (`2024–2026`, `n=64`, `10` vetoes, `B=2000` stratified bootstrap, frozen $\tau^*$ from `internal_val`). All three arms ran sequentially in a single cloud CUDA GPU session (`max peak_cuda_vram_mb = 2757.08 MB < 3800 MB`, no `--register-model`):

- **`Head-Tail` *(same-session reference)*** ($\tau^* = 0.54$, Epoch 2): `Macro-F1 = 0.8061` `[0.643, 0.935]`, `PR-AUC = 0.6480` `[0.462, 0.956]`, `Recall = 0.60`, `Precision = 0.750` (`6 TP / 2 FP / 4 FN / 52 TN`).
- **`structural + topk(k=3)` *(primary)*** ($\tau^* = 0.60$, Epoch 1): `Macro-F1 = 0.7003` `[0.550, 0.857]`, `PR-AUC = 0.8850` `[0.732, 1.000]`, `Recall = 0.30`, `Precision = 1.000` (`3 TP / 0 FP / 7 FN / 54 TN`).
- **`fixed_window + topk(k=3)` *(control)*** ($\tau^* = 0.81$, Epoch 1): `Macro-F1 = 0.7857` `[0.615, 0.935]`, `PR-AUC = 0.8042` `[0.605, 0.983]`, `Recall = 0.50`, `Precision = 0.833` (`5 TP / 1 FP / 5 FN / 53 TN`).
- **`TF-IDF + LR` *(ref from `ADR-0004`)*** ($\tau^* = 0.58$): `Macro-F1 = 0.8145` `[0.695, 0.921]`, `PR-AUC = 0.6686` `[0.479, 0.949]`, `Recall = 0.80`.

Paired holdout comparisons (`compare_variant_reports`) show **no statistical evidence of Macro-F1 improvement at frozen $\tau^*$** (`structural + topk3` vs same-session `head_tail`: $\Delta = -0.1057$ `[-0.2930, +0.0482]`, McNemar `p = 1.000`; vs `fixed_window + topk3`: $\Delta = -0.0854$ `[-0.2588, +0.0337]`, `p = 1.000`; vs `TF-IDF + LR`: $\Delta = -0.1142$ `[-0.3290, +0.0567]`, `p = 1.000`).

We therefore adopt three decisions:

1. **Retain `Head-Tail` Serving Champion**: Keep `legislabert-veto` `v1` `@champion` and the offline serving stack (ADR-0001, ADR-0003) unchanged. Do not expand v2 serving or the MLflow Model Registry to chunked inference on the strength of a neutral/negative primary-metric result (`D8`).
2. **Carry Forward Chunking & Ranking Diagnostics to v3 (`LegislaJabutis-BR`)**: Although both chunked arms early-stopped at Epoch 1 under noisy inherited document-level labels, threshold-free ranking improved substantially (`PR-AUC = 0.8850` for `structural + topk3` and `0.8042` for `fixed_window + topk3` vs `0.6686` `TF-IDF + LR` and `0.6480` `head_tail`), with `structural + topk3` reaching `1.000` precision (`0 FP`, `7 FN`) under conservative frozen $\tau^*$ transfer across temporal prior shift (`25.3% -> 15.6%`). Reuse `src/chunking.py` (LC 95/1998 inline segmenter, `0/4015` truncations) directly in v3 Phase 2 while transitioning from inherited document labels to device-level supervision and `PR-AUC`-anchored evaluation.
3. **Adopt Hardware-Adaptive Compute Profiles**: Standardize VRAM- and CPU-tier execution defaults in `docs/agents/ml-engineering.md` (`<= 4 GB` constrained CUDA tier vs `>= 12 GB` standard/cloud CUDA tier, preserving $B_{\text{effective}}$, `learning_rate`, and `seed=42`, while adopting pre-tokenization, dynamic batch padding, and `DataLoader` worker pinning in future v3 training modules). Existing `src/train_legislabl_bert.py` remains untouched in `FEAT-006` (`I8`).
