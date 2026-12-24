---
status: accepted
---

# Replace Fixed FEAT-001 Thresholds with Pre-Sanction Holdout Benchmarks and a 3-Layer Registry Gate

We supersede the legacy `FEAT-001` fixed validation gates (`Macro-F1 >= 0.90`, `Recall >= 0.85`), which were measured on a random-split, post-sanction corpus where `39/40` positive statutes contained literal `(VETADO)` publication stamps. Evaluation claims and model promotions are now anchored on the deduplicated pre-sanction `MP -> PLV/RDF` corpus (`2015–2026`, `410` unique converted MPs, `155` vetoes, `0` duplicates, `0` veto-positive post-sanction markers) under a strict chronological holdout ordered by conversion date (`train: 2015–2021`, `n=267`, `125` vetoes; `internal_val: 2022–2023`, `n=79`, `20` vetoes; `holdout: 2024–2026`, `n=64`, `10` vetoes, `15.6%` prevalence). All models fit strictly on `train`, tune their frozen decision threshold $\tau^*$ on `internal_val` to counter temporal prior shift (`46.8% -> 25.3% -> 15.6%`), and score the untouched holdout once with stratified bootstrap 95% CIs (`B=2000`):

- **`Dummy`** ($\tau^* = 0.50$): `Macro-F1 = 0.4576` `[0.458, 0.458]`, `PR-AUC = 0.1563`, `Recall = 0.00`.
- **`TF-IDF + LR`** ($\tau^* = 0.58$): `Macro-F1 = 0.8145` `[0.695, 0.921]`, `PR-AUC = 0.6686`, `Recall = 0.80`.
- **`Random Forest`** ($\tau^* = 0.60$): `Macro-F1 = 0.7085` `[0.561, 0.845]`, `PR-AUC = 0.5785`, `Recall = 0.60`.
- **`LegislaBERT`** ($\tau^* = 0.61$, Epoch 3 via `val_loss` early stopping, `Peak CUDA VRAM = 2758.12 MB` under the 4 GB VRAM ceiling): `Macro-F1 = 0.7414` `[0.585, 0.898]`, `PR-AUC = 0.6229`, `Recall = 0.50`.

Paired holdout comparisons prove `LegislaBERT` is statistically superior to `Dummy` ($\Delta\text{Macro-F1} = +0.2838$ `[+0.1270, +0.4406]`), while remaining at statistical parity with `TF-IDF + LR` ($\Delta = -0.0731$ `[-0.2455, +0.0720]`, McNemar `p = 1.000`, `strict_beats_tfidf = false`) and `Random Forest` ($\Delta = +0.0329$ `[-0.1666, +0.2232]`, McNemar `p = 0.508`, `strict_beats_rf = false`). Error analysis reveals the structural root cause: `100%` of holdout veto positives (`10/10`) and `100%` of errors (`3 FP + 5 FN`) fall in MPs exceeding `2048` tokens, and `57/64` (`89.1%`) holdout documents are truncated by the 512-token `Head-Tail` window, whereas `TF-IDF + LR` ingests the full text. This empirically justifies prioritizing LC 95/1998 hierarchical article-level chunking in v3 over further hyperparameter tuning on 512-token truncation.

For local governance (`sqlite:///mlflow.db`, offline serving preserved per ADR-0001), candidate promotion from `@candidate` to `@champion` now passes through a deterministic **3-layer analytical gate**: (1) technical serving parity (`max_abs_score_diff <= 1e-3`, `abs_diff_macro_f1 <= 0.002`), (2) holdout analytical sanity (`CI_95%(Δ vs Dummy).ci_low > 0`, `recall_pos > 0`, `pr_auc > prevalence`), and (3) non-inferiority (`CI_95%(Δ vs tfidf_lr / random_forest).ci_high >= 0` and `holdout_f1_macro >= prior_champion_f1`). Version tags `strict_beats_tfidf` and `strict_beats_rf` prevent overclaiming neural superiority when bootstrap intervals overlap.
