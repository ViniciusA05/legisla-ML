# ML & MLOps Engineering Playbook

Standards for designing, training, and evaluating classical ML and deep learning models in LegislaML.

## 1. First-Principles Mathematical Formulation

- **Latent Space Geometry**: Express embeddings explicitly as vectors $\mathbf{h} \in \mathbb{R}^d$ (with $d = 768$ for BERTimbau). Define similarity operations via inner products $\langle \mathbf{u}, \mathbf{v} \rangle$, $L_2$ norms $\|\mathbf{u}\|_2$, and cosine projections.
- **Multivariable Optimization**: Formulate loss surfaces $\mathcal{L}: \mathbb{R}^P \to \mathbb{R}$, gradients $\nabla_{\boldsymbol{\theta}} \mathcal{L}$, and first/second-moment adaptive updates (`AdamW` with weight decay $\lambda = 0.01$ and gradient norm clipping $\|\mathbf{g}\|_2 \le 1.0$).
- **Class Imbalance Mitigation**: Weight the cross-entropy criterion inversely to class frequency on the training split:
  $$w_c = \frac{N_{\text{total}}}{C \cdot N_c}$$

## 2. Legal Context Window & Tokenization

- **Backbone**: Default to `neuralmind/bert-base-portuguese-cased` (preserving case sensitivity for legal acronyms and proper nouns).
- **Head + Tail Truncation ($L_{\max} = 512$)**: Because self-attention scales as $O(L^2)$, sample long statutes by preserving the first $128$ tokens (head: *ementa* and preliminary scope) and the last $382$ tokens (tail: penalties, revocation, and enforcement clauses), framed by `[CLS]` and `[SEP]`.

## 3. Hardware-Adaptive CUDA & CPU Execution Profiles

Select runtime execution parameters dynamically from detected device capacity (`torch.cuda.get_device_properties(0).total_memory` and `os.cpu_count()`) without hardcoding hardware model names:

| Tier | Physical Batch | Grad Accum | $B_{\text{effective}}$ | DataLoader | Precision & VRAM Target |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Constrained CUDA (`<= 4 GB` VRAM)** | `4` *(or `2` if host reserves shared VRAM)* | `4` *(or `8`)* | `16` | `num_workers=0`, `pin_memory=False` | `fp16` (`autocast("cuda")` + `GradScaler("cuda")`), `peak_cuda_vram_mb < 3800 MB` |
| **Standard / Cloud CUDA (`>= 12 GB` VRAM)** | `8–16` | `2–1` | `16` *(or `32` only when pre-registered)* | `num_workers=min(4, max(1, cpu_count // 2))`, `pin_memory=True`, `persistent_workers=True` | `fp16`/`bf16` mixed precision, target peak VRAM `<= 85%` of available device memory |

### Throughput Optimizations for New Training Pipelines (`v3+`)

- **Pre-tokenization / Dataset Caching**: Tokenize static corpora once per run rather than re-tokenizing on CPU inside `Dataset.__getitem__` on every epoch.
- **Dynamic Batch Padding**: Pad each mini-batch to its local maximum sequence length instead of fixed `512` tokens to eliminate wasted $O(L^2)$ attention FLOPs and activation VRAM.
- **CPU-Only Discipline**: Bound inference/preprocessing threads explicitly (`TORCH_NUM_THREADS`), keep structural/chunking modules stdlib/`numpy`-only (`NFR08`), and avoid redundant Python loops over large corpora.

### Statistical Invariance

- Hardware-adaptive throughput knobs must preserve $B_{\text{effective}}$, `learning_rate`, `seed=42`, and continuous early stopping (`val_loss` / `val_pr_auc`), and must log `peak_cuda_vram_mb` on every GPU run.
- **Determinism**: Seed `random`, `numpy`, and `torch` (`seed=42`) and use chronological or stratified splits per `ADR-0004`.

## 4. Continuous MLOps Tracking (MLflow)

Every training run instruments MLflow under the `legislabl-bert-v2` experiment:

- **Parameters**: Log backbone name, target variable, physical batch size, accumulation steps, effective batch size, learning rate, and computed class weights before epoch 1.
- **Per-Epoch Metrics**: Log `train_loss`, `val_loss`, `val_pr_auc`, `val_f1_macro`, `val_balanced_acc`, `val_precision_veto`, `val_recall_veto`, and `peak_cuda_vram_mb` at each step.
- **Artifact Checkpointing**: Persist and log `models/best_legislabl_bert_<target>.pt` whenever the configured continuous early-stopping metric (`val_loss` or `val_pr_auc`, per `ADR-0004`) improves.
