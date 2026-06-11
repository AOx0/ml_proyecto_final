# JEPA-like Architectures for Low-Dimensional Datasets: Research Survey

This note documents research papers where Joint-Embedding Predictive Architecture (JEPA) or JEPA-like (contrastive/predictive latent-space SSL) methods are applied to low-dimensional, non-image datasets such as tabular data, time series, trajectories, and medical signals.

## Core JEPA Papers for Low-Dim Data

### 1. T-JEPA: Augmentation-Free Self-Supervised Learning for Tabular Data (ICLR 2025)
- **Authors**: Hugo Thimonier, Jose Lucas De Melo Costa, Fabrice Popineau, Arpad Rimmel, Bich-Lien DOAN
- **arXiv**: https://arxiv.org/abs/2410.05016
- **OpenReview**: https://openreview.net/forum?id=gx3LMRB15C
- **ICLR 2025**: https://iclr.cc/virtual/2025/poster/28793
- **PDF**: https://proceedings.iclr.cc/paper_files/paper/2025/file/93f01c8d9b355d7bbe3f353b44ccde66-Paper-Conference.pdf
- **GitHub**: https://github.com/jose-melo/t-jepa
- **KEY CONTRIBUTION**: First direct adaptation of JEPA to tabular data. Feature-level masking instead of patch masking. Predicts latent representation of one feature subset from another within the same sample. No augmentations needed. Introduces regularization tokens to prevent collapse in structured data.
- **DATASETS**: Adult (AD), Helena (HE), Jannis (JA), ALOI (AL), California Housing (CA), Higgs (HI)
- **RESULTS**: T-JEPA improved MLP by avg 6.8% (classification), DCNv2 by 7.5%, ResNet by 17.9% RMSE reduction on California Housing. ResNet+T-JEPA outperforms GBDT on most datasets.
- **ARCHITECTURE**: Context encoder + EMA target encoder + predictor module. Feature subsets as context/target partitions. Regularization tokens appended to prevent representation collapse.

### 2. Var-JEPA / Var-T-JEPA: A Variational Formulation of the Joint-Embedding Predictive Architecture (ICML 2026)
- **Authors**: Moritz Goegl + 1 other
- **arXiv**: https://arxiv.org/abs/2603.20111
- **HTML**: https://arxiv.org/html/2603.20111
- **ICML 2026 Poster**: https://icml.cc/virtual/2026/poster/61472
- **KEY CONTRIBUTION**: Reframes JEPA as a deterministic specialization of a coupled latent-variable model. Derives Variational JEPA optimizing a single ELBO, eliminating need for heuristic anti-collapse regularizers (EMA, VicReg). Enables principled uncertainty quantification. Var-T-JEPA for tabular data consistently improves over T-JEPA.
- **DATASETS**: Adult, Covertype, Electricity, Credit Card, Bank Marketing, MNIST (as tabular), synthetic SIM
- **RESULTS**: Var-T-JEPA produces competitive embeddings, consistently improves over T-JEPA, supports selective prediction based on estimated latent uncertainty.

### 3. ECG-JEPA: Learning General Representation of 12-Lead Electrocardiogram with a Joint-Embedding Predictive Architecture (arXiv 2024)
- **Author**: Sehun Kim
- **arXiv**: https://arxiv.org/abs/2410.08559
- **OpenReview**: https://openreview.net/forum?id=dkemJJT2Y2
- **GitHub**: https://github.com/sehunfromdaegu/ECG_JEPA
- **KEY CONTRIBUTION**: Adapts JEPA to 12-lead ECG signals (low-dimensional time series). Introduces Cross-Pattern Attention (CroPA), a specialized masked attention for multi-lead ECG. Predicts masked patches in latent space, avoiding reconstruction of noisy raw signals. Trained on ~180k samples from multiple open ECG datasets.
- **RESULTS**: State-of-the-art on ECG classification and feature prediction (heart rate, QRS duration). Outperforms existing SSL methods (CMSC, CPC, MTAE, MLAE, ST-MEM). Trained 100 epochs on single RTX 3090 (~22h).

### 4. Self-Supervised Pre-Training with Joint-Embedding Predictive Architecture Boosts ECG Classification Performance (arXiv 2024)
- **arXiv**: https://arxiv.org/abs/2410.13867
- **KEY CONTRIBUTION**: Independent ECG-JEPA work showing JEPA pre-training boosts ECG classification. Complementary to ECG-JEPA above.

### 5. JEPA for RL: Investigating Joint-Embedding Predictive Architectures for Reinforcement Learning (ESANN 2025)
- **Authors**: Tristan Kenneweg, Philip Kenneweg, Barbara Hammer (Bielefeld University)
- **arXiv**: https://arxiv.org/abs/2504.16591
- **PDF**: https://www.esann.org/sites/default/files/proceedings/2025/ES2025-19.pdf
- **KEY CONTRIBUTION**: Adapts JEPA to RL from images where the underlying state is low-dimensional (e.g., Cart Pole has 4-dim true state but 720k-dim image input). Uses ViT encoder with temporal positional encoding. Learnable classification token produces d_emb=64 embeddings. Shallow 2-layer MLP predictor. Action-conditioned prediction. Shows collapse prevention via actor-critic gradient backprop or variance regularization.
- **RESULTS**: Best performance combining JEPA loss + RL gradients. JEPA alone collapses without regularization. With variance regularization, learns informative representations without RL gradients but slower.

### 6. T-JEPA (Trajectory): A Joint-Embedding Predictive Architecture for Trajectory Similarity Computation (arXiv 2024)
- **arXiv**: https://arxiv.org/abs/2406.12913
- **KEY CONTRIBUTION**: Adapts JEPA to trajectory data (low-dimensional spatiotemporal sequences). AdjFuse module with sliding kernel for spatial contextual information. Robust to low and irregularly sampled mobility patterns.
- **RESULTS**: Outperforms baselines on 4/5 trajectory datasets (Porto, T-Drive, TKY, NYC).

### 7. S-JEPA: Towards Seamless Cross-Dataset Transfer Through Dynamic Spatial Attention (2024)
- **arXiv**: https://arxiv.org/abs/2403.11772
- **KEY CONTRIBUTION**: Signal-JEPA for EEG analysis. Dynamic spatial attention for cross-dataset transfer. Applied to brain signal data.

## Related Pre-JEPA SSL Methods for Low-Dim/Tabular Data

### 8. SubTab: Subsetting Features of Tabular Data for Self-Supervised Representation Learning (NeurIPS 2021)
- **Authors**: Talip Ucar, Ehsan Hajiramezanali, Lindsay Edwards
- **arXiv**: https://arxiv.org/abs/2110.04361
- **PDF**: https://papers.neurips.cc/paper/2021/file/9c8661befae6dbcd08304dbf4dcaf0db-Paper.pdf
- **KEY CONTRIBUTION**: Divides features into overlapping subsets (conceptually similar to T-JEPA feature masking). Multi-view representation learning via reconstruction + contrastive + distance losses. Predecessor to JEPA-style feature-masking for tabular data.
- **DATASETS**: MNIST (tabular), TCGA, Obesity, Income, Blog

### 9. VIME: Extending the Success of Self- and Semi-supervised Learning to Tabular Domain (NeurIPS 2020)
- **Authors**: Jinsung Yoon, Yao Zhang, James Jordon, Mihaela van der Schaar
- **KEY CONTRIBUTION**: Mask-based corruption + dual pretext tasks (mask estimation + data reconstruction). Early self-supervised method for tabular data.

### 10. SCARF: Self-Supervised Contrastive Learning for Tabular Data (ICLR 2022)
- **Authors**: Dara Bahri, Heinrich Jiang, Yi Tay, Donald Metzler
- **KEY CONTRIBUTION**: Contrastive learning with feature-level corruption (swap noise) for tabular data. No masking or latent prediction.

### 11. ReConTab: Regularized Contrastive Representation Learning for Tabular Data (2023)
- **arXiv**: https://arxiv.org/abs/2310.18541
- **OpenReview**: https://openreview.net/pdf?id=uzVCoZSfly
- **KEY CONTRIBUTION**: Self- and semi-supervised framework combining regularization with contrastive learning for tabular data. Feature corruption process for augmentation.

### 12. ICE-T: Interactions-aware Cross-column Contrastive Embedding for Heterogeneous Tabular Datasets (2024)
- **OpenReview**: https://openreview.net/pdf?id=ny1XtbcGNV
- **KEY CONTRIBUTION**: Cross-column contrastive embedding capturing feature interactions in tabular data.

## Variational JEPA Extensions (Theoretical)

### 13. VJEPA: Variational Joint Embedding Predictive Architectures as Probabilistic World Models (2026)
- **Author**: Yongchao Huang
- **arXiv**: https://arxiv.org/abs/2601.14354
- **KEY CONTRIBUTION**: Probabilistic generalization of JEPA. Learns predictive distribution over future latent states via variational objective. Formal guarantees for collapse avoidance. Bayesian JEPA (BJEPA) for zero-shot task transfer. Theoretical rather than focused on low-dim data, but relevant to understanding JEPA's probabilistic structure.

## Key Themes

- Feature-level masking (not patch masking) is the critical adaptation for tabular/low-dim data
- Regularization tokens (T-JEPA) or variance regularization (JEPA for RL) prevent collapse in structured data
- Augmentation-free design is a major advantage of JEPA over contrastive methods for tabular data
- ECG/EEG signals benefit from JEPA's ability to ignore noise and focus on semantic latent structure
- Trajectory data benefits from JEPA's robustness to irregular sampling
- The variational formulation (Var-JEPA) unifies heuristic anti-collapse methods under a principled ELBO
