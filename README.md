# ATRF-Net revision implementation

**Adaptive TabNet–Random Forest Network (ATRF-Net)** | Revised research implementation, not a reconstruction of the unprovided original training script. Based on the supplied Article_Title__23_.pdf and Editor&Reviewer-comments.pdf. No performance values are prefilled or copied from the manuscript. The implementation produces new numerical results only when actual data are supplied and the models are trained.

## 1. Run in Google Colab (recommended)

Open `ATRF_Net_Revised_Implementation.ipynb` in Colab. Select **Runtime → Change runtime type → GPU**. Run cells in order: install dependencies, optionally mount Drive, write the source, set CSV paths, run lightweight tests, and launch experiments. The notebook embeds the complete Python module, so the ZIP is optional for Colab. Set `QUICK=True` only for a connectivity/runtime check; it disables the full experiment configuration (one seed, reduced trees/folds/epochs, reduced robustness evaluation). **Do not report quick-run scores as final results.** Use `QUICK=False` for paper results.

This is a substantial experiment: 5-fold OOF stacking × 3 model seeds × full/ablation variants, plus ten baselines and stress evaluations. Even with GPU, tree ensembles run on CPU and the entire experiment may require multiple sessions. Use a persistent Drive output directory and run datasets separately if necessary. If full data do not fit your RAM, use the explicitly sampled cohort described below and report this limitation. A single run can use `--seeds 42 123 2026`; do not mix runs with different split, sampling, hyperparameter, or mode settings. Start with `--quick`, then allocate enough time for the full run. Install PyTorch appropriate to your runtime; the requirements file does not pin one CUDA build.

## 2. Datasets and folder layout

Download the official feature CSVs from their respective publisher pages, observing access forms, citation requirements and licenses. Do not redistribute dataset archives in the public repository unless the terms allow it. The code deliberately does not download credentials-gated archives or assume a third-party mirror equals the official version.

| Dataset | Role | Official / original source | Input |
|---|---|---|---|
| Malicious Traffic Classification | Original manuscript's cohort, reproduced rather than trusted | https://www.kaggle.com/datasets/holmesamzish/malicious-traffic-classification | CSV file or directory containing matching CSVs with attack_cat; manuscript claims 157,808 rows, 10 classes and 43 features. Check measured counts. |
| UNSW-NB15 | Official-source replacement/verification for the original UNSW-like cohort, NOT a third independent dataset | https://research.unsw.edu.au/projects/unsw-nb15-dataset | UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv (official nominal raw sizes 175,341 and 82,332) |
| CICIDS2017 | Additional dataset 1 | https://www.unb.ca/cic/datasets/ids-2017.html | Extract the official MachineLearningCSV archive; preserve weekday file names for temporal evaluation. |
| CICIoT2023 | Additional dataset 2, newer IoT benchmark | https://www.unb.ca/cic/datasets/iotdataset-2023.html | Extract the official CSV files (not PCAPs) to one directory. |

Example:

```
data/
  original/malicious_traffic.csv
  unsw/UNSW_NB15_training-set.csv
  unsw/UNSW_NB15_testing-set.csv
  cicids2017/Monday-WorkingHours.pcap_ISCX.csv
  cicids2017/... other weekday files ...
  ciciot2023/... part-*.csv ...
```

The Kaggle dataset has the same reported attack categories as UNSW-NB15. Without its actual CSV/lineage it is not possible to establish exact source equivalence. Do not present Kaggle and official UNSW as independent benchmarks. Prefer reporting official UNSW + CICIDS2017 + CICIoT2023 as three distinct sources, and optionally retain Kaggle as a reproducibility audit.

### Label and sampling protocol

- Original/UNSW retain multiclass categories. "Normal"/"Benign"/"BenignTraffic" become Benign; Backdoor/Backdoors are normalized. Other labels are normalized case/whitespace.
- CICIDS2017 uses eight broad classes: Benign, DDoS, DoS, brute force (FTP/SSH Patator), web attack (all Web Attack subclasses), exploitation/infiltration (Heartbleed and Infiltration), bot, port scan. This predeclared aggregation preserves class support; do not compare these figures with 15-class papers without qualification.
- CICIoT2023 uses eight classes: Benign, DDoS, DoS, Mirai, reconnaissance, web attacks, brute force, spoofing; official fine labels are mapped by explicit prefix rules. Unrecognized labels fail rather than silently becoming benign. Do not describe these results as 34-class fine-grained results.
- For CIC datasets only, the default memory-aware protocol loads all CSV files in chunks and retains a deterministic, uniform random priority cohort of up to 300,000 rows **plus up to 500 original rows per rare class** (union, no replacement, no synthetic oversampling). Because the reserve alters prevalence, all scores refer to the measured sampled cohort, not the full original traffic population. Use `--cap 0` for the full CSVs if memory and runtime permit. Original/official UNSW are not capped.
- The loader records raw row counts, raw and grouped label counts, exact file SHA-256 digests, retained class counts and deduplication statistics. Exact duplicate *feature vectors* are retained only once (first occurrence; no label-based filtering). Conflicting label groups are diagnosed, not used to select examples. This is a conservative duplicate-flow proxy, not a guarantee that correlated flows have been separated.
- The official UNSW test partition stays separate. Any exact feature vectors already observed in the official development set are removed from that test partition and counted. Original nominal test size is not the post-filtered evaluation size.
- The code intentionally drops row IDs, direct targets (including UNSW binary label), alternate labels, IPs, raw timestamps, and port identifiers. Schema mismatches fail. Check your actual columns for any extra proxy targets/IDs not listed in the predeclared exclusion list; extend DROP before training if required. No same-entity or session IDs were supplied for a group-based split.

## 3. Model and evaluation

### Splits and leakage prevention

1. Predeclared structural cleaning, duplicate feature vector audit and optional subset construction.
2. Fixed stratified **60% train / 20% validation / 20% test** for the original and both CIC datasets (split seed 42). The official UNSW test file is separately held out and the original institution's training file is split 80/20 into development training and validation. The same test rows and split are used across all models and repeated seeds. The CSV `split_counts.csv` reports the actual class supports and totals, not manuscript placeholders.
3. Missing values: training medians for numeric, modes for categorical; train-only ordinal maps with unseen code -1. Numeric categorical-looking coded protocol columns are blocked from perturbation by feature name. Scaling: RobustScaler-equivalent median and IQR; sensitive numeric features use 10–90% quantile range. Zero IQR falls back to training standard deviation or 1 for constants.
4. Training-only sensitivity: average absolute change in absolute one-vs-rest Pearson correlation under controlled Gaussian perturbations 0.1 training SD. This is invariant to arbitrary numerical label order, unlike the manuscript's encoded-target Pearson correlation. The top quartile (strictly above Q75) of numeric sensitivity uses 10–90 scaling; bottom quartile is robust; the rest neutral. All target-informed quantities are estimated in the fitting subset, never on validation/test.
5. In each OOF fold, split the fold's non-held-out data into a fit subset and an inner early-stopping subset. Fit an independent preprocessor and base models on the fit subset, generate probabilities on the untouched OOF fold. Every OOF row is scored exactly once. Refit the final base models on outer training data with early stopping on outer validation. The RF meta-model is fitted solely on OOF probabilities. No hyperparameters are selected using test performance. Test is evaluated only after model training.

### ATRF-Net

- TabNet: n_d=n_a=64, 6 decision steps, gamma=1.5, 3 shared and 3 independent layers, batch-normalization momentum 0.02; Adam 0.001; 512 batch size; gradient clipping 2; patience 20; maximum 100 epochs; 128 virtual batch size; sparse-mask regularization 0.001.
- Offline adversarial augmentation uses the gradient of TabNet's multiclass loss on **training feature vectors**, within a weighted per-feature bounded region, with epsilon=0.1 training SD. Convex mixing follows x_mix=0.7x+0.3x_adv; class-weighted cross entropy plus TabNet sparse-mask penalty. This replaces the original manuscript's noise-only/ambiguous adversarial augmentation. Nominal training budget is 0.1 SD; the effective mixed perturbation is at most 0.03 SD.
- A fixed global TabNet mask retains the top 75% of training-derived attention features. The base RF operates on x multiplied by this mask. This is a concrete choice not specified in the manuscript. Mask ablation tests its contribution.
- Base RF: 500 trees, max depth 30, min split 5, min leaf 2, sqrt features, bootstrap, balanced_subsample.
- OOF meta-feature vector z=[p_TabNet || p_RF] has 2K dimensions. There are no hard-label columns in either training or inference. This resolves the manuscript's conflicting equations (16)/(18) and Algorithm 1. Meta RF: 300 trees, depth 20, min split 5, min leaf 5, sqrt, bootstrap, balanced_subsample. The larger leaf minimum is a deliberate regularization choice.
- Explicit fusion: for M meta trees, P_H(c|x) = (1/M) Σ_m P_m(c | z(x)), where P_m is the empirical (training-weight-adjusted) class proportion in the reached leaf. Final prediction argmax_c P_H(c|x). This is learned nonlinear fusion, **not** a manually invented or optimized scalar TabNet/RF weight. The equal probability average is the no-meta ablation. RF meta-feature impurity importances are exported as diagnostics, not interpreted as prediction weights.
- Uncertainty = 1 − max_c P_H(c|x); disagreement = 0.5 Σ_c |p_T(c)-p_RF(c)|. The alert confidence threshold is the 95th percentile of validation uncertainty. Confidence is not proof of adversarial input or calibrated uncertainty; report this metric as a heuristic only.

### Imbalance rationale (Reviewer 5 #4)

Use inverse-frequency class weighting, w_c = N/(K n_c), learned on training labels. Weighted CE increases the cost of missing rare attacks; tree learning uses weighted sample/class criteria. This avoids making synthetic traffic combinations that may be physically implausible and avoids duplicating rare samples. No training SMOTE is claimed or implemented. No balancing is done *after* partitioning validation/test. The memory-aware CIC sampling cohort is a separate pre-partition design decision, explicitly audited. Weights can amplify mislabeled rare examples, destabilize neural optimization, and alter probability calibration; they cannot create examples of absent classes. The equal-protocol no-class-weight ablation evaluates benefits and harms. Report macro metrics in addition to weighted scores and per-class supports.

### Comparators and statistical tests

Random Forest, XGBoost, LightGBM, calibrated linear SVM (scalable variant, not RBF), MLP, 1D CNN, adversarial TabNet, FT-Transformer-style model and two 2025/2026 hybrid NIDS architecture-inspired comparators. The latter use CNN–BiLSTM–multi-head attention and CNN–LSTM–attention respectively, under identical data partitions/preprocessing and training budget. They are **adaptations, neither verified official implementations nor exact reproductions**; their feature-axis recurrence is not chronological sequence modeling. Do not claim exact reproduction or SOTA superiority without a faithful run of the original implementations under identical protocols. Their papers are identified below. All baseline predictions are evaluated on the same clean and perturbed test subsets. No model is tuned using test labels.

Three predeclared initialization seeds (42, 123, 2026) on the same data split allow sample SD across training runs (not variation attributable to partition sampling). Exact paired McNemar testing on the first predeclared seed compares correctness of the same held-out rows with ATRF-Net, Holm-adjusted across main comparisons. Correlated flows can violate independent-pairs assumptions; interpret p-values cautiously. If only 1 seed finishes, SD is NA, not zero. Each result is generated from measured predictions, not from supplied manuscript results.

### Offline robustness protocol

Gaussian noise (random comparison) and genuine gradient-based FGSM/PGD feature-space sensitivity evaluation (not gradient-free Gaussian noise masquerading as adversarial). Epsilon levels 0, .05, .1, .2 in units of training per-feature standard deviations; 10 PGD iterations with deterministic clean start. Untargeted label-loss increases are assessed offline. The common independent surrogate is a separate, clean-trained MLP; the resulting feature matrices are identical for all evaluated models. Thus FGSM/PGD are *transfer* assessments for the stack and baseline learners, not a direct white-box attack on a tree. A second component-wise test uses the TabNet model, white-box only for that TabNet; the full-stack result remains component transfer. No native network packet generation or protocol-level attacks are performed. Continuous aggregate features are allowlisted by name, categorical/protocol/flag/port/count features are held fixed; perturbations are bounded by training SD and projected to training-observed ranges when the original lies inside those ranges (otherwise the original value is permitted to remain). These projections do not enforce all feature interdependencies or network feasibility. The threat model is bounded synthetic feature-space stress, not real-world evasion, worst-case robustness or certified safety. Weaker transferred perturbations may overestimate true robustness; a fully adaptive non-differentiable-ensemble attack is not implemented. ASR = fraction of originally correct predictions that become incorrect on the *same* test subset; it measures class errors, not necessarily malicious-to-benign bypass. Report clean accuracy at epsilon=0 and accuracy drop alongside robust accuracy/AP/F1/ASR.
- In all ablations, use the same clean test rows and one PGD transfer condition epsilon=.1; no-adaptive-scaling is scored under the same underlying raw-space numeric perturbation expressed in that model's scaling coordinates.
- The ablations are full ATRF-Net, adversarial TabNet only, selected RF only, equal average/no meta-RF, no adaptive scaling, no adversarial training, no RF mask, MLP instead of TabNet attention, no class weighting.

### Temporal, cross-dataset and unseen-attack protocols

- CICIDS2017 temporal binary experiment: Monday–Wednesday fit, Thursday validation, Friday final test based on original weekday filenames. Shared duplicates have been conservatively removed before splitting. This is a day-based proxy; cannot validate true time order within each capture or eliminate all correlated flows. Do not merge CSVs when running it.
- Source-only UNSW↔CICIDS2017 exploratory cross-domain binary evaluation uses three direction-invariant common features: duration in seconds (CICIDS microseconds/10^6), total packets, total bytes. Use the source's training/validation, score its fitted model on the other dataset's untouched test partition. No target preprocessing fit, target adaptation, or target hyperparameter selection. Extractors can define counts differently; this reduced-feature analysis is not the same full-feature model and cannot establish universal domain generalization. Identical coarse feature values across independent capture cohorts are counted but not removed, since they need not indicate duplicated raw flows. CICIoT2023 is independently benchmarked; direct transfer to it is not justified by the different feature schema.
- Predeclared leave-one-family-out experiments exclude an entire specified attack family from the fixed training and validation partitions, train a binary ATRF-Net on other attacks and benign data, then evaluate only that unseen family and benign rows in the test partition. Report unseen attack detection rate, benign false-positive rate, F1/AP/AUC across seeds, support and count. This simulates **unseen-category detection**, not identification/naming of a novel attack or actual zero-day detection. Test additional families if feasible, and preregister them rather than selecting families based on observed performance.

## 4. Local execution

```bash
python -m pip install -r requirements.txt
python atrf_net.py --smoke-test
python -m unittest -v test_pipeline.py

python atrf_net.py --original data/original --quick --output quick_check

# Full combined study. If Colab resources are limited: run each dataset separately first.
python atrf_net.py \
  --original data/original \
  --unsw-train data/unsw/UNSW_NB15_training-set.csv \
  --unsw-test data/unsw/UNSW_NB15_testing-set.csv \
  --cicids2017 data/cicids2017 --ciciot2023 data/ciciot2023 \
  --output results --seeds 42 123 2026 --folds 5 --epochs 100 --cap 300000 \
  --temporal --cross-dataset \
  --unseen original:worms unsw:worms cicids2017:bot ciciot2023:mirai
```

Stop a run if unexpected class/feature counts appear. Resolve the input schema or label mapping, document the change before rerunning, then repeat all affected baselines. The output normally uses a separate subfolder per dataset. Existing output filenames can be overwritten, so choose a new output directory for different configurations.

## 5. Output-to-manuscript mapping

| Manuscript item | Generated output |
|---|---|
| Tables 2 & 3 | dataset_audit.json, split_counts.csv, partition_manifest.csv, feature_vector_overlap.json |
| Table 4 | run_config.json, benchmark_config.json and defined settings above |
| Table 5 | clean/paper_table_mean_sd.csv, clean/runs.csv (macro + weighted precision, recall, F1, AP, ROC-AUC; mean ± sample SD) |
| Figure 3 | seed_*/TabNet_learning_curve.png and .csv (only TabNet stage; not the tree ensemble) |
| Figures 4 & 5 | seed_*/ATRF_ROC.png, ATRF_PR.png, class AP/AUC CSV |
| Figure 6 | seed_*/ATRF_confusion_matrix.png and CSV; auto-generated from the exact final test labels and probabilities |
| Figure 7 | Gaussian_robustness.png, FGSM_robustness.png, PGD_robustness.png; robustness/paper_table_mean_sd.csv and runs.csv |
| Table 6 | ablation/ and ablation_robustness/ |
| Strong baseline comparisons / significance | clean/ tables (two adapted NIDS models + FT model), paired_mcnemar_first_seed.csv |
| Explainability / fusion | feature_sensitivity_attention.csv, class_weights.csv, meta_feature_importance.csv, oof_meta_features.csv |
| Unseen categories | unseen/<class>/runs.csv, unseen_rates_mean_sd.csv, summary tables, split counts |
| Temporal / cross-dataset | cicids2017_temporal_binary/, transfer_unsw_to_cicids2017/, transfer_cicids2017_to_unsw/ |
| Code reproducibility | module, notebook, requirements.txt, tests and run_config.json |

The confusion matrix assertion checks row sums against held-out class supports and total against the test count. Regenerate all captions from actual outputs. Curves are one-vs-rest; macro AP is mean of class-wise non-interpolated AP, not trapezoidal PR-AUC. Macro AUC/AP exclude classes without both positive and negative examples and record the number of eligible classes. Macro precision/recall/F1 use all trained classes, with undefined precision treated as zero. Weighted values use test class support. Always specify averaging method and evaluated label taxonomy.

## 6. Sources and citation details

- Moustafa & Slay, *UNSW-NB15: a comprehensive data set for network intrusion detection systems*, MilCIS 2015. See official UNSW page for all requested dataset citations: https://research.unsw.edu.au/projects/unsw-nb15-dataset
- Sharafaldin, Lashkari & Ghorbani, *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*, ICISSP 2018. https://www.unb.ca/cic/datasets/ids-2017.html
- Neto et al., *CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment*, Sensors, 2023. https://www.unb.ca/cic/datasets/iotdataset-2023.html
- Mubeen & Gudla, *DeepShieldIDS: an AI-powered intrusion detection system leveraging HybridIDSNet for robust network security*, Scientific Reports (2026), DOI: 10.1038/s41598-026-53678-y. Architecture-inspired adaptation only.
- Sathaporn et al., *DDoS Detection Using a Hybrid CNN–RNN Model Enhanced with Multi-Head Attention for Cloud Infrastructure*, Applied Sciences 15(21), 11567 (2025), DOI: 10.3390/app152111567. Architecture-inspired adaptation only.
- Gorishniy et al., *Revisiting Deep Learning Models for Tabular Data*, NeurIPS 2021, https://arxiv.org/abs/2106.11959. FT-Transformer-style numeric-token model; ordinal-coded categorical adaptation.

## 7. Releasing the code

The package is intended to be deposited in a repository controlled by the authors. Choose a license with your coauthors, create a public GitHub/GitLab repository, commit the Python module, notebook, README, requirements and tests, but exclude dataset files and sensitive prediction/flow hashes if their terms prohibit redistribution. Pin a release tag/commit hash, and consider a DOI-bearing archive (Zenodo). Add the actual public URL to Data/Code Availability and the rebuttal. **No repository has been created or published by this delivery.** The supplied PDFs do not include the original code, CSVs or .tex revision. No fabricated scores or public link are supplied.

## 8. Verification status

This package passed syntax compilation plus five lightweight unit/integration tests covering train-only preprocessing, unknown categorical encoding, label leakage exclusion, CSV ingestion/taxonomy, duplicate-flow guard, mocked OOF exclusion, metric computation and reporting. The tests do not execute the authentic neural training path: PyTorch, pytorch-tabnet, XGBoost, LightGBM and benchmark CSVs were unavailable in the authoring environment. Run the Colab quick check with genuine data first, then the full protocol. Colab runtime success and resulting scientific performance remain to be validated. Do not submit the original manuscript's performance numbers as if they came from this code.
