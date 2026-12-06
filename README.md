# Blood-Brain Barrier Permeability Prediction (BBBP)

Classification of small molecules as blood-brain barrier **penetrating** or **non-penetrating** on the BBBP dataset
(MoleculeNet), using classical machine learning on physicochemical descriptors and molecular fingerprints.

The focus is not the highest score but what the numbers mean: how the choice of split, the uncertainty across splits,
the decision threshold and the quality of the labels change the conclusions.

> Educational project. Not suitable for drug-design or safety decisions.

## Key findings

- **A random forest on ECFP4 fingerprints plus descriptors is the strongest and most robust model.** Scaffold-grouped
  out-of-fold ROC-AUC is 0.914 [0.886, 0.939] (95 % scaffold-group bootstrap). On repeated splits with fresh seeds
  (notebook 04) it reaches 0.929 (random), 0.900 (randomised scaffold), 0.891 (cluster) and 0.924 [0.889, 0.955]
  (deterministic scaffold). It beats the descriptor logistic regression by +0.049 to +0.091 ROC-AUC and the descriptor
  random forest by +0.034 to +0.046, in 10 of 10 repeats on every randomised split type; the paired bootstrap difference
  of the out-of-fold ROC-AUC is +0.074 [0.049, 0.104] and +0.044 [0.030, 0.059].
- **One polarity descriptor is already strong.** TPSA alone separates the classes with an AUC of about 0.83 (hydrogen-bond
  donors 0.81). A descriptor baseline is therefore a necessary reference.
- **Harder splits lower ROC-AUC modestly.** The cluster split places test molecules much farther from the training set
  (mean nearest-neighbour Tanimoto similarity 0.39 vs 0.56 for a random split), yet ROC-AUC falls by only 0.023
  (notebook 03, seeds 0-9) to 0.038 (notebook 04, seeds 100-109). That the two seed sets differ by 0.015 is about the size
  of the spread across repeats (about 0.04).
- **Reliability depends on the distance to the training data.** ROC-AUC rises from about 0.84 for molecules whose nearest
  training molecule has a similarity below 0.4 to about 0.96 above 0.5, and the same pattern appears within each split
  type. Keeping only molecules with a similarity of at least 0.4 retains 57 % of them and lifts balanced accuracy from
  0.83 to 0.88.
- **Tuning gave no gain; the decision threshold moves the balance between the two error types.** Nested tuning changed the
  outer test ROC-AUC of the random forest by between -0.015 and +0.005 (XGBoost: -0.020 to +0.002). A threshold chosen on training data only raised balanced accuracy in
  every split (by 0.03 to 0.14 in notebook 03, 0.03 to 0.06 in notebook 04), but it does so by trading sensitivity for
  specificity: on the cluster split sensitivity falls from 0.95 to 0.78 and the MCC from 0.61 to 0.54. Platt scaling
  lowered the Brier score in every case; pooled over all test predictions it brings the expected calibration error from
  0.072 to 0.013.
- **The main weakness is false positives.** At threshold 0.5 specificity is only 0.56 to 0.69, depending on the split type.
- **The labels are noisy, and one family dominates the confident errors.** 20 rows in groups of duplicates with
  conflicting labels were removed, and 10 of the 15 most confident false negatives are beta-lactam antibiotics labelled
  penetrating. 92 % of the 132 beta-lactams are labelled non-penetrating and the model gets 92 % of them right, so the
  ten are isolated exceptions. Whether these are label errors or real pharmacology (some cephalosporins are used
  clinically against meningitis) was not checked against primary sources. Excluding all beta-lactams lowers the
  out-of-fold ROC-AUC from 0.914 to 0.892, because they are easy to separate and make up about a quarter of all
  non-penetrating molecules.

## Data and protocol

- **Dataset:** BBBP from MoleculeNet, 2,050 molecules with SMILES and a binary label (`p_np`), downloaded from the DeepChem
  data server.
- **Cleaning (notebook 01):** 11 invalid SMILES removed; duplicates found on canonical SMILES; 20 rows in groups with
  conflicting labels removed (the true label is unknown); 54 consistent duplicate rows merged. Result: 1,965 molecules.
- **Standardisation (notebook 02):** reduction to the largest fragment (105 molecules changed), then a second duplicate
  check (2 conflicting rows and 8 duplicate rows removed). Result: **1,955 molecules, 76.4 % penetrating**, so a model
  that always predicts "penetrating" reaches an accuracy of 0.764. Charges are not neutralised.
- **Features:** seven physicochemical descriptors (molecular weight, logP, TPSA, hydrogen-bond donors and acceptors,
  rotatable bonds, heavy atoms), ECFP4 fingerprint (radius 2, 2048 bits), and both combined.
- **Splits (80 % train, 20 % test, about 391 test molecules):**

| Split | Description | Repeats |
| :- | :- | :- |
| Random | Stratified random split | 10 |
| Scaffold (randomised) | Whole Murcko-scaffold groups go to the test set in random order while they fit the 20 % budget | 10 |
| Cluster (randomised) | Same procedure with Butina clusters (ECFP4 Tanimoto distance, cut-off 0.6) | 10 |
| Scaffold (deterministic) | Largest scaffold groups to training, rarest to test; ties between equal-sized groups broken by a fixed random order | 1 |

  Group-based splits are checked for leakage (no group on both sides).
- **Uncertainty:** mean and standard deviation over the repeated splits; for the single deterministic split, a bootstrap
  over test molecules (1000 resamples). Model comparisons are paired within a split. Notebook 04 repeats the randomised
  splits with fresh seeds (100-109) and adds a bootstrap over whole scaffold groups for pooled out-of-fold predictions.
- **Metrics:** ROC-AUC (main), PR-AUC and balanced accuracy; notebook 04 adds sensitivity, specificity, MCC, Brier score and
  expected calibration error. PR-AUC with "penetrating" as the positive class is compressed by the 77 % positive rate
  (dummy 0.77, best model 0.97) and separates models poorly. With "non-penetrating" as the positive class the dummy is
  0.24 and the three models in notebook 04 range from 0.68 to 0.80 (pooled out-of-fold).

## Pipeline

| Notebook | Content |
| :- | :- |
| `01_data_audit.ipynb` | Label balance, invalid SMILES, duplicates and label conflicts, descriptors by class, scaffold structure |
| `02_splits_and_baselines.ipynb` | Standardisation, features, random vs scaffold split (10 repeats), seven baseline models, nearest-neighbour similarity |
| `03_tuning_and_error_analysis.ipynb` | Harder splits (cluster, deterministic scaffold), nested group-aware tuning, threshold and calibration, error analysis |
| `04_final_evaluation.ipynb` | Frozen model evaluated on all four split types with fresh seeds, pooled scaffold-grouped out-of-fold evaluation with group bootstrap, calibration, distance to the training data and reject option, beta-lactam check |

## Results

### Data audit (notebook 01)

- 1,965 cleaned molecules, 1,020 scaffolds. 76 % of the scaffolds contain a single molecule, the ten largest groups hold
  22 % of the molecules, and 4.8 % of the molecules have no ring system.
- Several larger scaffold groups are almost pure (steroids 96 % penetrating, benzodiazepine core 100 %, phenothiazines
  100 %, barbiturates 100 %), while one group of 17 molecules is only 29 % penetrating.
- Single-descriptor ROC-AUC, oriented so that values above 0.5 mean good separation (higher TPSA, donors, acceptors,
  weight, size and flexibility go with non-penetrating molecules, higher logP with penetrating ones):

| Descriptor | TPSA | H-bond donors | H-bond acceptors | Molecular weight | Heavy atoms | Rotatable bonds | logP |
| :- | :- | :- | :- | :- | :- | :- | :- |
| AUC | 0.83 | 0.81 | 0.78 | 0.71 | 0.69 | 0.65 | 0.70 |

### Baselines on random and randomised scaffold splits (notebook 02)

ROC-AUC (mean ± standard deviation over 10 repeats):

| Model | Random | Scaffold (randomised) | Scaffold: difference to descriptor LR (better in) | Balanced accuracy (scaffold, threshold 0.5) |
| :- | :- | :- | :- | :- |
| Dummy | 0.500 | 0.500 | – | 0.500 |
| Logistic regression, descriptors | 0.847 ± 0.023 | 0.849 ± 0.041 | – | 0.772 |
| Random forest, descriptors | 0.889 ± 0.022 | 0.881 ± 0.040 | +0.032 (9 of 10) | 0.785 |
| Logistic regression, ECFP4 | 0.909 ± 0.015 | 0.883 ± 0.023 | +0.034 (9 of 10) | 0.785 |
| Random forest, ECFP4 | 0.919 ± 0.020 | 0.915 ± 0.018 | +0.066 (10 of 10) | 0.775 |
| Random forest, ECFP4 + descriptors | 0.927 ± 0.021 | 0.924 ± 0.024 | +0.075 (10 of 10) | 0.814 |
| XGBoost, ECFP4 + descriptors | 0.923 ± 0.021 | 0.918 ± 0.022 | +0.069 (10 of 10) | 0.824 |

The random split overstates ROC-AUC by -0.003 to +0.026 per model, which is inside the spread across repeats, although
test molecules are clearly less similar to the training set under the scaffold split (0.479 vs 0.560).

![ROC-AUC on random and scaffold splits](results/figures/02_roc_auc_random_vs_scaffold.png)

### Harder splits (notebook 03)

ROC-AUC of three default models; the deterministic split shows a 95 % bootstrap interval over test molecules:

| Split | Similarity to training | Logistic regression, descriptors | Random forest, descriptors | Random forest, ECFP4 + descriptors |
| :- | :- | :- | :- | :- |
| Random | 0.560 | 0.847 | 0.889 | 0.927 |
| Scaffold (randomised) | 0.479 | 0.849 | 0.881 | 0.924 |
| Cluster (randomised) | 0.391 | 0.847 | 0.866 | 0.904 |
| Scaffold (deterministic) | 0.462 | 0.856 [0.802, 0.906] | 0.886 [0.841, 0.927] | 0.924 [0.889, 0.955] |

The difference between random and cluster split is 0.023 for the random forest models (standard deviation of the per-repeat
difference 0.04) and -0.001 for the descriptor logistic regression. The random forest on ECFP4 + descriptors beats the descriptor logistic regression by
+0.081 (random), +0.075 (scaffold) and +0.057 (cluster), and the descriptor random forest by about +0.04 on all three.

The deterministic scaffold split is not directly comparable with published numbers. MoleculeNet reports a ROC-AUC of
about 0.73 for its scaffold split of BBBP [Wu et al. 2018, as quoted in Sakiyama et al. 2023], and a random forest on a
curated version of the data (1,957 molecules, 8:1:1 split) reaches about 0.77 on the same kind of split (Sakiyama et al.
2023). Both use different data cleaning, split ratios and tie-breaking than here. Because most scaffold groups are
singletons, the test set of a deterministic scaffold split depends on how ties between equal-sized groups are ordered;
here a fixed random order is used. This explanation was not tested.

![ROC-AUC by split type](results/figures/03_split_difficulty.png)

### Nested tuning, threshold and calibration (notebook 03)

Outer test sets: the deterministic scaffold split and three randomised cluster splits. Inner tuning uses 5-fold
`GroupKFold` on the training part only (small grids for random forest and XGBoost); threshold and Platt scaling are fitted
on the out-of-fold predictions of the selected model.

| Outer split | Selected | Tuned minus default (RF) | Balanced accuracy at 0.5 | Balanced accuracy at chosen threshold | Brier raw | Brier calibrated |
| :- | :- | :- | :- | :- | :- | :- |
| Scaffold (deterministic) | RF | -0.015 | 0.800 | 0.836 (threshold 0.76) | 0.091 | 0.085 |
| Cluster #0 | RF | -0.002 | 0.715 | 0.854 (threshold 0.78) | 0.102 | 0.088 |
| Cluster #1 | RF | +0.002 | 0.786 | 0.817 (threshold 0.78) | 0.110 | 0.108 |
| Cluster #2 | RF | +0.005 | 0.776 | 0.815 (threshold 0.83) | 0.102 | 0.092 |

The random forest won the inner selection in all four outer splits, mostly with settings close to the defaults.
ROC-AUC is unchanged by calibration. The chosen threshold depends on the objective (here balanced accuracy) and has to be
set again for an application with different costs of errors.

![Reliability diagram](results/figures/03_reliability.png)

### Error analysis (notebook 03)

Every molecule is predicted by a model that never saw its scaffold family (untuned random forest, 5-fold `GroupKFold` on
scaffolds). Overall accuracy at threshold 0.5 is 0.877, with 184 false positives and 57 false negatives: the model is too
liberal for the non-penetrating class, which matches the shifted optimal threshold.

By scaffold family:

| Family | Molecules | Penetrating | Accuracy | False positives |
| :- | :- | :- | :- | :- |
| Benzene only | 128 | 0.72 | 0.73 | 31 |
| Steroid | 74 | 0.96 | 0.96 | 3 |
| Benzodiazepine core | 26 | 1.00 | 1.00 | 0 |
| Steroid variant | 24 | 0.67 | 0.67 | 8 |
| Phenothiazine | 22 | 1.00 | 1.00 | 0 |
| Piperazine amide series | 17 | 0.29 | 0.29 | 12 |

Near-pure families are predicted well even without their relatives in the training set; errors concentrate in families
with mixed labels. Over the 24 families with at least 8 molecules accuracy is 0.869, in all other molecules 0.880.

By distance to the training data (five equally sized bins of the nearest-neighbour similarity):

| Mean similarity | Molecules | Accuracy | ROC-AUC |
| :- | :- | :- | :- |
| 0.25 | 393 | 0.824 | 0.838 |
| 0.35 | 389 | 0.843 | 0.839 |
| 0.45 | 391 | 0.844 | 0.909 |
| 0.57 | 392 | 0.931 | 0.964 |
| 0.71 | 390 | 0.941 | 0.967 |

![Accuracy by similarity](results/figures/03_accuracy_by_similarity.png)

Most confident errors (`results/03_confident_errors.csv`): ten of the 15 most confident false negatives are beta-lactam
antibiotics labelled penetrating, with a very low predicted probability although their similarity to training molecules
is mostly 0.56 to 0.71, which suggests that their neighbours carry the opposite label. Several of the most confident
false positives are drugs with known central effects, which suggests label noise as well; others point to transport 
mechanisms that descriptors and fingerprints cannot represent. The labels were not re-checked against primary sources.
Notebook 04 (below) looks at the beta-lactam pattern more closely.

### Final evaluation (notebook 04)

The model is frozen: random forest on ECFP4 + descriptors with the untuned defaults (300 trees, `min_samples_leaf=2`,
balanced class weights). Threshold and Platt scaler are fitted on training data only, as in notebook 03. The randomised
splits use fresh seeds (100-109, notebook 03 used 0-9) and the deterministic scaffold split is the same as before.
The data is the same, so this is not an independent test set. Per-molecule test predictions are in
`results/04_test_predictions.csv`.

Threshold-free metrics (mean ± standard deviation over 10 repeats; the deterministic split is one run, with a 95 %
bootstrap interval over test molecules for ROC-AUC):

| Split | Similarity to training | ROC-AUC | PR-AUC (penetrating) | PR-AUC (non-penetrating) |
| :- | :- | :- | :- | :- |
| Random | 0.565 | 0.929 ± 0.014 | 0.973 ± 0.007 | 0.833 ± 0.039 |
| Scaffold (randomised) | 0.444 | 0.900 ± 0.030 | 0.963 ± 0.013 | 0.772 ± 0.074 |
| Cluster (randomised) | 0.395 | 0.891 ± 0.030 | 0.961 ± 0.013 | 0.755 ± 0.069 |
| Scaffold (deterministic) | 0.462 | 0.924 [0.889, 0.955] | 0.969 | 0.839 |

Threshold-dependent metrics, at the default threshold 0.5 and at the threshold chosen on training data (mean in
brackets):

| Split | Threshold | Balanced accuracy | Sensitivity | Specificity | MCC |
| :- | :- | :- | :- | :- | :- |
| Random | 0.5 | 0.824 ± 0.016 | 0.960 | 0.688 | 0.697 |
| Random | training (0.66) | 0.856 ± 0.017 | 0.889 | 0.823 | 0.674 |
| Scaffold (randomised) | 0.5 | 0.762 ± 0.058 | 0.965 | 0.559 | 0.604 |
| Scaffold (randomised) | training (0.68) | 0.825 ± 0.036 | 0.868 | 0.782 | 0.606 |
| Cluster (randomised) | 0.5 | 0.778 ± 0.061 | 0.946 | 0.611 | 0.609 |
| Cluster (randomised) | training (0.71) | 0.804 ± 0.040 | 0.780 | 0.827 | 0.536 |
| Scaffold (deterministic) | 0.5 | 0.820 | 0.973 | 0.667 | 0.710 |
| Scaffold (deterministic) | training (0.69) | 0.846 [0.803, 0.888] | 0.914 | 0.778 | 0.685 |

The training-derived threshold raises balanced accuracy everywhere, because it is chosen for exactly that objective. It
does so by giving up sensitivity for specificity, and the MCC does not improve (it falls on the random and cluster
splits). The right threshold depends on the cost of each error type. The thresholds here (0.66 to 0.71 on average) are
lower than those in notebook 03 (0.76 to 0.83), which used the tuned random forest selected there.

![ROC-AUC with fresh seeds](results/figures/04_split_evaluation.png)

**Headline numbers.** Every molecule is predicted by models that never saw its scaffold (stratified, shuffled 5-fold
cross-validation with scaffolds as groups, repeated 5 times; predictions averaged per molecule). The interval comes from
resampling whole scaffold groups, because molecules of one scaffold are not independent observations.

| Model | ROC-AUC | PR-AUC (non-penetrating) | ROC-AUC per repeat |
| :- | :- | :- | :- |
| Random forest, ECFP4 + descriptors | 0.914 [0.886, 0.939] | 0.803 [0.743, 0.859] | 0.911 ± 0.004 |
| Random forest, descriptors | 0.870 [0.835, 0.902] | 0.721 [0.648, 0.792] | 0.865 ± 0.007 |
| Logistic regression, descriptors | 0.840 [0.799, 0.878] | 0.679 [0.604, 0.754] | 0.839 ± 0.003 |

Paired over the same resamples, the ECFP4 + descriptor model is better by +0.044 [0.030, 0.059] ROC-AUC than the
descriptor random forest and by +0.074 [0.049, 0.104] than the descriptor logistic regression, in all resamples.

![ROC and precision-recall curves](results/figures/04_roc_pr_curves.png)

**Calibration.** The raw probabilities are S-shaped: too optimistic around a predicted 0.4 and too cautious above 0.6.
Platt scaling removes most of this. Pooled over all test predictions the expected calibration error falls from 0.072 to
0.013 and the Brier score from 0.096 to 0.090 (Brier skill score against the class share 0.47 to 0.50). Per split type
the remaining error is larger (ECE 0.077 to 0.032 on random, 0.079 to 0.048 on scaffold, 0.097 to 0.058 on cluster,
0.072 to 0.037 on the deterministic split), so the pooled number looks better than it is for any single split.

![Reliability, pooled](results/figures/04_reliability_pooled.png)

**Distance to the training data and a reject option.** Test predictions of all splits pooled (a molecule can appear in
several test sets; cut-offs are not tuned). ROC-AUC rises from about 0.84 (similarity below 0.3) to 0.96 (above 0.6), and
the rise appears within each split type, though not strictly monotonically at the low end. Refusing to predict for
molecules far from the training set, or with a probability close to the threshold, raises the quality of the rest:

| Rule | Coverage | ROC-AUC | Balanced accuracy |
| :- | :- | :- | :- |
| All molecules | 1.00 | 0.909 | 0.830 |
| Similarity at least 0.3 | 0.81 | 0.922 | 0.849 |
| Similarity at least 0.4 | 0.57 | 0.944 | 0.879 |
| Similarity at least 0.5 | 0.40 | 0.959 | 0.906 |
| Similarity at least 0.6 | 0.26 | 0.964 | 0.918 |
| Distance to threshold at least 0.10 | 0.77 | 0.939 | 0.893 |
| Distance to threshold at least 0.15 | 0.62 | 0.954 | 0.919 |
| Distance to threshold at least 0.20 | 0.47 | 0.963 | 0.932 |

The confidence rule is partly mechanical, since confident predictions are right more often. The similarity rule does not
depend on the model's own output.

![Reject option](results/figures/04_reject_option.png)

**Beta-lactams.** Scaffold-grouped out-of-fold predictions, threshold 0.5:

| Group | Molecules | Penetrating | Accuracy | False negatives | False positives | Nearest neighbour has a different label |
| :- | :- | :- | :- | :- | :- | :- |
| Beta-lactams | 132 | 0.083 | 0.924 | 10 | 0 | 0.144 |
| All other molecules | 1823 | 0.813 | 0.878 | 49 | 174 | 0.126 |

The model classifies the family well; the 10 false negatives are almost all of its penetrating-labelled members. The
disagreement rate with the nearest neighbour has to be read against what unrelated labels would give (2p(1-p), which is
0.15 for the beta-lactams and 0.30 for all other molecules). Beta-lactams sit at that chance level (0.14), all other
molecules far below it (0.13), so the penetrating-labelled beta-lactams are scattered among non-penetrating relatives
and do not form a coherent sub-series. This fits either label errors or real exceptions; the data cannot tell them
apart. The pattern rests on about 11 molecules. Excluding beta-lactams lowers the out-of-fold ROC-AUC from 0.914 to
0.892.

### What can be trusted

| Statement | Evidence |
| :- | :- |
| The ECFP4 + descriptor random forest is better than the descriptor logistic regression | +0.049 to +0.091 ROC-AUC on all split types, 10 of 10 repeats (notebook 04); paired bootstrap on out-of-fold predictions +0.074 [0.049, 0.104] |
| Split type has a modest influence on ROC-AUC | Random vs cluster 0.023 (seeds 0-9) and 0.038 (seeds 100-109), about the size of the spread of the per-repeat difference (0.04) |
| Performance falls for molecules far from the training set | ROC-AUC about 0.84 below a similarity of 0.4, about 0.96 above 0.5; the pattern holds within each split type |
| The default threshold 0.5 is not optimal for balanced accuracy | Gain in 4 of 4 outer splits (0.03 to 0.14, notebook 03) and in every split type (0.03 to 0.06, notebook 04), at the cost of sensitivity; the MCC does not improve |
| Hyperparameter tuning gave no reliable gain | -0.015 to +0.005 ROC-AUC (random forest) and -0.020 to +0.002 (XGBoost) on the outer test sets |
| Platt scaling improves calibration | Pooled ECE 0.072 to 0.013; per split type 0.03 to 0.06 remains |
| Specificity is the weak point | 0.56 to 0.69 at threshold 0.5 |
| Part of the apparent error may be label problems | Beta-lactam pattern, conflicting duplicates (not verified at the source) |

## Limitations

- One dataset with known label noise; the labels were not verified against primary sources.
- No external validation on a second blood-brain-barrier dataset. Model choice and threshold logic were developed on the
  same molecules that notebook 04 evaluates; fresh seeds reduce but do not remove that dependence.
- Test sets contain about 391 molecules. Repeated splits share molecules, so the spread across repeats is a guide and not
  an independent confidence interval.
- The pooled analyses of notebook 04 (calibration, similarity bins, reject option) count a molecule once per test set it
  appears in. They describe behaviour and are not independent estimates, and the reject-option cut-offs are not tuned.
- The deterministic scaffold split depends on how ties are ordered and is not comparable with published scaffold-split numbers.
- The cluster split depends on the Butina cut-off (0.6), a judgement call.
- Tuning grids are small, and only a few outer splits (one deterministic, three clustered) were used.
- The threshold maximises balanced accuracy only; calibration and threshold are fitted on out-of-fold predictions of
  models trained on 80 % of the training part and applied to a model trained on all of it.
- Distance to the training data is judged only by ECFP4 Tanimoto similarity to the nearest training molecule.
- The beta-lactam check uses one substructure pattern and a nearest-neighbour label comparison on about 11 penetrating
  molecules; it points to isolated exceptions but cannot tell label errors from real ones.
- Standardisation keeps the largest fragment only and does not neutralise charges.
- The error analysis uses an untuned model and one grouping (scaffolds).

## Reproduce

```bash
git clone https://github.com/niclasgrafrosenberger/bbbp-permeability-prediction.git
cd bbbp-permeability-prediction

conda env create -f environment.yml
conda activate bbbp-env
python -m ipykernel install --user --name bbbp-env --display-name "Python (bbbp-env)"

python -c "import urllib.request; urllib.request.urlretrieve('https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv', 'data/raw/BBBP.csv')"

jupyter lab   # run notebooks 01 to 04 in order, kernel: Python (bbbp-env)
```

Run time: notebook 01 takes seconds, notebook 02 a few minutes, notebook 03 roughly 10 to 15 minutes (the nested tuning is
the slowest part; `N_OUTER_CLUSTER` controls its length), notebook 04 roughly 7 to 8 minutes. Data in `data/raw` and `data/processed` are not tracked in
Git. Notebook 01 writes `data/processed/bbbp_clean.csv`, notebook 02 writes `data/processed/bbbp_standardised.csv`, and
all notebooks write tables to `results/` and figures to `results/figures/`. Notebook 04 also records the package versions,
the seeds and a hash of the input file in `results/04_environment.txt`; the numbers in this README were produced with
Python 3.11, NumPy 2.4, pandas 3.1, scikit-learn 1.9 and RDKit 2026.3. Small differences are possible with other versions.

## Repository structure

```
notebooks/     01 data audit, 02 splits and baselines, 03 tuning and error analysis, 04 final evaluation
data/          raw/ and processed/ (not tracked)
results/       metric tables (csv) and figures/
environment.yml
```

## Possible next steps

- External validation on a larger blood-brain-barrier dataset
- A graph neural network under the same four splits, as an exploratory comparison
- A review of the most confident errors against primary sources, starting with the beta-lactam antibiotics
- A validated applicability-domain rule: notebook 04 shows the effect of similarity cut-offs, but the cut-offs are not
  tuned and not tested on separate data
- A threshold chosen for a concrete use case, with explicit costs for false positives and false negatives

## References

- Martins IF, Teixeira AL, Pinheiro L, Falcao AO. A Bayesian approach to in silico blood-brain barrier penetration modeling.
  *J Chem Inf Model* 2012;52(6):1686-1697.
- Wu Z et al. MoleculeNet: a benchmark for molecular machine learning. *Chem Sci* 2018;9:513-530.
- Sakiyama H, Motoki R, Okuno T, Liu J-Q. Improvement of blood-brain barrier permeability prediction using cosine
  similarity. *J Comput Chem Jpn Int Ed* 2023;9:2023-0017. doi:10.2477/jccjie.2023-0017
- Rogers D, Hahn M. Extended-connectivity fingerprints. *J Chem Inf Model* 2010;50(5):742-754.
- Bemis GW, Murcko MA. The properties of known drugs. 1. Molecular frameworks. *J Med Chem* 1996;39(15):2887-2893.
- Butina D. Unsupervised data base clustering based on Daylight's fingerprint and Tanimoto similarity. *J Chem Inf Comput Sci*
  1999;39(4):747-750.
- RDKit: open-source cheminformatics, https://www.rdkit.org

## License

MIT, see `LICENSE`.
