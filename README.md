# Project Plan: Quantum Enhanced Machine Learning for Accelerated Cancer Therapeutics Discovery

Software-only mini project. Quantum part runs on a simulator. Core deliverable: a fair, reproducible comparison of QSVM vs classical SVM vs Random Forest for anticancer activity classification.

## Fixed project decisions
- Data source: ChEMBL (cancer cell-line assays)
- Label: general anticancer activity (binary active/inactive), threshold defined explicitly in Phase 1
- Features: Morgan fingerprints (RDKit), reduced by PCA for the quantum model
- Models: SVM, Random Forest, QSVM (Qiskit fidelity quantum kernel + sklearn SVC)
- Metrics: accuracy, precision, recall, F1, ROC-AUC, runtime
- Stack: Python, RDKit, scikit-learn, Qiskit, qiskit-aer, qiskit-machine-learning, pandas, numpy, matplotlib
- Streamlit demo is optional and only done last

## Phase 0: Setup
- [ ] Create venv, install libraries, run `pip freeze > requirements.txt`
- [ ] Create folders: data/raw, data/processed, src, notebooks, results
- [ ] Create README.md (updated at the end of every phase)
- Done when: `import rdkit, sklearn, qiskit` runs with no errors

## Phase 1: Data from ChEMBL
- [ ] Pull or download bioactivity records for cancer cell-line assays (GI50 / IC50 type, with standard_value and standard_units)
- [ ] Convert units to nM, keep one measurement per molecule (median across assays)
- [ ] Define the label in one sentence, e.g. "active if potency <= X nM" (choose X and justify it)
- [ ] Canonicalize SMILES, remove invalid and duplicate molecules
- [ ] Record: molecule count, class balance, label definition
- Done when: a clean CSV with `smiles`, `label` exists and the label rule is written in the README

## Phase 2: Featurization
- [ ] Morgan fingerprints via `rdFingerprintGenerator` (radius 2, 1024 bits)
- [ ] Save X.npy and y.npy
- Done when: X shape matches molecule count and no invalid SMILES remain

## Phase 3: Classical baselines
- [ ] Stratified train/test split (fix random_state)
- [ ] SVM and Random Forest with hyperparameter tuning (grid search, stratified k-fold)
- [ ] Report accuracy, precision, recall, F1, ROC-AUC, confusion matrix
- Done when: baseline results table is saved to results/

## Phase 4: Quantum data preparation
- [ ] Take a balanced subset of a few hundred molecules (kernel cost grows with the square of sample count)
- [ ] Fit PCA on training data ONLY, apply to test data (no leakage)
- [ ] Scale reduced features to the range the feature map expects
- [ ] Run classical SVM and RF on the SAME reduced features for a fair comparison
- Done when: reduced datasets for 4, 6, 8 qubits exist

## Phase 5: QSVM
- [ ] Build ZZFeatureMap + FidelityQuantumKernel
- [ ] Train SVC with the precomputed quantum kernel
- [ ] Use decision_function scores (not hard labels) for ROC-AUC
- Done when: one QSVM run produces all metrics

## Phase 6: Design-choice experiments
Change ONE variable at a time.
- [ ] Feature map: ZFeatureMap vs ZZFeatureMap vs PauliFeatureMap
- [ ] Depth (reps): 1, 2, 3
- [ ] Qubits: 4, 6, 8
- [ ] Training size: learning curve for all three models
- [ ] Log runtime for each run
- Done when: results table covers all planned runs

## Phase 7: Analysis
- [ ] Compare all models on all metrics, with cross-validation spread
- [ ] Explain WHY QSVM wins, ties, or loses (information lost by PCA, kernel concentration, small data, simulator limits)
- [ ] State limitations honestly

## Phase 8: Report and README
- [ ] Abstract (with a real results sentence), problem statement, objectives, methodology, results, discussion, limitations, references
- [ ] README final version: setup, how to reproduce, results table
- [ ] Every claim in the abstract matches an experiment actually run

## Phase 9 (optional): Streamlit demo
- [ ] SMILES input, structure drawing, model choice, prediction with score
- Skip if time is short. It is not the core deliverable.

## Common mistakes to avoid
- Fitting PCA or scaling on all data before splitting (leakage)
- Passing hard 0/1 predictions to roc_auc_score
- Judging models on accuracy alone with imbalanced classes
- Changing several quantum settings at once
- Claiming "accelerated discovery" or "quantum advantage" without evidence
- Copying wording from other teams' published project descriptions

## Results log (fill in as you go)
| Model | Features | Qubits | Feature map | Reps | Accuracy | F1 | ROC-AUC | Time |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |
