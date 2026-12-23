# PRISM-MOS: code release

Code for the manuscript *PRISM-MOS: Patient-Wise Multi-Objective Selection of Hybrid Deep-Radiomic Features for Brain Tumor MRI Classification with External Validation*.

The repository contains the patient-wise evaluation pipeline, the OHHO-NSGA-II feature selector, the linear SVM classifier, the external-validation scoring, and the scripts that produce every table, statistic and figure of the paper. Raw images and the large feature tables are not included; Section 3 lists where to obtain them.

## 1. Layout

```
Scripts/              analysis code, one module or script per task (see Section 5)
Notebooks/            leak-free stages, nested search, ablation
original_pipeline/    original feature-extraction and baseline notebooks
external_data_prep/   BRISC cleaning and near-duplicate audit against Figshare
Results/              result tables and search caches needed to rebuild tables and figures
Figures/              output folder for the figure scripts
patient_id_map.csv    slice-to-patient map of the Figshare dataset (3,064 slices, 233 patients)
requirements_main.txt        main environment (Python 3.12)
requirements_radiomics.txt   PyRadiomics environment (Python 3.9)
setup_radiomics_env.sh       creates the PyRadiomics environment
```

## 2. Environment

Developed and run on Windows 11 with an Intel Core i5-11400H CPU (12 threads), 32 GB RAM and an NVIDIA RTX 3050 Laptop GPU (4 GB). The GPU is used only for the ResNet-50 feature extraction.

Two environments are needed because PyRadiomics 3.1.0 provides prebuilt Windows wheels only for Python 3.9.

```
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements_main.txt
bash setup_radiomics_env.sh
```

Main environment: Python 3.12, TensorFlow 2.22.0, Keras 3.16.0, scikit-learn 1.10.0, pymoo 0.6.2, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2.
PyRadiomics environment: Python 3.9, PyRadiomics 3.1.0, SimpleITK 2.4.1, NumPy 1.26.4.

### Paths

All data locations are defined in `Scripts/config.py` and can be overridden with environment variables.

| Variable | Meaning | Default |
|---|---|---|
| `PRISM_DATA_ROOT` | folder with the Figshare data and the raw feature table | `<repo>\data\core` |
| `PRISM_FIGSHARE_DIR` | folder with the Figshare `.mat` files | `<DATA_ROOT>\figshare_dataset_complete` |
| `PRISM_RAW_FEATURES` | raw 2,420-feature table of Figshare | `<DATA_ROOT>\figshare_brain_tumor_hybrid_features.csv` |
| `PRISM_BRATS_CSV` | combined BraTS feature table | `<DATA_ROOT>\BRATS COMPARISON\BraTS_Combined_2420.csv` |
| `PRISM_EXTERNAL_ROOT` | folder with `brisc_raw` and the audited manifest | `<repo>\data\External Validation` |
| `PRISM_BRISC_MANIFEST` | audited BRISC manifest | `<EXTERNAL_ROOT>\brisc_manifest_with_overlap_flag.csv` |
| `PRISM_MANUSCRIPT_DIR` | manuscript folder (only used by `find_original_examples.py`) | `d:\AI PROJECTS\RESEARCHPAPER1\MDPI Format` |

The notebooks set the same locations in their first code cell. Run scripts from the repository root, and notebooks from the `Notebooks` folder.

## 3. Data

| Data | Source |
|---|---|
| Figshare brain tumor dataset (3,064 slices, 233 patients) | https://doi.org/10.6084/m9.figshare.1512427.v5 |
| BRISC 2025 (T1-weighted images with masks) | Fateh et al., *Scientific Data* 13, 361 (2026), https://doi.org/10.1038/s41597-026-06753-y |
| BraTS 2024 (BraTS-GLI post-treatment training data and BraTS-MEN-RT training data) | Synapse project `syn53708249`; access requires accepting the BraTS 2024 data-use terms |

Place the Figshare `.mat` files in `PRISM_FIGSHARE_DIR`, the BRISC archive in `<EXTERNAL_ROOT>\brisc_raw\brisc2025`, and extract the BraTS patients that are used (one T1c volume and one segmentation per patient).

## 4. Reproducing the results

### 4.1 Tables and statistics from the stored results (minutes, no raw data needed)

```
python Scripts/reproduce_statistics.py
```

Recomputes the stage comparison, the paired tests, the reference-selector results, the held-out and external metrics, the pooled confusion matrix and the feature-stability counts from `Results/`, prints them and writes `Results/reproduced_statistics.txt`.

### 4.2 Full pipeline

Run in this order. Approximate run times are for the hardware above.

| Step | Command | Output |
|---|---|---|
| 1. Raw features | run `original_pipeline/1.FeatureExtractionFigShare.ipynb` | the raw feature table (`PRISM_RAW_FEATURES`) |
| 2. Patient map | `python Scripts/make_patient_map.py` (add `--check` to compare with the shipped file) | `patient_id_map.csv` |
| 3. Leakage stages | run `Notebooks/2_leak_free_cleaning_and_filter.ipynb` | `Results/nb2_leak_free_stages_*.csv` |
| 4. Ablation C1 to C4 and reference selectors | run `Notebooks/5_ablation_nested.ipynb` (about 31 min per fold for C1 to C4 together, plus the baselines) | `Results/nb5_cache`, `Results/nb5_ablation_*.csv` |
| 5. Fronts with feature masks | `python Scripts/rerun_fronts.py` | `Results/nb6_cache` (C1, C4) |
| 6. PRISM-MOS runs | `python Scripts/run_ws.py C4_ws_rep C4_ws_rep_strict` (about 25 and 22 min per fold) | `Results/nb6_cache` |
| 7. Reference selectors at matched C | `python Scripts/rescore_baselines.py` | `Results/nb6_baselines_matched_C_*.csv` |
| 8. Summary tables | `python Scripts/ablation_full_metrics.py`, then `python Scripts/add_strict_row.py` | `Results/nb5_ablation_full_metrics.csv`, `Results/nb5_ablation_confusion_matrices.csv`, `Results/nb5_ablation_overall_metrics.csv` |
| 9. Knee and max-F1 tables | `python Scripts/make_selection_tables.py` | `Results/nb7_selection_modes_*.csv` |
| 10. Weights and stability | `python Scripts/compute_weight_analysis.py` | `Results/nb7_weights_per_fold.csv` |
| 11. Statistics | `python Scripts/reproduce_statistics.py` | `Results/reproduced_statistics.txt` |
| 11a. Convergence and hypervolume | `python Scripts/run_convergence_seeds.py convergence 0,1,2,3,4` (about 4.5 h; add `--toy` for a smoke test), then `python Scripts/analyze_convergence.py` | `Results/nb8_cache`, `Results/nb8_convergence_history.csv`, `Results/nb8_reproduction_check.csv` |
| 11b. Seed robustness | `python Scripts/run_convergence_seeds.py seeds 43,44,45` (about 5.5 h), then `python Scripts/analyze_seeds.py` | `Results/nb8_seed_robustness_folds.csv`, `Results/nb8_seed_robustness.txt` |

External validation:

| Step | Command | Output |
|---|---|---|
| 12. BRISC audit | `python external_data_prep/_build_clean_brisc_subset.py` | audited manifest (2,573 images) in `PRISM_EXTERNAL_ROOT` |
| 13. BRISC radiomics | `.venv_radiomics/Scripts/python.exe Scripts/radiomics_extract.py brisc 6` | `Results/external/brisc_radiomic_features.csv` |
| 14. BRISC deep features | `python Scripts/deep_extract.py brisc` | `Results/external/brisc_deep_features.csv` |
| 15. BRISC scoring | `python Scripts/score_brisc_external.py` | `Results/external/brisc_external_*.csv` |
| 16. BraTS features | run `original_pipeline/BraTS_Feature_Extraction.ipynb` once per collection (glioma class 0, meningioma class 1) after setting the data folder, file-name pattern, class label and output name in its first cells, then `python Scripts/combine_brats_features.py` | `PRISM_BRATS_CSV` |
| 17. BraTS scoring | `python Scripts/score_brats_external.py` | `Results/external/brats_external_*.csv` |

The extraction scripts accept a `validate` mode that recomputes a few Figshare slices and compares them with the existing feature table.

### 4.3 Figures

| Figure | Script |
|---|---|
| Dataset examples and statistics | `make_dataset_figure.py` (uses `dataset_stats.py`, `find_original_examples.py`) |
| Framework overview | `make_main_figure.py` |
| Wrapper flowchart | `make_wrapper_flowchart.py` |
| PCA of the feature space | `make_pca_figure.py` |
| Pareto fronts, fold stability, parallel coordinates | `make_ablation_figures.py` |
| Held-out confusion matrix | `make_confusion_figure.py` |
| Selected features and weights | `make_weights_figure.py` |
| External-validation protocol | `make_external_protocol_figure.py` |
| Convergence and hypervolume curves | `make_convergence_figure.py` (after step 11a) |

Each script writes PNG (600 dpi), PDF and SVG files to `Figures/`.

## 5. Scripts

| File | Purpose |
|---|---|
| `config.py` | data locations |
| `figshare_io.py` | reading of the Figshare `.mat` files |
| `leak_free_pipeline.py` | cleaning, F-score filter and SVM, fitted on training rows only |
| `grouped_nsga.py` | nested patient-grouped search: OHHO-NSGA-II, warm start, strict protocol |
| `run_convergence_seeds.py`, `analyze_convergence.py`, `analyze_seeds.py`, `make_convergence_figure.py` | per-generation history of the search, check that it reproduces the stored fronts, search-seed robustness, convergence figure |
| `baselines.py` | L1-SVM, top-k F-score, RFE and random-subset selectors |
| `radiomics_extract.py`, `deep_extract.py` | PyRadiomics and ResNet-50 extraction for BRISC |
| `score_brisc_external.py`, `score_brats_external.py` | frozen per-fold models applied to the external collections |

## 6. Notes

- Every run uses seed 42 and five outer folds (`StratifiedGroupKFold`). The strict protocol fits the filters and the warm start on a separate 25% of the training patients and scores the search on the other 75%.
- Search time per fold on the hardware above: C1 5.8 min, C2 6.3 min, C3 6.9 min, C4 12.3 min, PRISM-MOS non-strict 25.1 min, PRISM-MOS 21.8 min.
- `Results/nb5_ablation_overall_metrics.csv` contains summary columns that were edited by hand after the scripts ran. The numbers in the manuscript tables that come from it can be recomputed with `make_selection_tables.py` and `reproduce_statistics.py`.
- The convergence and hypervolume curves (seed 42, all five folds, C1 to C4 and PRISM-MOS) and the robustness of PRISM-MOS to the search seed (seeds 42 to 45) were run for the patient-wise protocol; the history runs reproduce the stored final fronts exactly (`Results/nb8_reproduction_check.csv`).
- The raw Figshare, BRISC and BraTS data and the large feature tables are not redistributed. The BraTS data are subject to the data-use terms of the challenge.

## 7. Checks performed on this release

- `make_patient_map.py --check` reproduces the shipped `patient_id_map.csv` exactly.
- `_build_clean_brisc_subset.py` reproduces the audited BRISC manifest exactly (identical file, 2,573 clean segmentation images).
- `combine_brats_features.py` reproduces the combined BraTS table (maximum absolute difference 6e-11).
- `setup_radiomics_env.sh` builds the PyRadiomics environment from scratch.
- `make_selection_tables.py` and `compute_weight_analysis.py` regenerate their result tables identically; the figure scripts run without errors.

## 8. License and citation

### Changes in version 1.0.1

- Default data locations are now relative to the repository (`data/core`, `data/External Validation`); each can still be set with the `PRISM_*` variables.
- Notebook 1 and `evaluate_patient_wise.py`, which re-scored the old slice-wise-selected features, were removed; the leak-free notebooks 2, 3 and 5 supersede them. The optional mRMR comparison cell in notebook 2 skips itself when the old file is absent.
- Added the convergence, hypervolume and seed-robustness scripts and results (`Scripts/run_convergence_seeds.py` and the three analysis scripts, `Results/nb8_*`).
- `run_outer_fold` takes an optional per-generation callback and a cache suffix; the default behaviour is unchanged.

Released under the MIT License (see `LICENSE`). Citation information is in `CITATION.cff`.

Archived on Zenodo: https://doi.org/10.5281/zenodo.25462242 (version 1.0.0). The DOI of all versions is https://doi.org/10.5281/zenodo.25462241.
