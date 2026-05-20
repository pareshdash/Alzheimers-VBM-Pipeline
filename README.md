# Alzheimer's VBM Pipeline: Algorithmic Vulnerability & Network Mapping

This repository contains an educational, "white-box" neuroimaging pipeline designed to investigate Alzheimer's Disease (AD) as a **"Disconnection Syndrome."** The project demonstrates how dataset bias and simplistic machine learning algorithms can fail to detect well-established clinical markers, even when the underlying biological trends are successfully mapped.

The work is divided into two primary phases, as described in the accompanying manuscript.

---

## Data Acquisition

To run this pipeline, you must acquire the datasets and place them in the `data/` directory as follows:

### Phase 1 (OpenNeuro ds006148)
The OpenNeuro data can be acquired automatically using the included fetch script. This will download the T1w structural scans and essential metadata.
1.  Ensure you have `openneuro-py` installed (`pip install openneuro-py`).
2.  Run `python 1_openneuro_benchmarking/1_fetch_openneuro.py`.

### Phase 2 (ADNI)
ADNI data is **not** included in this repository and cannot be downloaded automatically due to strict licensing agreements.
1.  **Apply for Access:** Register and apply for data access at the [ADNI LONI Image and Data Archive (IDA)](https://adni.loni.usc.edu/).
2.  **Download Scans:** Once approved, download the T1-weighted structural MRI scans for the desired subjects.
3.  **Place Data:** Move the downloaded ADNI subject folders into `data/ADNI/`. The pipeline expects the standard ADNI directory structure (e.g., `data/ADNI/Subject_ID/Scan_Type/Date/Session_ID/`).


---

## Phase 1: Pipeline Benchmarking and Network Mapping (OpenNeuro)
This phase uses a balanced subset of the OpenNeuro dataset (`ds006148`) to establish a baseline for structural feature extraction and population-level connectivity mapping.

### Manual Execution (Phase 1)
Run these commands in sequence from the project root:

```powershell
# 1. Fetch the ds006148 dataset (T1w scans and metadata)
python 1_openneuro_benchmarking/1_fetch_openneuro.py

# 2. Preprocess scans (Skull-stripping and K-Means segmentation)
python 1_openneuro_benchmarking/2_preprocess_openneuro.py

# 3. Perform VBM Analysis (Extract GMD and benchmark results)
python 1_openneuro_benchmarking/3_vbm_analysis_openneuro.py

# 4. Map Neural Connectivity (Structural Covariance Analysis)
python 1_openneuro_benchmarking/4_connectivity_openneuro.py
```

---

## Phase 2: Pipeline Validation and Network Recovery (ADNI)
This phase validates the pipeline on a larger, clinically balanced cohort from ADNI to recover the "Disconnection Syndrome" signature (breakdown of Hippocampus-PFC connectivity) and perform an audit of Machine Learning diagnostic vulnerability.

### Manual Execution (Phase 2)
Run these commands in sequence from the project root:

```powershell
# 1. Prepare ADNI data (Convert DICOM to NIfTI and parse clinical metadata)
python 2_adni_validation/1_prepare_adni.py

# 2. Preprocess ADNI scans
python 2_adni_validation/2_preprocess_adni.py

# 3. Run Machine Learning Audit (Random Forest diagnostic accuracy)
python 2_adni_validation/3_ml_analysis_adni.py

# 4. Recover Disconnection Network (Map breakdown of structural covariance)
python 2_adni_validation/4_connectivity_adni.py
```

---

## Project Structure
*   `1_openneuro_benchmarking/`: Scripts for Phase 1 analysis.
*   `2_adni_validation/`: Scripts for Phase 2 analysis and ML audit.
*   `data/`: Directory for raw and processed imaging data (organized by dataset).
Notes: 
-The VBM and connectivity pipelines are intentionally written as "white box" scripts. This means that all analysis parameters, thresholds, and processing steps are explicitly defined in the Python scripts.
-Actual data files are not included due to file size and licensing restrictions. Please refer to the data acquisition section for instructions on how to download and prepare the datasets.

## Requirements
*   Python 3.x
*   Dependencies: `nilearn`, `nibabel`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `dicom2nifti`, `openneuro-py`.
