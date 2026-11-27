# Why Opportunistic Citizen-Science Imagery Fails as Ground Truth for 10 m Sentinel-2 Urban Green Space Mapping

**A Diagnostic Evaluation of Scale, GPS, and Phenological Mismatch**

**Authors:** Kate Polivka ([ORCID: 0009-0004-0143-924X](https://orcid.org/0009-0004-0143-924X)), Joshua White ([ORCID: 0000-0001-7433-9961](https://orcid.org/0000-0001-7433-9961))  
**Affiliation:** Data Science Program, School of Business and Justice Studies, Utica University, Utica, NY, USA

---

## Overview

This repository contains the scripts, tabular datasets, diagnostic outputs, and publication figures supporting our methodological evaluation of fusing opportunistic citizen-science smartphone photography (iNaturalist) with 10 m Sentinel-2 Level-2A multispectral imagery for urban green space mapping in **Ithaca, NY, USA** (*n* = 1,071 observations).

Rather than presenting a direct-fusion success claim, this study diagnoses **why** repurposing zero-shot computer vision labels (SAM + CLIP) from opportunistic biodiversity photos as ground truth for 10 m satellite pixels breaks down—and quantifies the compounding effects of perspective/scale mismatch, GPS positional uncertainty, within-pixel label variance, and seasonal (leaf-on vs. leaf-off) phenological divergence.

### Key Findings

| Evaluation Stage | Setting / Subset | Key Result |
| :--- | :--- | :--- |
| **Baseline Fusion (Regression)** | Random Forest Regressor (`ndvi_mean`, `savi_mean` → `canopy_pct`, held-out *n* = 215) | R² = -0.1441, MAE = 20.11% |
| **Baseline Fusion (Classification)** | Random Forest Classifier (dominant land cover, held-out *n* = 215) | Accuracy = 41.40%, Cohen's κ = 0.0545 |
| **Spatial Duplication & Leakage** | Co-located observations mapped to identical 10 m Sentinel-2 pixels | 39.6% of observations share a pixel, with high within-pixel label variance |
| **GPS Positional Uncertainty** | iNaturalist `location_uncertainty` audit | Only 34.5% of observations have positional uncertainty ≤ 10 m |
| **Diagnostic Ablations** | Cloud-masked, date-matched Sentinel-2 (`n = 911` valid matches) + `GroupKFold` CV by pixel | Even under optimal filters (date-matched, leaf-on, GPS ≤ 10 m), predictive skill remains near zero (R² ≤ 0.04, κ ≤ 0.16) |
| **Spatial Buffering** | 1×1 vs. 3×3 vs. 5×5 Sentinel-2 pixel extraction windows | No meaningful improvement in predictive performance |
| **Phenological Divergence** | Leaf-off observations (NDVI vs. SAM/CLIP canopy cover) | Statistically significant negative correlation (structural vs. optical mismatch) |

---

## Repository Structure

> Adjust folder paths below if you keep files at the repository root instead of subdirectories.

```text
.
├── README.md
├── scripts/
│   ├── Modified-2-CPU-Vit-b-Full-Analysis-Python-Standalone-Script.py
│   ├── run_fast_diagnostics.py
│   └── generate_diagnostic_figures.py
├── data/
│   ├── merged_ground_satellite.csv
│   ├── filtered_ground_truth.csv
│   ├── reextracted_ground_satellite_diagnostics.csv
│   ├── ablation_summary.csv
│   ├── manual_audit_sample_100.csv
│   ├── green_space_analysis_report.txt
│   └── ithaca_observations.json          # Metadata only (if included)
└── figures/
    ├── fig1_ground_cover_distribution.png
    ├── fig2_satellite_index_correlations.png
    ├── fig3_canopy_regression_performance.png
    ├── fig4_confusion_matrix_dual.png
    ├── fig5_feature_importance.png
    ├── fig6_sample_qualitative_overlays.png
    ├── ablation_correlations.png
    └── date_matched_comparison.png
```

---

## File Descriptions

### Scripts (`scripts/`)
- **`Modified-2-CPU-Vit-b-Full-Analysis-Python-Standalone-Script.py`**  
  Original end-to-end pipeline: segments iNaturalist photos using SAM (`vit_b`, 16×16 point grid, IoU threshold 0.86, stability threshold 0.92), classifies masks zero-shot with OpenAI CLIP (`clip-vit-base-patch32`) into three closed prompts (Impervious Surface, Grass/Lawn, Tree Canopy), joins outputs to Sentinel-2 NDVI/SAVI, and trains the baseline Random Forest regressor and classifier (`random_state=42`).
- **`run_fast_diagnostics.py`**  
  Lightweight diagnostic pipeline designed to run on pre-computed SAM/CLIP outputs without re-running vision models. Performs recursive per-observation Sentinel-2 GeoTIFF re-extraction with Scene Classification Layer (SCL) cloud masking, date matching, multi-scale spatial buffering (1×1, 3×3, 5×5 pixels), pixel-grouped cross-validation (`GroupKFold`), GPS/seasonal ablations, and generates the stratified 100-image manual audit sample.
- **`generate_diagnostic_figures.py`**  
  Generates the diagnostic ablation and date-matched comparison figures (`ablation_correlations.png` and `date_matched_comparison.png`) directly from the diagnostic CSV tables.

### Data (`data/`)
- **`merged_ground_satellite.csv`**  
  Baseline paired dataset (*n* = 1,071) containing image IDs (`img_id`), SAM/CLIP percentage cover (`canopy_pct`, `grass_pct`, `impervious_pct`), observation coordinates, and baseline Sentinel-2 `ndvi_mean` and `savi_mean`.
- **`filtered_ground_truth.csv`**  
  Filtered ground-truth subset with `dominant_class` (`0` = Impervious, `1` = Grass/Lawn, `2` = Tree Canopy), `has_canopy` flag, and coordinates.
- **`reextracted_ground_satellite_diagnostics.csv`**  
  Diagnostic dataset produced by `run_fast_diagnostics.py` (*n* = 911 valid cloud-masked matches) including multi-window Sentinel-2 indices, observation dates, seasonal labels (leaf-on/leaf-off), GPS uncertainty, and pixel group IDs.
- **`ablation_summary.csv`**  
  Aggregated diagnostic metrics across ablation subsets (sample size, Pearson *r*, *p*-value, `GroupKFold` R², and Cohen's κ).
- **`manual_audit_sample_100.csv`**  
  Stratified 100-image audit sheet used to quantify organism macro close-up prevalence and zero-shot SAM/CLIP labeling accuracy.
- **`green_space_analysis_report.txt`**  
  Text log of baseline Random Forest regression metrics, classification precision/recall/F1, and held-out support counts (*n* = 215).

### Figures (`figures/`)
- **`fig1_ground_cover_distribution.png`** — Kernel density estimates of SAM/CLIP ground-cover percentages (*n* = 1,071).
- **`fig2_satellite_index_correlations.png`** — Scatterplots of Sentinel-2 NDVI and SAVI vs. SAM/CLIP canopy percentage.
- **`fig3_canopy_regression_performance.png`** — Observed vs. predicted canopy cover from the baseline Random Forest Regressor.
- **`fig4_confusion_matrix_dual.png`** — Raw count and normalized recall confusion matrices for dominant-cover classification.
- **`fig5_feature_importance.png`** — Gini feature importances for Mean NDVI and Mean SAVI.
- **`fig6_sample_qualitative_overlays.png`** — Representative SAM/CLIP segmentation overlays across dominant classes.
- **`ablation_correlations.png`** — Diagnostic correlations across GPS uncertainty, spatial buffer size, and seasonal strata.
- **`date_matched_comparison.png`** — Comparison of baseline extraction vs. cloud-masked, date-matched Sentinel-2 alignment.

---

## Raw Imagery & Data Provenance

To keep the repository lightweight and respect upstream data licenses, **raw iNaturalist photographs** and **per-observation Sentinel-2 GeoTIFF tiles** are not stored directly in this repository:

- **Ground-level imagery metadata:** Sourced from [iNaturalist](https://www.inaturalist.org/) for Ithaca, NY, USA (observation IDs are preserved in `img_id` across all CSV files).
- **Satellite imagery:** Sentinel-2 Level-2A surface reflectance (Bands B04 Red, B08 NIR, and SCL) sourced via the [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a) STAC API.

---

## Reproducing the Results

### 1. Environment Setup

Python 3.10+ is recommended.

**For diagnostics and figure regeneration (CPU-only, fast):**
```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn rasterio
```

**Only if re-running the full SAM + CLIP segmentation pipeline from raw photos:**
```bash
pip install torch torchvision transformers pillow git+https://github.com/facebookresearch/segment-anything.git
```
*(You will also need the SAM `vit_b` checkpoint `sam_vit_b_01ec64.pth` from Meta AI.)*

### 2. Regenerating Diagnostic Figures from Included CSVs

If you do not have the local Sentinel-2 GeoTIFF directory, you can immediately regenerate the diagnostic figures from the included CSV outputs:

```bash
python scripts/generate_diagnostic_figures.py
```

### 3. Re-running Diagnostic Extraction & Ablations

If you have downloaded the per-observation Sentinel-2 GeoTIFF tiles and `ithaca_observations.json`, update the directory paths at the top of `scripts/run_fast_diagnostics.py` and run:

```bash
python scripts/run_fast_diagnostics.py
```

---

## Citation

If you use this code, diagnostic framework, or dataset in your work, please cite:

```bibtex
@article{polivka2026opportunistic,
  title   = {Why Opportunistic Citizen-Science Imagery Fails as Ground Truth for 10 m Sentinel-2 Urban Green Space Mapping: A Diagnostic Evaluation of Scale, GPS, and Phenological Mismatch},
  author  = {Polivka, Kate and White, Joshua},
  journal = {[TODO: Journal Name / EarthArXiv Preprint]},
  year    = {2026},
  doi     = {[TODO: Insert DOI]}
}
```

---

## License

- **Code (`scripts/`):** [TODO: e.g., MIT License]
- **Tabular outputs and figures (`data/`, `figures/`):** [TODO: e.g., CC BY 4.0 — note that any underlying iNaturalist sample photographs retain their original contributor Creative Commons licenses.]

## Contact

For questions regarding the data, scripts, or manuscript, please contact **Kate Polivka**.
