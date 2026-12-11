# NeuroScan Diagnostic Suite - Comprehensive Multi-Phenotype Benchmark Report

This benchmark assesses the **UNet3D_v5 + Marginal Recovery Readout (MRD)** clinical segmentation engine across **18 diverse clinical phenotypes** spanning all morphological presentations of brain lesions:

### Phenotype Spectrum Breakdown
1. **Hyper-Enhancing / Satellite Gliomas**: Active hyper-attenuation contrast rim with high focal satellites.
2. **Cavitary / Predominantly Necrotic Core**: Extensive central fluid necrosis with peripheral tumor mantle.
3. **Diffuse Infiltrative / Low-Grade Pattern**: Non-enhancing vasogenic infiltration and trace contrast enhancement.
4. **Small Focal / Early Detection**: Early pathological volume burdens under 15 cm³.
5. **Massive Hemispheric Tumor Burden**: Giant hemispheric lesions extending over 200 cm³ with midline shift.
6. **Standard Clinical Benchmarks**: Classic glioblastoma presentations for standardized evaluation.

---

### Complete Benchmark Results Table

| Case # | Clinical Phenotype / File | Key Axial Slice | ET Dice (Enhancing) | WT Dice (Whole Tumor) | GT ET Volume | AI Pred ET | GT WT Volume | AI Pred WT | 3-Panel Visual ([MRI] [GT] [AI]) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 01 | `case_01_BraTS-GLI-00404-000_hyper_enhancing_satellites_T1ce.nii.gz` | Slice 93 | **74.6%** | **36.2%** | 31.59 cm³ | 19.4 cm³ | 148.74 cm³ | 36.29 cm³ | [`case_01_BraTS-GLI-00404-000_hyper_enhancing_satellites_slice_93.png`](./case_01_BraTS-GLI-00404-000_hyper_enhancing_satellites_slice_93.png) |
| 02 | `case_02_BraTS-GLI-00444-000_hyper_enhancing_multilobular_T1ce.nii.gz` | Slice 59 | **81.0%** | **27.5%** | 16.74 cm³ | 20.37 cm³ | 20.47 cm³ | 121.36 cm³ | [`case_02_BraTS-GLI-00444-000_hyper_enhancing_multilobular_slice_59.png`](./case_02_BraTS-GLI-00444-000_hyper_enhancing_multilobular_slice_59.png) |
| 03 | `case_03_BraTS-GLI-00210-000_hyper_enhancing_focal_T1ce.nii.gz` | Slice 68 | **89.9%** | **71.6%** | 23.08 cm³ | 24.07 cm³ | 31.23 cm³ | 40.76 cm³ | [`case_03_BraTS-GLI-00210-000_hyper_enhancing_focal_slice_68.png`](./case_03_BraTS-GLI-00210-000_hyper_enhancing_focal_slice_68.png) |
| 04 | `case_04_BraTS-GLI-00366-000_cavitary_necrotic_massive_T1ce.nii.gz` | Slice 78 | **0.0%** | **1.2%** | 1.63 cm³ | 0.09 cm³ | 102.85 cm³ | 191.81 cm³ | [`case_04_BraTS-GLI-00366-000_cavitary_necrotic_massive_slice_78.png`](./case_04_BraTS-GLI-00366-000_cavitary_necrotic_massive_slice_78.png) |
| 05 | `case_05_BraTS-GLI-00134-000_cavitary_necrotic_central_T1ce.nii.gz` | Slice 63 | **34.3%** | **13.7%** | 11.99 cm³ | 2.66 cm³ | 157.75 cm³ | 323.46 cm³ | [`case_05_BraTS-GLI-00134-000_cavitary_necrotic_central_slice_63.png`](./case_05_BraTS-GLI-00134-000_cavitary_necrotic_central_slice_63.png) |
| 06 | `case_06_BraTS-GLI-01021-000_cavitary_necrotic_glioblastoma_T1ce.nii.gz` | Slice 72 | **86.9%** | **44.1%** | 70.71 cm³ | 65.48 cm³ | 168.34 cm³ | 279.52 cm³ | [`case_06_BraTS-GLI-01021-000_cavitary_necrotic_glioblastoma_slice_72.png`](./case_06_BraTS-GLI-01021-000_cavitary_necrotic_glioblastoma_slice_72.png) |
| 07 | `case_07_BraTS-GLI-00017-001_infiltrative_non_enhancing_T1ce.nii.gz` | Slice 60 | **0.0%** | **3.4%** | 0.0 cm³ | 0.05 cm³ | 66.34 cm³ | 324.11 cm³ | [`case_07_BraTS-GLI-00017-001_infiltrative_non_enhancing_slice_60.png`](./case_07_BraTS-GLI-00017-001_infiltrative_non_enhancing_slice_60.png) |
| 08 | `case_08_BraTS-GLI-00048-001_infiltrative_low_grade_edema_T1ce.nii.gz` | Slice 42 | **100.0%** | **0.8%** | 0.0 cm³ | 0.0 cm³ | 18.96 cm³ | 359.18 cm³ | [`case_08_BraTS-GLI-00048-001_infiltrative_low_grade_edema_slice_42.png`](./case_08_BraTS-GLI-00048-001_infiltrative_low_grade_edema_slice_42.png) |
| 09 | `case_09_BraTS-GLI-00412-000_infiltrative_trace_enhancing_T1ce.nii.gz` | Slice 86 | **0.0%** | **0.0%** | 0.02 cm³ | 0.0 cm³ | 50.95 cm³ | 0.0 cm³ | [`case_09_BraTS-GLI-00412-000_infiltrative_trace_enhancing_slice_86.png`](./case_09_BraTS-GLI-00412-000_infiltrative_trace_enhancing_slice_86.png) |
| 10 | `case_10_BraTS-GLI-00285-000_small_focal_early_T1ce.nii.gz` | Slice 79 | **0.0%** | **0.9%** | 2.12 cm³ | 0.0 cm³ | 6.49 cm³ | 69.36 cm³ | [`case_10_BraTS-GLI-00285-000_small_focal_early_slice_79.png`](./case_10_BraTS-GLI-00285-000_small_focal_early_slice_79.png) |
| 11 | `case_11_BraTS-GLI-00380-000_small_focal_minimal_edema_T1ce.nii.gz` | Slice 61 | **0.0%** | **0.0%** | 0.98 cm³ | 0.04 cm³ | 9.43 cm³ | 33.5 cm³ | [`case_11_BraTS-GLI-00380-000_small_focal_minimal_edema_slice_61.png`](./case_11_BraTS-GLI-00380-000_small_focal_minimal_edema_slice_61.png) |
| 12 | `case_12_BraTS-GLI-00299-000_small_focal_peripheral_T1ce.nii.gz` | Slice 59 | **55.7%** | **28.5%** | 7.13 cm³ | 6.33 cm³ | 59.34 cm³ | 31.15 cm³ | [`case_12_BraTS-GLI-00299-000_small_focal_peripheral_slice_59.png`](./case_12_BraTS-GLI-00299-000_small_focal_peripheral_slice_59.png) |
| 13 | `case_13_BraTS-GLI-00060-000_massive_hemispheric_edema_T1ce.nii.gz` | Slice 66 | **82.6%** | **57.2%** | 61.83 cm³ | 59.22 cm³ | 240.37 cm³ | 200.45 cm³ | [`case_13_BraTS-GLI-00060-000_massive_hemispheric_edema_slice_66.png`](./case_13_BraTS-GLI-00060-000_massive_hemispheric_edema_slice_66.png) |
| 14 | `case_14_BraTS-GLI-00095-001_massive_bilateral_extension_T1ce.nii.gz` | Slice 74 | **87.4%** | **56.1%** | 44.06 cm³ | 34.82 cm³ | 242.34 cm³ | 116.08 cm³ | [`case_14_BraTS-GLI-00095-001_massive_bilateral_extension_slice_74.png`](./case_14_BraTS-GLI-00095-001_massive_bilateral_extension_slice_74.png) |
| 15 | `case_15_BraTS-GLI-00000-000_benchmark_standard_glioma_T1ce.nii.gz` | Slice 74 | **93.6%** | **56.4%** | 32.73 cm³ | 32.0 cm³ | 57.3 cm³ | 115.53 cm³ | [`case_15_BraTS-GLI-00000-000_benchmark_standard_glioma_slice_74.png`](./case_15_BraTS-GLI-00000-000_benchmark_standard_glioma_slice_74.png) |
| 16 | `case_16_BraTS-GLI-00002-000_benchmark_moderate_core_T1ce.nii.gz` | Slice 78 | **53.8%** | **27.2%** | 23.65 cm³ | 9.16 cm³ | 190.59 cm³ | 88.4 cm³ | [`case_16_BraTS-GLI-00002-000_benchmark_moderate_core_slice_78.png`](./case_16_BraTS-GLI-00002-000_benchmark_moderate_core_slice_78.png) |
| 17 | `case_17_BraTS-GLI-00003-000_benchmark_deep_frontal_T1ce.nii.gz` | Slice 109 | **90.9%** | **38.3%** | 24.25 cm³ | 22.33 cm³ | 99.24 cm³ | 127.11 cm³ | [`case_17_BraTS-GLI-00003-000_benchmark_deep_frontal_slice_109.png`](./case_17_BraTS-GLI-00003-000_benchmark_deep_frontal_slice_109.png) |
| 18 | `case_18_BraTS-GLI-00005-000_benchmark_parietal_lesion_T1ce.nii.gz` | Slice 100 | **68.2%** | **37.6%** | 23.85 cm³ | 15.58 cm³ | 124.78 cm³ | 70.72 cm³ | [`case_18_BraTS-GLI-00005-000_benchmark_parietal_lesion_slice_100.png`](./case_18_BraTS-GLI-00005-000_benchmark_parietal_lesion_slice_100.png) |

---
Generated automatically by NeuroScan Verification Suite.