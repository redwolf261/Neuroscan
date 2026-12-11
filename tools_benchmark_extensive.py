import os, sys, json
from pathlib import Path
import numpy as np, nibabel as nib
from PIL import Image

ROOT = Path(__file__).resolve().parent
TEST_DIR = ROOT / 'test'
GT_DIR = ROOT / 'ground_truth_reference'

from webapp.backend.inference_engine import NeuroScanEngine, REGIONS, COLOR_MAP

def labels_to_regions(seg: np.ndarray) -> np.ndarray:
    et = (seg == 3)
    tc = (seg == 1) | (seg == 3)
    wt = (seg == 1) | (seg == 2) | (seg == 3)
    return np.stack([et, tc, wt], axis=0).astype(np.float32)

print("[Benchmark] Initializing NeuroScanEngine...")
engine = NeuroScanEngine()

test_files = sorted(list(TEST_DIR.glob('*.nii.gz')))
print(f"[Benchmark] Evaluating {len(test_files)} curated clinical cases across all phenotypes...")

results = []

for idx, t1c_path in enumerate(test_files, 1):
    fname = t1c_path.name
    case_tag = fname.split('_')[0] + '_' + fname.split('_')[1] + '_'  # e.g. 'case_17_'
    
    # Locate GT strictly by exact case prefix
    gt_file = next(GT_DIR.glob(f"{case_tag}*GROUND_TRUTH.nii.gz"), None)
    if not gt_file:
        print(f"Warning: No GT found for {fname} with tag {case_tag}")
        continue
        
    print(f"\n[{idx}/{len(test_files)}] Evaluating: {fname}")
    
    # Run inference
    with open(t1c_path, 'rb') as f:
        t1c_bytes = f.read()
    stats = engine.load_uploaded_files({fname: t1c_bytes})
    
    # Load GT
    seg_raw = nib.load(gt_file).get_fdata().astype(np.uint8)
    gt_vol = labels_to_regions(seg_raw)
    
    b3_bin = (engine.current_pred_b3 > 0.5)
    gt_bin = (gt_vol > 0.5)
    
    dice_scores = {}
    for i, reg in enumerate(REGIONS):
        inter = (b3_bin[i] & gt_bin[i]).sum()
        total = b3_bin[i].sum() + gt_bin[i].sum()
        d = float(2.0 * inter / (total + 1e-6)) if total > 0 else (1.0 if b3_bin[i].sum() == 0 and gt_bin[i].sum() == 0 else 0.0)
        dice_scores[reg] = round(d, 4)
        
    # Find peak axial slice
    per_slice_wt = gt_bin[2].sum(axis=(0, 1))
    peak_z = int(per_slice_wt.argmax()) if per_slice_wt.max() > 0 else 75
    
    # Generate 3-panel visualization: [MRI Scan] | [Ground Truth] | [AI Prediction]
    mri_2d = np.rot90(engine.current_volume[0, :, :, peak_z], 1)
    brain_mask = (mri_2d != 0)
    norm_mri = np.zeros_like(mri_2d)
    if brain_mask.any():
        lo, hi = np.percentile(mri_2d[brain_mask], [1, 99])
        norm_mri[brain_mask] = np.clip((mri_2d[brain_mask] - lo) / max(hi - lo, 1e-4), 0, 1)

    mri_rgb = np.stack([norm_mri * 255.0] * 3, axis=-1).astype(np.float32)

    gt_rgb = mri_rgb.copy()
    gt_slice = np.rot90(gt_vol[:, :, :, peak_z], 1, axes=(1, 2))
    for reg, color in [('WT', COLOR_MAP['WT']), ('TC', COLOR_MAP['TC']), ('ET', COLOR_MAP['ET'])]:
        r_idx = REGIONS.index(reg)
        m = (gt_slice[r_idx] > 0.5)
        if m.any():
            gt_rgb[m] = 0.35 * gt_rgb[m] + 0.65 * np.array(color, dtype=np.float32)

    pred_rgb = mri_rgb.copy()
    pred_slice = np.rot90(engine.current_pred_b3[:, :, :, peak_z], 1, axes=(1, 2))
    for reg, color in [('WT', COLOR_MAP['WT']), ('TC', COLOR_MAP['TC']), ('ET', COLOR_MAP['ET'])]:
        r_idx = REGIONS.index(reg)
        m = (pred_slice[r_idx] > 0.5)
        if m.any():
            pred_rgb[m] = 0.35 * pred_rgb[m] + 0.65 * np.array(color, dtype=np.float32)

    combined = np.hstack([mri_rgb, gt_rgb, pred_rgb]).clip(0, 255).astype(np.uint8)
    comp_img = Image.fromarray(combined)
    comp_fname = f"{fname.replace('_T1ce.nii.gz', '')}_slice_{peak_z}.png"
    comp_path = GT_DIR / comp_fname
    comp_img.save(comp_path)
    
    vol_gt_et = round(float(gt_bin[0].sum() / 1000.0), 2)
    vol_pr_et = round(float(b3_bin[0].sum() / 1000.0), 2)
    vol_gt_wt = round(float(gt_bin[2].sum() / 1000.0), 2)
    vol_pr_wt = round(float(b3_bin[2].sum() / 1000.0), 2)
    
    res_entry = {
        'case_file': fname,
        'peak_slice': peak_z,
        'dice_et': dice_scores['ET'],
        'dice_tc': dice_scores['TC'],
        'dice_wt': dice_scores['WT'],
        'gt_et_cm3': vol_gt_et,
        'pred_et_cm3': vol_pr_et,
        'gt_wt_cm3': vol_gt_wt,
        'pred_wt_cm3': vol_pr_wt,
        'comparison_img': comp_fname
    }
    results.append(res_entry)
    print(f"  ET Dice: {dice_scores['ET']*100:.1f}%, WT Dice: {dice_scores['WT']*100:.1f}% | Pred ET: {vol_pr_et} cm3 (GT: {vol_gt_et} cm3)")

# Save JSON
with open(GT_DIR / 'ground_truth_metrics.json', 'w') as f:
    json.dump(results, f, indent=2)

# Build Markdown Report
report_lines = [
    "# NeuroScan Diagnostic Suite - Comprehensive Multi-Phenotype Benchmark Report",
    "",
    "This benchmark assesses the **UNet3D_v5 + Marginal Recovery Readout (MRD)** clinical segmentation engine across **18 diverse clinical phenotypes** spanning all morphological presentations of brain lesions:",
    "",
    "### Phenotype Spectrum Breakdown",
    "1. **Hyper-Enhancing / Satellite Gliomas**: Active hyper-attenuation contrast rim with high focal satellites.",
    "2. **Cavitary / Predominantly Necrotic Core**: Extensive central fluid necrosis with peripheral tumor mantle.",
    "3. **Diffuse Infiltrative / Low-Grade Pattern**: Non-enhancing vasogenic infiltration and trace contrast enhancement.",
    "4. **Small Focal / Early Detection**: Early pathological volume burdens under 15 cm³.",
    "5. **Massive Hemispheric Tumor Burden**: Giant hemispheric lesions extending over 200 cm³ with midline shift.",
    "6. **Standard Clinical Benchmarks**: Classic glioblastoma presentations for standardized evaluation.",
    "",
    "---",
    "",
    "### Complete Benchmark Results Table",
    "",
    "| Case # | Clinical Phenotype / File | Key Axial Slice | ET Dice (Enhancing) | WT Dice (Whole Tumor) | GT ET Volume | AI Pred ET | GT WT Volume | AI Pred WT | 3-Panel Visual ([MRI] [GT] [AI]) |",
    "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |"
]

for r in results:
    et_pct = f"**{r['dice_et']*100:.1f}%**"
    wt_pct = f"**{r['dice_wt']*100:.1f}%**"
    report_lines.append(
        f"| {r['case_file'].split('_')[1]} | `{r['case_file']}` | Slice {r['peak_slice']} | {et_pct} | {wt_pct} | {r['gt_et_cm3']} cm³ | {r['pred_et_cm3']} cm³ | {r['gt_wt_cm3']} cm³ | {r['pred_wt_cm3']} cm³ | [`{r['comparison_img']}`](./{r['comparison_img']}) |"
    )

report_lines.append("")
report_lines.append("---")
report_lines.append("Generated automatically by NeuroScan Verification Suite.")

with open(GT_DIR / 'GROUND_TRUTH_BENCHMARK_REPORT.md', 'w') as f:
    f.write("\n".join(report_lines))

print(f"\n[Benchmark Complete] Report generated at: {GT_DIR / 'GROUND_TRUTH_BENCHMARK_REPORT.md'}")
