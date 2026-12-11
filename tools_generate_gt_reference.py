import os, shutil, glob, json
from pathlib import Path
import numpy as np, nibabel as nib
from PIL import Image

ROOT = Path(__file__).resolve().parent
TEST_DIR = ROOT / 'test'
QUICK_DIR = TEST_DIR / 'quick_single_files'
REF_DIR = TEST_DIR / 'ground_truth_reference'
REF_DIR.mkdir(exist_ok=True)

from webapp.backend.inference_engine import NeuroScanEngine, REGIONS, COLOR_MAP

def labels_to_regions(seg: np.ndarray) -> np.ndarray:
    et = (seg == 3)
    tc = (seg == 1) | (seg == 3)
    wt = (seg == 1) | (seg == 2) | (seg == 3)
    return np.stack([et, tc, wt], axis=0).astype(np.float32)

engine = NeuroScanEngine()
cases = sorted([d for d in TEST_DIR.iterdir() if d.is_dir() and d.name.startswith('case_')])
print(f"Found {len(cases)} cases to process for ground truth reference.")

report_rows = []

for case_dir in cases:
    seg_file = next(case_dir.glob('*-seg.nii.gz'), None)
    t1c_file = next(case_dir.glob('*-t1c.nii.gz'), None)
    if not seg_file or not t1c_file:
        continue

    # Copy clean ground truth to quick_single_files and ground_truth_reference
    clean_gt_name = f"{case_dir.name}_GROUND_TRUTH.nii.gz"
    shutil.copy2(seg_file, QUICK_DIR / clean_gt_name)
    shutil.copy2(seg_file, REF_DIR / clean_gt_name)

    # Run inference on t1c
    with open(t1c_file, 'rb') as f:
        t1c_bytes = f.read()
    stats = engine.load_uploaded_files({t1c_file.name: t1c_bytes})

    # Attach the ground truth array
    seg_data = nib.load(seg_file).get_fdata().astype(np.uint8)
    engine.current_gt = labels_to_regions(seg_data)

    # Calculate exact Dice
    b3_bin = (engine.current_pred_b3 > 0.5)
    gt_bin = (engine.current_gt > 0.5)

    dice_scores = {}
    for i, reg in enumerate(REGIONS):
        inter = (b3_bin[i] & gt_bin[i]).sum()
        total = b3_bin[i].sum() + gt_bin[i].sum()
        d = float(2.0 * inter / (total + 1e-6)) if total > 0 else 1.0
        dice_scores[reg] = d

    # Peak axial slice along Z
    per_slice_wt = gt_bin[2].sum(axis=(0, 1))
    peak_z = int(per_slice_wt.argmax()) if per_slice_wt.max() > 0 else 77

    # Extract slices
    # 1. MRI slice
    mri_2d = np.rot90(engine.current_volume[0, :, :, peak_z], 1)
    brain_mask = (mri_2d != 0)
    norm_mri = np.zeros_like(mri_2d)
    if brain_mask.any():
        lo, hi = np.percentile(mri_2d[brain_mask], [1, 99])
        norm_mri[brain_mask] = np.clip((mri_2d[brain_mask] - lo) / max(hi - lo, 1e-4), 0, 1)

    mri_rgb = np.stack([norm_mri * 255.0] * 3, axis=-1).astype(np.float32)

    # 2. GT overlay
    gt_rgb = mri_rgb.copy()
    gt_slice = np.rot90(engine.current_gt[:, :, :, peak_z], 1, axes=(1, 2))
    for reg, color in [('WT', COLOR_MAP['WT']), ('TC', COLOR_MAP['TC']), ('ET', COLOR_MAP['ET'])]:
        r_idx = REGIONS.index(reg)
        m = (gt_slice[r_idx] > 0.5)
        if m.any():
            gt_rgb[m] = 0.35 * gt_rgb[m] + 0.65 * np.array(color, dtype=np.float32)

    # 3. Pred overlay
    pred_rgb = mri_rgb.copy()
    pred_slice = np.rot90(engine.current_pred_b3[:, :, :, peak_z], 1, axes=(1, 2))
    for reg, color in [('WT', COLOR_MAP['WT']), ('TC', COLOR_MAP['TC']), ('ET', COLOR_MAP['ET'])]:
        r_idx = REGIONS.index(reg)
        m = (pred_slice[r_idx] > 0.5)
        if m.any():
            pred_rgb[m] = 0.35 * pred_rgb[m] + 0.65 * np.array(color, dtype=np.float32)

    # 3-Panel Side-by-Side: [MRI Scan] | [Actual Ground Truth] | [AI Prediction]
    combined = np.hstack([mri_rgb, gt_rgb, pred_rgb]).clip(0, 255).astype(np.uint8)
    comp_img = Image.fromarray(combined)
    comp_path = REF_DIR / f"{case_dir.name}_comparison_slice_{peak_z}.png"
    comp_img.save(comp_path)

    vol_gt_et = round(float(gt_bin[0].sum() / 1000.0), 2)
    vol_pr_et = round(float(b3_bin[0].sum() / 1000.0), 2)
    vol_gt_wt = round(float(gt_bin[2].sum() / 1000.0), 2)
    vol_pr_wt = round(float(b3_bin[2].sum() / 1000.0), 2)

    report_rows.append({
        'case': case_dir.name,
        'slice': peak_z,
        'dice_et': round(dice_scores['ET'] * 100, 1),
        'dice_tc': round(dice_scores['TC'] * 100, 1),
        'dice_wt': round(dice_scores['WT'] * 100, 1),
        'gt_et_cm3': vol_gt_et,
        'pred_et_cm3': vol_pr_et,
        'gt_wt_cm3': vol_gt_wt,
        'pred_wt_cm3': vol_pr_wt,
        'png': comp_path.name
    })
    print(f"[{len(report_rows)}/10] Done {case_dir.name}: Slice {peak_z} | Dice ET={dice_scores['ET']*100:.1f}%, WT={dice_scores['WT']*100:.1f}%")

# Save JSON and Markdown report
with open(REF_DIR / 'ground_truth_metrics.json', 'w') as f:
    json.dump(report_rows, f, indent=2)

md_lines = [
    "# NeuroScan 3D — Ground Truth vs AI Model Benchmark Report",
    "",
    "This report provides the exact, radiologist-annotated **Ground Truth** compared against the **NeuroScan 3D AI Model Predictions** across all 10 curated test cases.",
    "",
    "### Ground Truth Comparison Table",
    "",
    "| Case | Key Slice | Dice ET (Enhancing) | Dice WT (Whole Tumor) | GT ET Vol | AI Pred ET Vol | GT WT Vol | AI Pred WT Vol | Visual Comparison Image |",
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
]

for r in report_rows:
    md_lines.append(
        f"| **{r['case']}** | Slice {r['slice']} | **{r['dice_et']}%** | **{r['dice_wt']}%** | {r['gt_et_cm3']} cm³ | {r['pred_et_cm3']} cm³ | {r['gt_wt_cm3']} cm³ | {r['pred_wt_cm3']} cm³ | [`{r['png']}`](./{r['png']}) |"
    )

md_lines.extend([
    "",
    "---",
    "",
    "## How to View the Results",
    "1. Open any image in `test/ground_truth_reference/` to view the 3-panel comparison: **[MRI Scan] | [Actual Ground Truth] | [AI Prediction]**.",
    "2. Drag the corresponding `case_XX_..._GROUND_TRUTH.nii.gz` file into any medical viewer (or compare in the NeuroScan WebApp) to inspect full 3D voxel-by-voxel ground truth."
])

with open(REF_DIR / 'GROUND_TRUTH_BENCHMARK_REPORT.md', 'w') as f:
    f.write("\n".join(md_lines))

print("Complete ground truth report generated successfully!")

