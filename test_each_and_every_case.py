import requests, json
from pathlib import Path

BASE = 'http://127.0.0.1:8000'
TEST_DIR = Path('test')
test_files = sorted(list(TEST_DIR.glob('*.nii.gz')))

print(f"Starting API End-to-End Evaluation of all {len(test_files)} cases on {BASE}...\n")

summary_records = []

for idx, fpath in enumerate(test_files, 1):
    fname = fpath.name
    print(f"[{idx:02d}/18] Testing {fname}...")
    
    with open(fpath, 'rb') as f:
        files = {'files': (fname, f, 'application/gzip')}
        res = requests.post(f"{BASE}/api/predict/upload", files=files)
        
    if res.status_code != 200:
        print(f"  FAILED HTTP {res.status_code}: {res.text}")
        continue
        
    data = res.json()
    if not data.get('success'):
        print(f"  FAILED API: {data}")
        continue
        
    stats = data['stats']
    det = stats['detection']
    b3 = stats.get('b3_metrics', {})
    
    # Check Ground Truth
    has_gt = stats.get('has_ground_truth', False)
    
    # Check slice retrieval for both AI and GT
    best_slice = stats.get('best_slice', 75)
    r_ai = requests.get(f"{BASE}/api/slice?slice_idx={best_slice}&model_mode=b3&layers=ET,TC,WT")
    r_gt = requests.get(f"{BASE}/api/slice?slice_idx={best_slice}&model_mode=gt&layers=ET,TC,WT")
    
    slice_ok = (r_ai.status_code == 200 and r_gt.status_code == 200 and len(r_ai.json().get('image','')) > 5000)
    
    record = {
        'case_num': fname.split('_')[1],
        'filename': fname,
        'subject_id': stats.get('subject_id'),
        'has_gt': has_gt,
        'detected': det.get('detected'),
        'classification': det.get('classification'),
        'inf_time_sec': stats.get('inference_time_sec'),
        'et_dice': b3.get('ET', {}).get('dice', 0.0),
        'tc_dice': b3.get('TC', {}).get('dice', 0.0),
        'wt_dice': b3.get('WT', {}).get('dice', 0.0),
        'pred_et_cm3': det.get('enhancing_volume_cm3', 0.0),
        'gt_et_cm3': b3.get('ET', {}).get('gt_volume_cm3', 0.0),
        'pred_wt_cm3': det.get('total_volume_cm3', 0.0),
        'gt_wt_cm3': b3.get('WT', {}).get('gt_volume_cm3', 0.0),
        'slice_verified': slice_ok
    }
    summary_records.append(record)
    
    et_dice_str = f"{record['et_dice']*100:.1f}%" if has_gt else "N/A"
    wt_dice_str = f"{record['wt_dice']*100:.1f}%" if has_gt else "N/A"
    print(f"      GT Matched: {has_gt} | Slices Verified: {slice_ok} | Time: {record['inf_time_sec']}s")
    print(f"      ET Dice: {et_dice_str} | WT Dice: {wt_dice_str} | Pred ET: {record['pred_et_cm3']} cm3 (GT: {record['gt_et_cm3']} cm3)")

with open('test_results_all_cases.json', 'w') as out:
    json.dump(summary_records, out, indent=2)

print("\nTesting of all 18 cases complete. Saved to test_results_all_cases.json.")
