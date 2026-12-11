import json

with open('test_results_all_cases.json') as f:
    records = json.load(f)

print(f"{'Case':<7} | {'Phenotype':<32} | {'ET Dice':<8} | {'WT Dice':<8} | {'AI ET Vol':<10} | {'GT ET Vol':<10} | {'AI WT Vol':<10} | {'GT WT Vol':<10} | {'GT Matched'}")
print("-" * 115)

for r in records:
    c_num = r['case_num']
    # extract short tag from filename
    tokens = r['filename'].split('_')
    tag = "_".join(tokens[4:-1]) if len(tokens) >= 6 else tokens[2]
    et_d = f"{r['et_dice']*100:.1f}%"
    wt_d = f"{r['wt_dice']*100:.1f}%"
    ai_et = f"{r['pred_et_cm3']} cm3"
    gt_et = f"{r['gt_et_cm3']} cm3"
    ai_wt = f"{r['pred_wt_cm3']} cm3"
    gt_wt = f"{r['gt_wt_cm3']} cm3"
    gt_m = "YES" if r['has_gt'] else "NO"
    print(f"{c_num:<7} | {tag:<32} | {et_d:<8} | {wt_d:<8} | {ai_et:<10} | {gt_et:<10} | {ai_wt:<10} | {gt_wt:<10} | {gt_m}")
