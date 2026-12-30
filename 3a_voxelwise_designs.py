"""
STEP 3a: patient order, lesion volumes, design matrices and contrasts for FSL randomise. Called by 3b_voxelwise_randomise.sh.
Design columns: EV1 = group A, EV2 = comparison group, EV3 (only "vol" designs) = lesion volume in ml, mean-centred within the
analysed patients. Volumes are computed from the normalised lesion masks.
Run:  python3 3a_voxelwise_designs.py <output folder> [patient ID to exclude]
"""
import glob
import os
import subprocess
import sys
import nibabel as nib
import numpy as np
import pandas as pd
from config import LESION_DIR, DISC_DIR

out = sys.argv[1]
exclude = sys.argv[2] if len(sys.argv) > 2 else None
os.makedirs(f'{out}/designs', exist_ok=True)

# ───────────── PATIENTS: fixed order aud, olf, nctrl, octrl; numeric within each ─────────────
RANK = {'aud': 0, 'olf': 1, 'nctrl': 2, 'octrl': 3}
subs = []
for f in glob.glob(f'{DISC_DIR}/disc_*.nii.gz'):
    _, code, num = os.path.basename(f)[:-7].split('_')
    lesion = f'{LESION_DIR}/lesion.{code}_{num}.nii.gz'
    assert os.path.exists(lesion), f'missing lesion for {code}_{num}'
    subs.append((RANK[code], int(num), code, f, lesion))
subs.sort()
if exclude:
    n_before = len(subs)
    subs = [s for s in subs if f'{s[2]}_{s[1]}' != exclude]
    assert len(subs) == n_before - 1, f'patient {exclude} not found'

rows = []
for i, (_, num, code, disc, lesion) in enumerate(subs):
    img = nib.load(lesion)
    ml = (img.get_fdata() > 0).sum() * np.prod(img.header.get_zooms()[:3]) / 1000
    rows.append({'idx': i, 'subject': f'{code}_{num}', 'group': code if code in ('aud', 'olf') else 'other', 'lesion_ml': round(float(ml), 3)})
df = pd.DataFrame(rows)
df.to_csv(f'{out}/subject_order.csv', index=False)
for name, col in [('disc_order.txt', 3), ('lesion_order.txt', 4)]:
    with open(f'{out}/{name}', 'w') as fh:
        fh.write('\n'.join(s[col] for s in subs) + '\n')
print(len(df), 'patients:', df.group.value_counts().to_dict())

# ───────────── DESIGNS: test name -> (group A, group B; None = all other patients) ─────────────
TESTS = {'aud_vs_rest': ('aud', None), 'olf_vs_rest': ('olf', None), 'aud_vs_olf': ('aud', 'olf'),
         'aud_vs_other': ('aud', 'other'), 'olf_vs_other': ('olf', 'other')}

def text2vest(stem, ext):
    subprocess.run(['Text2Vest', f'{stem}.txt', f'{stem}.{ext}'], check=True)

for name, (a, b) in TESTS.items():
    sub = df if b is None else df[df.group.isin([a, b])]
    is_a = (sub.group == a).astype(int).values
    vol_c = (sub.lesion_ml - sub.lesion_ml.mean()).values
    with open(f'{out}/designs/{name}.idx', 'w') as fh:
        fh.write('all' if b is None else ','.join(map(str, sub.idx)))
    np.savetxt(f'{out}/designs/{name}_vol.txt', np.column_stack([is_a, 1 - is_a, vol_c]), fmt='%d %d %.5f')
    np.savetxt(f'{out}/designs/{name}_novol.txt', np.column_stack([is_a, 1 - is_a]), fmt='%d %d')
    for v in ('vol', 'novol'):
        text2vest(f'{out}/designs/{name}_{v}', 'mat')

# ───────────── CONTRASTS ─────────────
CONTRASTS = {'con_vol': '1 -1 0\n-1 1 0\n',      # tstat1: A > B, tstat2: B > A
             'con_novol': '1 -1\n-1 1\n',
             'con_olf_gt_aud': '-1 1\n',         # with the aud_vs_olf design
             'con_aud_gt_other': '1 -1\n'}       # with the aud_vs_other design
for name, text in CONTRASTS.items():
    with open(f'{out}/designs/{name}.txt', 'w') as fh:
        fh.write(text)
    text2vest(f'{out}/designs/{name}', 'con')
