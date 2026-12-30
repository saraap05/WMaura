"""
STEP 1: SHARE of each patient's lesion map and disconnectome map falling in each region / tract.
  Lesions:        share = 100 * (lesion voxels inside region) / (all lesion voxels)
  Disconnectomes: share = 100 * sum over disconnected voxels in the tract of 1/k(v) / (all disconnected voxels)
                  k(v) = number of (thresholded) tract masks that contain voxel v   (shared voxels are split between tracts)
Tracts are thresholded at > TRACT_THR (50%), disconnectomes are binarised at >= DISC_THR (0.5).
The composite definition (COMPOSITES) is saved to composite_map.csv for reference; 2_stats_final.py reads per_subject_share.csv.
Paths are set in config.py.
Run:  python3 1_compute_overlap_final.py
"""
import os
import xml.etree.ElementTree as ET
import nibabel as nib
import numpy as np
import pandas as pd

# ───────────── CONFIG ─────────────
from config import LESION_DIR as lesion_dir, DISC_DIR as disc_dir, TRACT_DIR as tract_dir, FSLDIR as fsldir, RESULTS_DIR as out_dir
os.makedirs(out_dir, exist_ok=True)

TRACT_THR = 0.5   # a voxel belongs to a tract if its tract probability is > 0.5
DISC_THR  = 0.5   # a voxel counts as disconnected if the disconnectome value is >= 0.5 (map is binarised)

group_map = {'aud': 'AUD', 'olf': 'OLF', 'nctrl': 'Other', 'octrl': 'Other'}
subject_nums = {
    'aud':   [1, 3, 4, 5, 6, 7, 8],
    'olf':   [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12],
    'nctrl': [1, 2, 3, 4, 5, 6],
    'octrl': list(range(1, 16)),
}
subjects = [{'subject_id': f'{k}_{n}', 'group': group_map[k],
             'lesion_path': f'{lesion_dir}/lesion.{k}_{n}.nii.gz',
             'disc_path':   f'{disc_dir}/disc_{k}_{n}.nii.gz'}
            for k, nums in subject_nums.items() for n in nums]

# ───────────── COMPOSITES ─────────────
# composite -> (map type, network, {unit: [files/regions]}).
# A UNIT is one anatomical structure or pathway (e.g. the three arcuate segments form one unit); units are used for the
# leave-one-unit-out analysis. The composite score is the SUM of the shares of all its files/regions (see 2_stats_final.py).
# The acoustic radiation is not part of BCBToolKit: it comes from the HCP-YA atlas (Yeh et al., 2018) and must be placed in TRACT_DIR.
# BCBtoolkit spells it "Londgitudinal" - names must match the filenames exactly.
COMPOSITES = {
    'AUD_Lesion': ('lesion', 'AUD', {
        'Heschl':          ["Heschl's Gyrus (includes H1 and H2)"],
        'PlanumTemporale': ['Planum Temporale'],
        'STG':             ['Superior Temporal Gyrus, anterior division',
                            'Superior Temporal Gyrus, posterior division']}),
    'AUD_Disc': ('disc', 'AUD', {
        'Arcuate':         ['Arcuate_Long_Segment_Left', 'Arcuate_Anterior_Segment_Left',
                            'Arcuate_Posterior_Segment_Left'],
        'ILF':             ['Inferior_Longitudinal_Left'],
        'AcousticRadiation': ['Acoustic_Radiation_Left']}),
    'OLF_Lesion': ('lesion', 'OLF', {
        'Amygdala':        ['Left Amygdala'],
        'Hippocampus':     ['Left Hippocampus'],
        'AntParahippocampal': ['Parahippocampal Gyrus, anterior division'],
        'OrbitoFrontal':   ['Frontal Orbital Cortex']}),
    'OLF_Disc': ('disc', 'OLF', {
        'Uncinate':        ['Uncinate_Left'],
        'AnteriorCommissure': ['Anterior_Commissure'],
        'IFOF':            ['Inferior_Fronto_Occipital_fasciculus_Left'],
        'Cingulum':        ['Cingulum_Left_anterior']}),
}
cmap = pd.DataFrame([{'composite': c, 'map_type': mt, 'network': net, 'unit': u, 'roi': r}
                     for c, (mt, net, units) in COMPOSITES.items() for u, rois in units.items() for r in rois])
cmap.to_csv(f'{out_dir}/composite_map.csv', index=False)
lesion_rois = sorted(cmap[cmap.map_type == 'lesion']['roi'].unique())
disc_rois   = sorted(cmap[cmap.map_type == 'disc']['roi'].unique())

# ───────────── ATLASES ─────────────
atlas_dir = f'{fsldir}/data/atlases'
cort_xml = ET.parse(f'{atlas_dir}/HarvardOxford-Cortical.xml').getroot()
sub_xml  = ET.parse(f'{atlas_dir}/HarvardOxford-Subcortical.xml').getroot()
cort_img = nib.load(f'{atlas_dir}/HarvardOxford/HarvardOxford-cort-maxprob-thr25-1mm.nii.gz')
sub_img  = nib.load(f'{atlas_dir}/HarvardOxford/HarvardOxford-sub-maxprob-thr25-1mm.nii.gz')
cort_data, sub_data = cort_img.get_fdata(), sub_img.get_fdata()
SHAPE = cort_data.shape
assert sub_data.shape == SHAPE
cort_idx = {l.text.strip(): int(l.attrib['index']) + 1 for l in cort_xml.iter('label')}
sub_idx  = {l.text.strip(): int(l.attrib['index']) + 1 for l in sub_xml.iter('label')}

# left-hemisphere mask from the atlas affine (cortical labels are bilateral)
aff = cort_img.affine
assert np.allclose(aff[0, 1:3], 0) and np.allclose(aff[1:3, 0], 0), "x not aligned to array axis 0"
LEFT = ((aff[0, 0] * np.arange(SHAPE[0]) + aff[0, 3]) < 0)[:, None, None]
VOX_ML = abs(np.linalg.det(aff[:3, :3])) / 1000.0

def roi_mask(name):
    if name in cort_idx:   m = cort_data == cort_idx[name]
    elif name in sub_idx:  m = sub_data == sub_idx[name]
    else: raise KeyError(f"Region '{name}' not in Harvard-Oxford. Check spelling.")
    m = m & LEFT
    assert m.sum() > 0, f"Empty mask for {name}"
    return m

def load(path):
    d = nib.load(path).get_fdata(dtype=np.float32)
    assert d.shape == SHAPE, f"{path}: shape {d.shape} != atlas {SHAPE}"
    return d

# Location covariate (NOT in any composite): lesion share in the lateral / inferior temporal cortex that the ILF runs through.
# A wrong label name stops the script with a KeyError.
COVARIATE_REGIONS = {'lat_temporal_share': [
    'Middle Temporal Gyrus, anterior division', 'Middle Temporal Gyrus, posterior division',
    'Middle Temporal Gyrus, temporooccipital part', 'Inferior Temporal Gyrus, anterior division',
    'Inferior Temporal Gyrus, posterior division', 'Inferior Temporal Gyrus, temporooccipital part']}
cov_rois = sorted({r for v in COVARIATE_REGIONS.values() for r in v})
lesion_masks = {r: roi_mask(r) for r in lesion_rois + [x for x in cov_rois if x not in lesion_rois]}

# ───────────── TRACTS: thresholded masks; k(v) over ALL tracts in the folder ─────────────
tract_files = sorted(f for f in os.listdir(tract_dir) if f.endswith('.nii.gz'))
missing = set(disc_rois) - {f[:-7] for f in tract_files}
assert not missing, f"Tract files not found: {missing}"
tract_masks, k_full = {}, np.zeros(SHAPE, dtype=np.int16)
for f in tract_files:
    name, raw = f[:-7], load(os.path.join(tract_dir, f))
    m = raw > TRACT_THR
    k_full += m
    if name in disc_rois:
        assert m.sum() > 0, f"Tract {name} is empty at threshold {TRACT_THR}"
        tract_masks[name] = m
        print(f"  {name}: {int(m.sum())} voxels at threshold {TRACT_THR}")
k_safe = np.where(k_full == 0, 1, k_full)
print(f"Loaded {len(tract_files)} tracts, kept {len(tract_masks)}")

# ───────────── PER SUBJECT ─────────────
rows, cov = [], []
les_idx, disc_idx = {}, {}      # sparse voxel indices, for Dice overlap between patients
unit_of = {(r.map_type, r.roi): (r.composite, r.unit) for r in cmap.itertuples()}
for n, s in enumerate(subjects, 1):
    sid, grp = s['subject_id'], s['group']
    print(f"[{n}/{len(subjects)}] {sid} ({grp})")
    c = {'subject_id': sid, 'group': grp}

    if os.path.exists(s['lesion_path']):
        les = load(s['lesion_path']) > 0
        Nd = int(les.sum())
        c['lesion_vox'], c['lesion_ml'] = Nd, round(Nd * VOX_ML, 3)
        c['lesion_frac_left'] = round(float((les & LEFT).sum()) / max(Nd, 1), 3)
        for cname, rlist in COVARIATE_REGIONS.items():
            c[cname] = round(100 * sum(int((les & lesion_masks[r]).sum()) for r in rlist) / Nd, 4) if Nd else np.nan
        les_idx[sid] = np.flatnonzero(les)
        for r in cmap[cmap.map_type == 'lesion'].itertuples():
            share = 100 * int((les & lesion_masks[r.roi]).sum()) / Nd if Nd else np.nan
            rows.append({'subject_id': sid, 'group': grp, 'map_type': 'lesion', 'composite': r.composite,
                         'unit': r.unit, 'roi': r.roi, 'share': round(share, 4)})
    else:
        print(f"  [skip lesion] {s['lesion_path']}")

    if os.path.exists(s['disc_path']):
        disc = load(s['disc_path'])
        if disc.max() > 1.0001:
            print(f"  [NOTE] {sid}: disconnectome max = {disc.max():.2f} (> 1); binarised at {DISC_THR} anyway")
        dbin = disc >= DISC_THR
        Ndisc = int(dbin.sum())
        c['disc_vox_bin'] = Ndisc
        disc_idx[sid] = np.flatnonzero(dbin)
        for r in cmap[cmap.map_type == 'disc'].itertuples():
            credit = ((dbin & tract_masks[r.roi]) / k_safe).sum()      # shared voxels split between tracts
            share = 100 * credit / Ndisc if Ndisc else np.nan
            rows.append({'subject_id': sid, 'group': grp, 'map_type': 'disconnectome', 'composite': r.composite,
                         'unit': r.unit, 'roi': r.roi, 'share': round(float(share), 4),
                         'abs_ml': round(float(credit) * VOX_ML, 4)})   # absolute disconnected volume in this tract (ml)
    else:
        print(f"  [skip disc] {s['disc_path']}")
    cov.append(c)

res = pd.DataFrame(rows)
res.to_csv(f'{out_dir}/per_subject_share.csv', index=False)
pd.DataFrame(cov).to_csv(f'{out_dir}/subject_covariates.csv', index=False)

# ───────────── DICE OVERLAP BETWEEN PATIENTS (as in Mansouri et al., 2020) ─────────────
# Dice = 2 |A and B| / (|A| + |B|) for every pair of patients, on binary lesion maps and binary disconnectome maps.
import itertools
grp_of = {x['subject_id']: x['group'] for x in subjects}
drows = []
for a, b in itertools.combinations(sorted(set(les_idx) & set(disc_idx)), 2):
    d = lambda X: 2 * len(np.intersect1d(X[a], X[b], assume_unique=True)) / max(len(X[a]) + len(X[b]), 1)
    drows.append({'subject_a': a, 'subject_b': b, 'group_a': grp_of[a], 'group_b': grp_of[b],
                  'dice_lesion': round(d(les_idx), 4), 'dice_disc': round(d(disc_idx), 4)})
pd.DataFrame(drows).to_csv(f'{out_dir}/dice_pairs.csv', index=False)

# ───────────── CHECKS ─────────────
print("\nSubjects per group:\n", res.groupby('group')['subject_id'].nunique())
cnt = res.groupby(['map_type', 'roi'])['group'].nunique()
assert (cnt == res['group'].nunique()).all(), "Some ROI is missing for some group!"
cv = pd.DataFrame(cov)
print("\nLesion fraction in left hemisphere (should be ~1):\n", cv['lesion_frac_left'].describe())
print(f"\nSaved to {out_dir}")
