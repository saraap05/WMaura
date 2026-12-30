"""
STEP 0: group frequency maps and their thresholded versions.
  Lesions:        proportion of patients in the group whose lesion covers the voxel (mean of the masks, binarised at > 0).
  Disconnectomes: mean of the patients' disconnectome maps (disconnection probability, not binarised).
Thresholded maps keep the original value where it is >= the threshold and are 0 elsewhere.
Sums are single precision (as in fslmaths) in numeric patient order. Mean disconnectome values that lie exactly on a threshold
can fall on either side of it through floating-point rounding, so another precision or order changes a small share of voxels.
Outputs: freq_{les,disc}_{aud,olf,gen}.nii.gz and {les,disc}_{aud,olf,gen}_thr{20,40,60}.nii.gz   (gen = "Other" group)
Run:  python3 0_frequency_maps.py [output folder]
"""
import glob
import os
import sys
import nibabel as nib
import numpy as np
from config import LESION_DIR, DISC_DIR, FREQMAP_DIR

OUT = sys.argv[1] if len(sys.argv) > 1 else FREQMAP_DIR
os.makedirs(OUT, exist_ok=True)
GROUPS = {'aud': ['aud'], 'olf': ['olf'], 'gen': ['nctrl', 'octrl']}
THRESHOLDS = [0.2, 0.4, 0.6]

def patient_number(path):
    return int(os.path.basename(path)[:-7].split('_')[-1])

for kind, folder, prefix in [('les', LESION_DIR, 'lesion.'), ('disc', DISC_DIR, 'disc_')]:
    for group, codes in GROUPS.items():
        files = [f for c in codes for f in sorted(glob.glob(f'{folder}/{prefix}{c}_*.nii.gz'), key=patient_number)]
        assert files, f'no files for {kind} {group} in {folder}'
        ref = nib.load(files[0])
        total = np.zeros(ref.shape, dtype=np.float32)
        for f in files:
            d = np.asarray(nib.load(f).dataobj, dtype=np.float32)
            total += (d > 0).astype(np.float32) if kind == 'les' else d
        freq = (total / np.float32(len(files))).astype(np.float64)
        nib.save(nib.Nifti1Image(freq.astype(np.float32), ref.affine), f'{OUT}/freq_{kind}_{group}.nii.gz')
        for thr in THRESHOLDS:
            kept = np.where(freq >= thr, freq, 0)
            nib.save(nib.Nifti1Image(kept.astype(np.float32), ref.affine), f'{OUT}/{kind}_{group}_thr{round(thr * 100)}.nii.gz')
            print(f'{kind} {group} (n={len(files)}) thr{round(thr * 100)}: {np.count_nonzero(kept)} voxels')
