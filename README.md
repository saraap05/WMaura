# WMaura

Analysis code for *Tumor topography and structural disconnectome reveal anatomical correlates of olfactory and auditory auras in temporal-insular low-grade glioma*.

Clinical and imaging data are not included because of ethical and privacy restrictions.

## Contents

| File | What it does |
|---|---|
| `config.py` | Paths; edit before running |
| `0_frequency_maps.py` | Group frequency maps at 20%, 40% and 60% |
| `1_compute_overlap_final.py` | Per-patient share of the lesion / disconnectome in each region / tract; Dice overlap |
| `2_stats_final.py` | Composite scores (sum of shares), Kruskal-Wallis permutation tests, post-hoc and sensitivity analyses |
| `3a_voxelwise_designs.py` | Design matrices and contrasts for FSL `randomise` (called by 3b) |
| `3b_voxelwise_randomise.sh` | Voxelwise group comparisons (TFCE, FWE-corrected) |
| `4_gordon_overlap.py` | Overlap with the Gordon functional networks |
| `QUALITATIVEOVERLAPanalysisandvoxeloverlap.ipynb` | Atlas overlap of the 60% frequency maps and of the significant voxelwise contrasts |
| `epilepsy_cohort_descriptives.ipynb` | Cohort characteristics (Table 1) |

## Running

1. `pip install -r requirements.txt`; install [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/) for step 3
2. Set the paths in `config.py`.
3. `python3 0_frequency_maps.py`
4. `python3 1_compute_overlap_final.py`, then `python3 2_stats_final.py`
5. `./3b_voxelwise_randomise.sh main` (takes many hours), and `./3b_voxelwise_randomise.sh sensitivity <patient ID>` to repeat the olfactory contrasts without one patient
6. `python3 4_gordon_overlap.py` and the overlap notebook (both need steps 0 and 3)
7. The cohort notebook expects `epilepsydataset.xlsx` and `tdi_raw.csv` in the same folder.

## Voxelwise settings

| Tests | Permutations | Variance smoothing |
|---|---|---|
| All tests with lesion volume; each aura group vs all others and olfactory vs Other without volume | 5000 | none |
| Olfactory > auditory and auditory > Other, without volume | 1000 | 5 mm |
| Olfactory contrasts without the pediatric patient | 1000 | none, except the `_v5` outputs (5 mm) |

Maps are binary (disconnectome probability >= 0.5). Only voxels affected in at least 5 of the analysed patients are tested. Lesion volume (ml) is mean-centred within the analysed patients.

## Required inputs

- Lesion masks (`lesion.<group>_<n>.nii.gz`) and BCBToolKit disconnectomes (`disc_<group>_<n>.nii.gz`) in MNI152 1 mm space, flipped to the left hemisphere
- BCBToolKit tract atlas, plus the binarised left acoustic radiation from the HCP-YA atlas (Yeh et al., 2018) saved as `Acoustic_Radiation_Left.nii.gz` in the same folder
- Harvard-Oxford atlases (FSL)
- Gordon parcel atlas, left hemisphere (`Gordon_parcels_L_111.nii.gz`) and its `Parcels.xlsx` table

## Not included

The tract density index script, Neurosynth decoding, power analysis and the code for Figure 4.

Clear notebook outputs before committing: they can contain patient-level data.
