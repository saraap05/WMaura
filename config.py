"""Paths used by all scripts and the overlap notebook. Edit DATA_DIR and TRACT_DIR, or set them as environment variables."""
import os

DATA_DIR  = os.path.abspath(os.environ.get('EPILEPSY_DATA', 'data'))            # patient maps (not shared)
TRACT_DIR = os.path.abspath(os.environ.get('BCB_TRACTS', 'BCBToolKit/Tracts'))  # BCBToolKit tracts + Acoustic_Radiation_Left.nii.gz
FSLDIR    = os.environ.get('FSLDIR', '/usr/share/fsl')         # Harvard-Oxford atlas

LESION_DIR  = os.path.join(DATA_DIR, 'lesionsinsamehem', 'lesionall')
DISC_DIR    = os.path.join(DATA_DIR, 'disconnectomessamehem', 'discs')
FREQMAP_DIR = os.path.join(DATA_DIR, 'freqmaps')
RANDOMISE_DIR      = os.path.join(DATA_DIR, 'disconnectomessamehem', 'randomise_disc')
RANDOMISE_SENS_DIR = os.path.join(DATA_DIR, 'disconnectomessamehem', 'randomise_sensitivity')   # without the pediatric patient
MASK_DIR    = os.path.join(RANDOMISE_DIR, 'results', 'masks')
RESULTS_DIR = os.path.join(DATA_DIR, 'overlap_results_final')
FIGURES_DIR = os.path.join(DATA_DIR, 'figures')
GORDON_ATLAS   = os.path.join(DATA_DIR, 'Gordon_parcels_L_111.nii.gz')
GORDON_PARCELS = os.path.join(DATA_DIR, 'Parcels.xlsx')
GORDON_DIR     = os.path.join(DATA_DIR, 'gordon')
