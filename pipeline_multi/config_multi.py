"""다피험자 확장 config — 검증된 안전 28명."""
from pathlib import Path
DATA_ROOT = Path("/Volumes/Extreme SSD/ds005226-download")
# 안전 목록: sub-01~09, sub-14~30, sub-42, sub-43
SAFE_SUBJECTS = [f"{n:02d}" for n in list(range(1,10))+list(range(14,31))+[42,43]]
RUNS = [1,2]
OUT_DIR = Path(__file__).resolve().parent / "outputs_group"; OUT_DIR.mkdir(exist_ok=True)
TR=2.0; HIGH_PASS=1/128; HRF_MODEL="spm"
OCCLUSION_MAP={"0.1":10,"0.75":70,"0.9":90}
COL_IMG="stim_file"; COL_OCC="levelOfOcclusion"
STIMULI_DIR = DATA_ROOT / "stimuli"
AIRCRAFT2_DIR = Path(__file__).resolve().parent.parent.parent / "stimuli_aircraft2_v2"
BEHAVIORAL_DIR = DATA_ROOT / "derivatives" / "Behavioral_data"
OCCIPITAL_LABELS=["Intracalcarine Cortex","Cuneal Cortex","Lingual Gyrus",
 "Occipital Fusiform Gyrus","Supracalcarine Cortex","Occipital Pole",
 "Lateral Occipital Cortex, superior division","Lateral Occipital Cortex, inferior division"]
def sub2(s): return s                 # '01'
def sub3(s): return f"0{s}"           # '001'
def events_path(s,run):
    return DATA_ROOT/f"sub-{s}"/"ses-01"/"func"/f"sub-{s}_ses-01_task-image_run-{run:02d}_events.tsv"
def bold_path(s,run):
    return (DATA_ROOT/"derivatives"/"pre-processed_data"/"space-MNI"/f"sub-{s}"/
            f"sub-{sub3(s)}_task-image_run-{run}_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz")
def stim_path(fname):
    return (AIRCRAFT2_DIR if "Aircraft2" in fname else STIMULI_DIR)/fname
