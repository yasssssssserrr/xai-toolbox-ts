"""Load the TotalSegmentator `--fast` network (nnU-Net v2, 3 mm, task 297) as a plain PyTorch module
and preprocess a CT exactly as TotalSegmentator + nnU-Net do, so gradients can be taken on the input."""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # required for deterministic cuBLAS
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("TOTALSEG_HOME_DIR", str(ROOT / "weights"))

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor  # noqa: E402
from totalsegmentator.alignment import as_closest_canonical  # noqa: E402
from totalsegmentator.resampling import change_spacing  # noqa: E402

MODEL_DIR = (
    Path(os.environ["TOTALSEG_HOME_DIR"]) / "nnunet/results/Dataset297_TotalSegmentator_total_3mm_1559subj"
    / "nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres"
)
CLASS_IDS = {"kidney_right": 2, "kidney_left": 3, "liver": 5, "pancreas": 7}  # totalsegmentator.map_to_binary.class_map["total"]
SPACING_MM = 3.0
CPU_THREADS = 6  # half the logical cores: leave room for other work on this machine


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_predictor(device: str | None = None) -> nnUNetPredictor:
    """nnU-Net predictor for the --fast model; `p.network` is the plain PyTorch module (eval mode)."""
    device = device or default_device()
    torch.set_num_threads(CPU_THREADS)
    # deterministic kernels where PyTorch has them (warn, do not fail, where it has none)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    p = nnUNetPredictor(device=torch.device(device), use_mirroring=False, verbose=False, allow_tqdm=False)
    p.initialize_from_trained_model_folder(str(MODEL_DIR), use_folds=(0,), checkpoint_name="checkpoint_final.pth")
    p.network.to(device).eval()  # nnU-Net only moves the network inside its own predict calls
    return p


def _resample(img: nib.Nifti1Image, order: int, dtype) -> nib.Nifti1Image:
    # same steps as totalsegmentator.nnunet.nnUNet_predict_image: canonical orientation, then 3 mm resampling
    return change_spacing(as_closest_canonical(img), [SPACING_MM] * 3, order=order, dtype=dtype)


def preprocess(p: nnUNetPredictor, ct_path: Path, organ_masks: dict[str, Path]) -> tuple[np.ndarray, np.ndarray]:
    """Return (image (1,Z,Y,X) float32 normalised, label map (Z,Y,X) with CLASS_IDS values) on the network grid."""
    ct = nib.load(ct_path)
    labels = np.zeros(ct.shape, np.uint8)
    for name, path in organ_masks.items():
        labels[np.asanyarray(nib.load(path).dataobj) > 0] = CLASS_IDS[name]
    with tempfile.TemporaryDirectory() as tmp:
        img_f, seg_f = f"{tmp}/img_0000.nii.gz", f"{tmp}/seg.nii.gz"
        nib.save(_resample(ct, order=1, dtype=np.int32), img_f)
        nib.save(_resample(nib.Nifti1Image(labels, ct.affine), order=0, dtype=np.uint8), seg_f)
        pre = p.configuration_manager.preprocessor_class(verbose=False)
        data, seg, _ = pre.run_case([img_f], seg_f, p.plans_manager, p.configuration_manager, p.dataset_json)
    return data.astype(np.float32), seg[0].astype(np.uint8)
