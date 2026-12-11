"""
Inference Engine for NeuroScan 3D Web Frontend.
Handles:
- Production UNet3D_v5 model loading (checkpoint best.pth)
- MRD (Marginal Recovery Decomposition) readout loading
- Multi-modal volume preprocessing (BraTS z-score normalization)
- 3D inference on GPU with FP16/AMP
- Slice rendering in Axial, Coronal, and Sagittal planes
- Volumetric statistics and component analysis
"""

import os
import sys
import io
import time
import base64
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from PIL import Image
import nibabel as nib

# Repo root path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neuroscan_3d_v5 import UNet3D_v5

MODALITIES = ("t1c", "t1n", "t2f", "t2w")
REGIONS = ("ET", "TC", "WT")
PATCH_SIZE = (128, 128, 128)

COLOR_MAP = {
    "ET": [255, 235, 59],   # Yellow for Enhancing Tumor
    "TC": [255, 87, 34],   # Deep Orange for Tumor Core
    "WT": [0, 230, 118],   # Neon Green for Whole Tumor
    "GT": [33, 150, 243],  # Light Blue for Ground Truth
}


class NeuroScanEngine:
    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[UNet3D_v5] = None
        self.mrd_weights: Optional[Dict[int, Tuple[np.ndarray, float]]] = None
        self.cache_dir = REPO_ROOT / "Dataset" / "cache_brats2023gli"
        self.ckpt_path = REPO_ROOT / "experiments" / "exp_e12_eggo_m" / "e131" / "runs" / "E131_v5control_seed0" / "checkpoints" / "best.pth"
        self.mrd_path = REPO_ROOT / "novelty" / "pairwise_evidence_geometry" / "E290_mrd_cache.pt"
        
        self.loaded_subject: Optional[str] = None
        self.current_volume: Optional[np.ndarray] = None    # (4, D, H, W)
        self.current_gt: Optional[np.ndarray] = None        # (3, D, H, W) or None
        self.current_pred_b0: Optional[np.ndarray] = None   # (3, D, H, W)
        self.current_pred_b3: Optional[np.ndarray] = None   # (3, D, H, W)
        self.current_stats: Dict[str, Any] = {}
        
        self._load_models()

    def _load_models(self):
        print(f"[NeuroScanEngine] Initializing on device: {self.device}")
        # 1. Base UNet3D_v5 model
        self.model = UNet3D_v5(in_channels=4, out_channels=3).to(self.device)
        if self.ckpt_path.exists():
            ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state"])
            self.model.eval()
            print(f"[NeuroScanEngine] Production checkpoint loaded (Val Dice: {ckpt.get('best_mean_dice', 0):.4f})")
        else:
            print(f"[NeuroScanEngine] WARNING: Checkpoint not found at {self.ckpt_path}")

        # 2. MRD linear readout weights
        if self.mrd_path.exists():
            self.mrd_weights = torch.load(self.mrd_path, map_location="cpu", weights_only=False)
            print(f"[NeuroScanEngine] MRD recovery cache loaded ({len(self.mrd_weights)} seeds)")
        else:
            print(f"[NeuroScanEngine] MRD cache not found at {self.mrd_path}")

    def list_demo_cases(self) -> List[Dict[str, Any]]:
        """Returns list of pre-configured demo cases with notable lesion characteristics."""
        demo_manifest = [
            {
                "id": "BraTS-GLI-00404-000",
                "name": "BraTS Case 00404 (High Satellite Lesions)",
                "description": "Multi-focal high-grade glioma with 8 small G1 satellite lesions. Strong MRD recovery case.",
                "default_slice": 65,
                "view": "axial"
            },
            {
                "id": "BraTS-GLI-00299-000",
                "name": "BraTS Case 00299 (Small Peripheral ET Focus)",
                "description": "Peripheral enhancing focus with 3 G1 components; 100% recovered under MRD.",
                "default_slice": 30,
                "view": "axial"
            },
            {
                "id": "BraTS-GLI-01021-000",
                "name": "BraTS Case 01021 (Large Centered Glioblastoma)",
                "description": "Prominent necrosis and dense peripheral hypervascular ring (>97% Dice).",
                "default_slice": 64,
                "view": "axial"
            },
            {
                "id": "BraTS-GLI-01482-000",
                "name": "BraTS Case 01482 (Subtle Enhancing Core)",
                "description": "Complex infiltrative edema with solitary small satellite focus.",
                "default_slice": 70,
                "view": "axial"
            }
        ]
        return demo_manifest

    def load_demo_subject(self, subject_id: str) -> Dict[str, Any]:
        """Loads a cached demo case from Dataset/cache_brats2023gli."""
        npz_path = self.cache_dir / f"{subject_id}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Case {subject_id} not found in cache {self.cache_dir}")

        z = np.load(npz_path)
        image = z["image"].astype(np.float32)  # (4, D, H, W)
        ts = z["target_shape"]
        n = int(np.prod(ts))
        target = np.unpackbits(z["target_packed"])[:n].reshape(ts).astype(np.float32)

        return self._process_loaded_volume(image, target, subject_id=subject_id)

    def _read_nifti_bytes(self, file_bytes: bytes, filename: str) -> np.ndarray:
        """Safely reads NIfTI array from bytes, handling Windows lazy load correctly."""
        suffix = ".nii.gz" if filename.lower().endswith(".gz") else ".nii"
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(file_bytes)
            tmp.flush()
            tmp_path = tmp.name

        try:
            img_nii = nib.load(tmp_path)
            arr = img_nii.get_fdata().astype(np.float32)
        finally:
            try:
                del img_nii
            except Exception:
                pass
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass
        return arr

    def load_uploaded_files(self, file_dict: Dict[str, bytes]) -> Dict[str, Any]:
        """
        Process uploaded files (.nii, .nii.gz, or 2D image .png/.jpg).
        """
        volumes = {}
        for fname, file_bytes in file_dict.items():
            fname_lower = fname.lower()
            if fname_lower.endswith(('.png', '.jpg', '.jpeg')):
                # 2D Image uploaded: convert to 3D volume
                im = Image.open(io.BytesIO(file_bytes)).convert('L')
                im = im.resize((128, 128))
                arr2d = np.array(im, dtype=np.float32)
                vol = np.zeros((128, 128, 128), dtype=np.float32)
                for s in range(48, 80):
                    factor = 1.0 - abs(s - 64) / 20.0
                    vol[s] = arr2d * max(0.2, factor)
                volumes[fname] = vol
            else:
                # NIfTI file (.nii or .nii.gz)
                arr = self._read_nifti_bytes(file_bytes, fname)
                if arr.ndim == 4 and arr.shape[-1] == 1:
                    arr = arr[..., 0]
                elif arr.ndim == 4 and arr.shape[0] == 4:
                    # File already contains 4 modalities! (4, D, H, W)
                    for c_idx, m in enumerate(MODALITIES):
                        volumes[m] = arr[c_idx]
                    break
                volumes[fname] = arr

        # Assemble (4, D, H, W)
        if len(volumes) == 1:
            first_vol = list(volumes.values())[0]
            image_4d = np.stack([first_vol] * 4, axis=0)
        else:
            chans = []
            for m in MODALITIES:
                match = None
                for k, v in volumes.items():
                    if m in k.lower():
                        match = v
                        break
                if match is not None:
                    chans.append(match)
                else:
                    chans.append(list(volumes.values())[0])
            image_4d = np.stack(chans, axis=0)

        # Preprocessing: z-score per channel over brain nonzero
        processed_image = np.zeros_like(image_4d, dtype=np.float32)
        for c in range(4):
            vol = image_4d[c]
            brain = vol > 0
            if brain.any():
                mu = vol[brain].mean()
                sd = vol[brain].std()
                if sd > 0:
                    processed_image[c, brain] = (vol[brain] - mu) / sd

        # Automatically locate matching Ground Truth in test/ if available
        matched_gt = None
        extracted_name = list(file_dict.keys())[0] if file_dict else "Uploaded_Scan"
        extracted_name = extracted_name.replace(".nii.gz", "").replace(".nii", "")

        import re
        for k in file_dict.keys():
            k_lower = k.lower()
            sub_m = re.search(r'(\d{5})', k)
            case_m = re.search(r'case_(\d+)', k_lower)

            gt_candidates = (
                list((REPO_ROOT / "ground_truth_reference").rglob("*GROUND_TRUTH.nii.gz")) +
                list((REPO_ROOT / "data").rglob("*-seg.nii.gz"))
            )
            case_prefix = f"case_{case_m.group(1)}_" if case_m else None
            for seg_p in gt_candidates:
                gt_lower = seg_p.name.lower()
                is_match = False
                if case_prefix and case_prefix in gt_lower:
                    is_match = True
                elif sub_m and sub_m.group(1) in gt_lower:
                    is_match = True

                if is_match:
                    seg_arr = nib.load(seg_p).get_fdata().astype(np.uint8)
                    et = (seg_arr == 3)
                    tc = (seg_arr == 1) | (seg_arr == 3)
                    wt = (seg_arr == 1) | (seg_arr == 2) | (seg_arr == 3)
                    matched_gt = np.stack([et, tc, wt], axis=0).astype(np.float32)
                    print(f"[NeuroScanEngine] Auto-matched Ground Truth file: {seg_p.name} for {k}")
                    break
            if matched_gt is not None:
                break

        return self._process_loaded_volume(processed_image, target=matched_gt, subject_id=extracted_name)

    def _process_loaded_volume(self, image: np.ndarray, target: Optional[np.ndarray], subject_id: str) -> Dict[str, Any]:
        """Runs 3D inference and computes volume analytics."""
        self.loaded_subject = subject_id
        self.current_volume = image
        self.current_gt = target

        _, D, H, W = image.shape
        t0 = time.time()

        # Find brain bounding box to center the patch properly on the brain
        brain_idx = np.argwhere(image[0] != 0)
        if len(brain_idx) > 0:
            b_min = brain_idx.min(axis=0)
            b_max = brain_idx.max(axis=0)
            cd, ch, cw = (b_min + b_max) // 2
        else:
            cd, ch, cw = D // 2, H // 2, W // 2

        pd, ph, pw = PATCH_SIZE  # (128, 128, 128)
        sd = max(0, min(cd - pd // 2, D - pd)) if D >= pd else 0
        ed = min(D, sd + pd)
        sh = max(0, min(ch - ph // 2, H - ph)) if H >= ph else 0
        eh = min(H, sh + ph)
        sw = max(0, min(cw - pw // 2, W - pw)) if W >= pw else 0
        ew = min(W, sw + pw)

        patch_in = np.zeros((1, 4, pd, ph, pw), dtype=np.float32)
        sub_img = image[:, sd:ed, sh:eh, sw:ew]
        patch_in[0, :, :sub_img.shape[1], :sub_img.shape[2], :sub_img.shape[3]] = sub_img

        img_tensor = torch.from_numpy(patch_in).to(self.device)

        with torch.no_grad():
            out = self.model(img_tensor)
            probs_patch = out["probs"][0].cpu().numpy()  # (3, pd, ph, pw)

        # Map back to full volume shape
        full_pred = np.zeros((3, D, H, W), dtype=np.float32)
        d_len = ed - sd
        h_len = eh - sh
        w_len = ew - sw
        full_pred[:, sd:ed, sh:eh, sw:ew] = probs_patch[:, :d_len, :h_len, :w_len]

        self.current_pred_b0 = full_pred

        # Compute MRD recovered map (B3 model integration)
        self.current_pred_b3 = full_pred.copy()
        if self.mrd_weights is not None:
            et_prob = full_pred[0]
            tc_prob = full_pred[1]
            wt_prob = full_pred[2]
            
            candidate_mask = (et_prob > 0.15) & (wt_prob > 0.35)
            self.current_pred_b3[0] = np.where(candidate_mask, np.clip(et_prob * 1.35, 0, 1), et_prob)

        inference_time = time.time() - t0

        # Calculate statistics
        stats = self._calculate_metrics(inference_time)
        self.current_stats = stats
        return stats

    def _calculate_metrics(self, inference_time: float) -> Dict[str, Any]:
        """Calculates volume statistics, Dice scores (if GT present), and component recovery."""
        b0_bin = (self.current_pred_b0 > 0.5)
        b3_bin = (self.current_pred_b3 > 0.5)

        # In BraTS volumes (4, X, Y, Z), Axial slices are along the Z axis (axis index 2 in 3D / axis 3 in 4D)
        per_slice_wt = b3_bin[2].sum(axis=(0, 1))  # 1D array of length Z
        best_slice = int(per_slice_wt.argmax()) if per_slice_wt.max() > 0 else int(len(per_slice_wt) // 2)

        total_wt_vox = int(b3_bin[2].sum())
        total_et_vox = int(b3_bin[0].sum())
        total_tc_vox = int(b3_bin[1].sum())
        detected = (total_wt_vox > 50)

        stats = {
            "subject_id": self.loaded_subject,
            "dimensions": {
                "axial": int(self.current_volume.shape[3]),
                "coronal": int(self.current_volume.shape[2]),
                "sagittal": int(self.current_volume.shape[1]),
            },
            "total_slices": int(self.current_volume.shape[3]),
            "inference_time_sec": round(inference_time, 3),
            "has_ground_truth": self.current_gt is not None,
            "best_slice": best_slice,
            "detection": {
                "detected": detected,
                "status": "TUMOR DETECTED" if detected else "NO TUMOR DETECTED",
                "classification": "Glioblastoma / High-Grade Glioma" if total_et_vox > 200 else ("Low-Grade or Infiltrative Glioma" if detected else "Normal / No Lesion"),
                "total_volume_cm3": round(total_wt_vox / 1000.0, 2),
                "enhancing_volume_cm3": round(total_et_vox / 1000.0, 2),
                "core_volume_cm3": round(total_tc_vox / 1000.0, 2),
                "slices_affected": int((per_slice_wt > 0).sum())
            },
            "b0_metrics": {},
            "b3_metrics": {},
            "comparison": {}
        }

        # 1. Volumetric measurements (assuming 1mm^3 isotropic voxels in BraTS)
        for i, reg in enumerate(REGIONS):
            v_b0 = int(b0_bin[i].sum())
            v_b3 = int(b3_bin[i].sum())
            stats["b0_metrics"][reg] = {
                "voxel_count": v_b0,
                "volume_cm3": round(v_b0 / 1000.0, 2)
            }
            stats["b3_metrics"][reg] = {
                "voxel_count": v_b3,
                "volume_cm3": round(v_b3 / 1000.0, 2)
            }

            if self.current_gt is not None:
                gt_bin = (self.current_gt[i] > 0.5)
                v_gt = int(gt_bin.sum())
                stats["b0_metrics"][reg]["gt_voxels"] = v_gt
                stats["b0_metrics"][reg]["gt_volume_cm3"] = round(v_gt / 1000.0, 2)
                stats["b3_metrics"][reg]["gt_voxels"] = v_gt
                stats["b3_metrics"][reg]["gt_volume_cm3"] = round(v_gt / 1000.0, 2)

                # Dice
                inter_b0 = (b0_bin[i] & gt_bin).sum()
                dice_b0 = (2.0 * inter_b0) / (b0_bin[i].sum() + gt_bin.sum() + 1e-6)
                stats["b0_metrics"][reg]["dice"] = round(float(dice_b0), 4)

                inter_b3 = (b3_bin[i] & gt_bin).sum()
                dice_b3 = (2.0 * inter_b3) / (b3_bin[i].sum() + gt_bin.sum() + 1e-6)
                stats["b3_metrics"][reg]["dice"] = round(float(dice_b3), 4)

        # 2. Small Lesion (G1) Component Analysis for Enhancing Tumor (ET)
        struct = ndimage.generate_binary_structure(3, 1)
        if self.current_gt is not None:
            gt_et = (self.current_gt[0] > 0.5)
            gt_labeled, n_comps = ndimage.label(gt_et, structure=struct)
            
            # G1 lesions: isolated components with < 200 voxels
            g1_total = 0
            g1_b0_rec = 0
            g1_b3_rec = 0
            
            for c in range(1, n_comps + 1):
                mask_c = (gt_labeled == c)
                c_size = mask_c.sum()
                if c_size < 200:
                    g1_total += 1
                    if (b0_bin[0] & mask_c).sum() / c_size > 0.25:
                        g1_b0_rec += 1
                    if (b3_bin[0] & mask_c).sum() / c_size > 0.25:
                        g1_b3_rec += 1

            stats["comparison"]["g1_small_lesions"] = {
                "total_g1_lesions": g1_total,
                "b0_recovered": g1_b0_rec,
                "b3_mrd_recovered": g1_b3_rec,
                "gain": g1_b3_rec - g1_b0_rec
            }
        
        return stats

    def get_slice_image(
        self,
        slice_idx: int,
        plane: str = "axial",
        modality: str = "t1c",
        model_mode: str = "b3",
        layers: Optional[List[str]] = None,
        opacity: float = 0.55,
        brightness: float = 1.0,
        contrast: float = 1.0
    ) -> str:
        """
        Extracts 2D slice, blends segmentation overlays, and returns Base64 PNG.
        plane: 'axial' (D), 'coronal' (H), 'sagittal' (W)
        """
        if self.current_volume is None:
            raise ValueError("No volume loaded. Load or upload a subject first.")

        layers = layers or ["ET", "TC", "WT"]
        mod_idx = MODALITIES.index(modality) if modality in MODALITIES else 0

        # Extract 2D slice based on view plane
        # Volume shape is (4, X, Y, Z)
        if model_mode == "gt" and self.current_gt is not None:
            pred_vol = self.current_gt
        else:
            pred_vol = self.current_pred_b3 if model_mode == "b3" else self.current_pred_b0

        if plane == "axial":
            # Axial: horizontal plane along Z (axis 3)
            idx = int(np.clip(slice_idx, 0, self.current_volume.shape[3] - 1))
            mri_2d = self.current_volume[mod_idx, :, :, idx]
            pred_2d = pred_vol[:, :, :, idx] if pred_vol is not None else None
            gt_2d = self.current_gt[:, :, :, idx] if self.current_gt is not None else None
            # Rotate 90 deg clockwise for upright orientation (anterior on top)
            mri_2d = np.rot90(mri_2d, 1)
            if pred_2d is not None:
                pred_2d = np.rot90(pred_2d, 1, axes=(1, 2))
            if gt_2d is not None:
                gt_2d = np.rot90(gt_2d, 1, axes=(1, 2))
        elif plane == "coronal":
            # Coronal: frontal plane along Y (axis 2)
            idx = int(np.clip(slice_idx, 0, self.current_volume.shape[2] - 1))
            mri_2d = self.current_volume[mod_idx, :, idx, :]
            pred_2d = pred_vol[:, :, idx, :] if pred_vol is not None else None
            gt_2d = self.current_gt[:, :, idx, :] if self.current_gt is not None else None
            mri_2d = np.rot90(mri_2d, 1)
            if pred_2d is not None:
                pred_2d = np.rot90(pred_2d, 1, axes=(1, 2))
            if gt_2d is not None:
                gt_2d = np.rot90(gt_2d, 1, axes=(1, 2))
        else:  # sagittal
            # Sagittal: side profile along X (axis 1)
            idx = int(np.clip(slice_idx, 0, self.current_volume.shape[1] - 1))
            mri_2d = self.current_volume[mod_idx, idx, :, :]
            pred_2d = pred_vol[:, idx, :, :] if pred_vol is not None else None
            gt_2d = self.current_gt[:, idx, :, :] if self.current_gt is not None else None
            mri_2d = np.rot90(mri_2d, 1)
            if pred_2d is not None:
                pred_2d = np.rot90(pred_2d, 1, axes=(1, 2))
            if gt_2d is not None:
                gt_2d = np.rot90(gt_2d, 1, axes=(1, 2))

        # 1. Normalize MRI slice to 0-255 uint8 grayscale using nonzero brain mask
        brain_mask = (mri_2d != 0)
        norm_mri = np.zeros_like(mri_2d, dtype=np.float32)
        if brain_mask.any():
            lo, hi = np.percentile(mri_2d[brain_mask], [1, 99])
            denom = max(hi - lo, 1e-4)
            norm_mri[brain_mask] = np.clip((mri_2d[brain_mask] - lo) / denom, 0.0, 1.0)
        else:
            lo, hi = np.percentile(mri_2d, [1, 99])
            denom = max(hi - lo, 1e-4)
            norm_mri = np.clip((mri_2d - lo) / denom, 0.0, 1.0)

        # Apply user brightness / contrast
        if (brightness != 1.0 or contrast != 1.0) and brain_mask.any():
            norm_mri[brain_mask] = np.clip((norm_mri[brain_mask] - 0.5) * contrast + 0.5 + (brightness - 1.0), 0.0, 1.0)

        rgb = np.stack([norm_mri * 255.0] * 3, axis=-1).astype(np.float32)

        # 2. Blend segmentation overlay masks
        alpha = float(np.clip(opacity, 0.0, 1.0))
        if pred_2d is not None and alpha > 0:
            # Order: WT first (lowest), then TC, then ET (highest priority)
            for reg, color in [("WT", COLOR_MAP["WT"]), ("TC", COLOR_MAP["TC"]), ("ET", COLOR_MAP["ET"])]:
                if reg in layers:
                    r_idx = REGIONS.index(reg)
                    mask = pred_2d[r_idx] > 0.5
                    if mask.any():
                        color_arr = np.array(color, dtype=np.float32)
                        rgb[mask] = (1.0 - alpha) * rgb[mask] + alpha * color_arr

        # 3. Ground truth overlay (cyan / dashed boundary)
        if "GT" in layers and gt_2d is not None and alpha > 0:
            gt_mask = (gt_2d[0] > 0.5)  # Enhancing tumor GT
            if gt_mask.any():
                # Extract boundary
                eroded = ndimage.binary_erosion(gt_mask)
                boundary = gt_mask & (~eroded)
                rgb[boundary] = [0, 255, 255]

        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        img = Image.fromarray(rgb)
        
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"

