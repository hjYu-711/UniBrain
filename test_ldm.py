import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import torch

# Models
from models.AutoEncoderKL import AutoencoderKL as VAE
from models.DiffusionUNet import DiffusionModelUNet
from models.DDIMScheduler import DDIMScheduler
from models.DDIMInferer import DDIMInferer

from metrics.SSIM import SSIMMetric

# Data & Options
from data.datasets import get_ADNI_dataset
from utils import restore_checkpoint
from options.options_diffusion import Option

from tqdm import tqdm

import nibabel as nib

# === CSV + metaROI ===
import pandas as pd
import csv
from DK_Labels import FDG_meta_ROI_labels, Abeta_meta_ROI_labels, Tau_meta_ROI_labels


def _safe_get_id(longitudianl_ids_tp):
    """
    Try to parse subject/session from dataset ids object (dict-like).
    Falls back to string if missing.
    """
    subject = None
    session = None
    if isinstance(longitudianl_ids_tp, dict):
        subject = longitudianl_ids_tp.get("subject_id", None) or longitudianl_ids_tp.get("subject", None)
        session = longitudianl_ids_tp.get("session_id", None) or longitudianl_ids_tp.get("session", None)
    if subject is None:
        subject = str(longitudianl_ids_tp)
    if session is None:
        session = ""
    return subject, session


def _compute_psnr(pred: torch.Tensor, real: torch.Tensor, data_range: float = 3.0) -> float:
    """pred/real: [1,1,D,H,W] float tensors"""
    dr = torch.tensor(float(data_range), device=pred.device).clamp_min(1e-8)
    mse = torch.mean((pred - real) ** 2)
    psnr = 20.0 * torch.log10(dr) - 10.0 * torch.log10(mse.clamp_min(1e-12))
    return float(psnr.item())


def _meta_roi_mean(vol: torch.Tensor, seg: torch.Tensor, roi_labels: list[int]) -> float:
    """
    vol:  [D,H,W] or [1,D,H,W] or [1,1,D,H,W]
    seg:  [D,H,W] or [1,D,H,W] or [1,1,D,H,W]
    """
    while vol.ndim > 3:
        vol = vol.squeeze(0)
    while seg.ndim > 3:
        seg = seg.squeeze(0)

    vol = vol.float()
    seg = seg.long()

    labels = torch.as_tensor(roi_labels, device=seg.device, dtype=seg.dtype)
    mask = torch.isin(seg, labels)
    denom = mask.sum().clamp_min(1)
    mean_val = (vol * mask).sum() / denom
    return float(mean_val.item())

def _sanitize_path_component(x: str) -> str:
    s = str(x)
    for ch in [":", "/", "\\", "|", "?", "*", '"', "<", ">"]:
        s = s.replace(ch, "_")
    return s.strip() if s.strip() else "NA"


def _to_3d_numpy(vol: torch.Tensor) -> np.ndarray:
    """
    Convert tensor to 3D numpy [D,H,W] float32.
    Accepts: [D,H,W], [1,D,H,W], [1,1,D,H,W]
    """
    v = vol.detach().float().cpu()
    while v.ndim > 3:
        v = v.squeeze(0)
    return v.numpy().astype(np.float32)


def _save_nifti_gz(path_nii_gz: str, vol_3d: np.ndarray, affine: np.ndarray | None = None):
    os.makedirs(os.path.dirname(path_nii_gz), exist_ok=True)
    if affine is None:
        affine = np.eye(4, dtype=np.float32)
    img = nib.Nifti1Image(vol_3d, affine=affine)
    nib.save(img, path_nii_gz)


@torch.no_grad()
def evaluate(
    unet,
    vae,
    inferer,
    scheduler,
    opt,
    epoch,
    sample_dir,
    longitudianl_data,
    longitudianl_ids,
    scale_factor=1.0,
):
    """Same evaluation as in train_ldm.py (real image inversion + edit + decode + save grid + metrics)."""
    longitudianl_ids = longitudianl_ids[0]

    # --- Baseline (TP0) ---
    baseline_data = longitudianl_data[0]
    print(f"Evaluating Subject {longitudianl_ids} with baseline MRI TP0 and {len(longitudianl_data)} total timepoints.")
    print(f"baseline_image shape: {baseline_data['image'].shape}")

    # baseline MRI [1,1,D,H,W]
    baseline_mri = baseline_data["image"][:, opt.modals_used.index("T1w")].unsqueeze(1).to(opt.device)

    baseline_sex = baseline_data["Sex"].to(opt.device)
    baseline_apoe = baseline_data["APOE4"].to(opt.device)

    baseline_apoe_mask = baseline_data["APOE_mask"].to(opt.device)

    num_timepoints = len(longitudianl_data)
    tracer_names = [m for m in opt.modals_used if m != "T1w"]
    n_tracers = len(tracer_names)

    # Save volumes as NIfTI (.nii.gz): real + syn (and T1w input)
    save_nii = bool(getattr(opt, "save_nii", False))
    default_affine = None
    if save_nii and isinstance(baseline_data, dict) and "affine" in baseline_data:
        try:
            default_affine = np.asarray(baseline_data["affine"]).astype(np.float32)
        except Exception:
            default_affine = None

    # For grid: only store middle slice (avoid keeping full volumes)
    D, H, W = baseline_mri.shape[-3:]
    z_idx = W // 2
    mri_slice = baseline_mri[0, 0, :, :, z_idx].detach().float().cpu().numpy()

    # pre-create directories for nii
    if save_nii:
        vol_root = os.path.join(sample_dir, "nii")
        # save baseline input MRI once at TP00
        ids_tp0 = longitudianl_ids[0] if isinstance(longitudianl_ids, (list, tuple)) and len(longitudianl_ids) > 0 else {}
        subject0, session0 = _safe_get_id(ids_tp0)
        safe_subject0 = _sanitize_path_component(subject0)
        safe_session0 = _sanitize_path_component(session0)
        tp0_dir = os.path.join(vol_root, safe_subject0, safe_session0, "TP00")
        os.makedirs(tp0_dir, exist_ok=True)
        t1_3d = _to_3d_numpy(baseline_mri[0, 0])
        _save_nifti_gz(os.path.join(tp0_dir, "T1w_input.nii.gz"), t1_3d, affine=default_affine)

    # Metrics accumulators
    ssim_metric = SSIMMetric(spatial_dims=3, data_range=3.0)
    psnr_rows_3d: list[tuple[int, str, float]] = []
    ssim_rows_3d: list[tuple[int, str, float]] = []

    # CSV rows (per timepoint)
    csv_rows = []

    # For grid: cache slices only (TP x tracer x {gen,real})
    gen_slices = [[None for _ in range(n_tracers)] for _ in range(num_timepoints)]
    real_slices = [[None for _ in range(n_tracers)] for _ in range(num_timepoints)]

    # precompute tracer modality ids (Btr)
    tracer_mod_ids = torch.tensor([opt.modals_used.index(tn) for tn in tracer_names], device=opt.device, dtype=torch.long)

    # encode baseline once (then repeat per TP)
    z_src_1 = vae.encode_stage_2_inputs(baseline_mri) * scale_factor  # [1,C,D,H,W]

    for tp in range(num_timepoints):
        # target conditions (scalar)
        age_tp = longitudianl_data[tp]["Age"].to(opt.device).view(1, 1)
        if tp == 0:
            cdr_tp = longitudianl_data[tp]["CDR"].to(opt.device).view(1, 1)
            cdr_mask_tp = longitudianl_data[tp]["CDR_mask"].to(opt.device).view(-1)  # [1]
        else:
            cdr_tp = torch.tensor([[0.0]], device=opt.device, dtype=age_tp.dtype)
            cdr_mask_tp = torch.tensor([0.0], device=opt.device, dtype=age_tp.dtype)

        # ids for this tp
        ids_tp = longitudianl_ids[tp] if isinstance(longitudianl_ids, (list, tuple)) and len(longitudianl_ids) > tp else {}
        subject, session = _safe_get_id(ids_tp)

        # seg for metaROI
        seg = longitudianl_data[tp].get("seg", None)
        if seg is not None:
            seg = seg.to(opt.device)

        age_raw_tp = longitudianl_data[tp]["Age_raw"].to(opt.device).view(1, 1)
        cdr_raw_tp = longitudianl_data[tp]["CDR_raw"].to(opt.device).view(1, 1)
        row = {
            "subject": subject,
            "session": session,
            "timepoint": int(tp),
            "age": float(age_raw_tp.item()),
            "cdr": float(cdr_raw_tp.item()),
            "apoe": float(baseline_apoe.item()) if torch.is_tensor(baseline_apoe) and baseline_apoe.numel() == 1 else baseline_apoe,
            "sex": int(baseline_sex.item()) if torch.is_tensor(baseline_sex) and baseline_sex.numel() == 1 else baseline_sex,
        }

        # save nii per tp if enabled
        if save_nii:
            safe_subject = _sanitize_path_component(subject)
            safe_session = _sanitize_path_component(session)
            tp_dir = os.path.join(vol_root, safe_subject, safe_session, f"TP{tp:02d}")
            os.makedirs(tp_dir, exist_ok=True)

        # ===== batch all tracers (B = n_tracers) =====
        Btr = n_tracers
        z_src = z_src_1.repeat(Btr, *([1] * (z_src_1.ndim - 1)))  # [Btr,C,D,H,W]

        # context batched for all tracers
        tgt_ctx = {
            "age": age_tp.repeat(Btr, 1),
            "cdr": cdr_tp.repeat(Btr, 1),
            "apoe": baseline_apoe.repeat(Btr, *([1] * (baseline_apoe.ndim - 1))) if torch.is_tensor(baseline_apoe) else baseline_apoe,
            "sex": baseline_sex.repeat(Btr, *([1] * (baseline_sex.ndim - 1))) if torch.is_tensor(baseline_sex) else baseline_sex,
            "modality": tracer_mod_ids,  # [Btr]
        }
        tgt_ctx_mask = {
            "cdr": cdr_mask_tp.view(-1).repeat(Btr),                       # [Btr]
            "apoe": baseline_apoe_mask.view(-1).repeat(Btr),               # [Btr]
        }
        # one CFG sampling call generates all tracers
        z_tgt = inferer.CFG_sample(
            inputs=z_src,
            ref=z_src,
            context=tgt_ctx,
            context_mask=tgt_ctx_mask,
            diffusion_model=unet,
            scheduler=scheduler,
            save_intermediates=False,
            guidance_scale=getattr(opt, "guidance_scale", 7.5),
            verbose=False,
        )  # [Btr,C,D,H,W]

        pred_all = vae.decode_stage_2_outputs(z_tgt / scale_factor)  # [Btr,1,D,H,W]
        real_tp = longitudianl_data[tp]["image"]
        if tp == 0:
            pred_all_baseline = pred_all.clone()
            real_all_baseline = real_tp.clone()
        
        for j, tn in enumerate(tracer_names):
            pred = pred_all[j : j + 1]
            pred_baseline = pred_all_baseline[j : j + 1]
            real_baseline = real_all_baseline[:, opt.modals_used.index(tn)].unsqueeze(0).to(opt.device).float()

            real_vol = real_tp[:, opt.modals_used.index(tn)]
            if real_vol.ndim == 3:
                real_vol = real_vol.unsqueeze(0)
            real = real_vol.unsqueeze(0).to(opt.device).float()

            row[f"psnr_{tn}"] = _compute_psnr(pred, real, data_range=3.0)
            ssim_val = ssim_metric(pred, real)
            if isinstance(ssim_val, (tuple, list)):
                ssim_val = ssim_val[0]
            row[f"ssim_{tn}"] = float(ssim_val.mean().item())
            psnr_rows_3d.append((tp, tn, row[f"psnr_{tn}"]))
            ssim_rows_3d.append((tp, tn, row[f"ssim_{tn}"]))

            row[f"psnr_{tn}_naive_pred"] = _compute_psnr(pred_baseline, real, data_range=3.0)
            ssim_val_naive_pred = ssim_metric(pred_baseline, real)
            if isinstance(ssim_val_naive_pred, (tuple, list)):
                ssim_val_naive_pred = ssim_val_naive_pred[0]
            row[f"ssim_{tn}_naive_pred"] = float(ssim_val_naive_pred.mean().item()) 

            row[f"psnr_{tn}_naive_real"] = _compute_psnr(real_baseline, real, data_range=3.0)
            ssim_val_naive_real = ssim_metric(real_baseline, real)
            if isinstance(ssim_val_naive_real, (tuple, list)):
                ssim_val_naive_real = ssim_val_naive_real[0]
            row[f"ssim_{tn}_naive_real"] = float(ssim_val_naive_real.mean().item())

            labels = None
            if hasattr(opt, "metaroi_labels") and isinstance(opt.metaroi_labels, dict):
                labels = opt.metaroi_labels.get(tn, None)
            if labels is None and hasattr(opt, f"metaroi_labels_{tn}"):
                labels = getattr(opt, f"metaroi_labels_{tn}")

            if (labels is None) or (seg is None):
                row[f"metaroi_{tn}_real"] = float("nan")
                row[f"metaroi_{tn}_syn"] = float("nan")
            else:
                row[f"metaroi_{tn}_real"] = _meta_roi_mean(real[0, 0], seg, labels)
                row[f"metaroi_{tn}_syn"] = _meta_roi_mean(pred[0, 0], seg, labels)

            gen_slices[tp][j] = pred[0, 0, :, :, z_idx].detach().float().cpu().numpy()
            real_slices[tp][j] = real[0, 0, :, :, z_idx].detach().float().cpu().numpy()

            if save_nii:
                syn_3d = _to_3d_numpy(pred[0, 0])
                real_3d = _to_3d_numpy(real[0, 0])
                _save_nifti_gz(os.path.join(tp_dir, f"{tn}_syn.nii.gz"), syn_3d, affine=default_affine)
                _save_nifti_gz(os.path.join(tp_dir, f"{tn}_real.nii.gz"), real_3d, affine=default_affine)

            del pred, real

        csv_rows.append(row)

        print(row)

        del z_src, z_tgt, pred_all
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # free GPU tensors for this tp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -------- Save grid (uses cached slices only) --------
    sns.set_theme(style="white")
    n_rows = num_timepoints
    n_cols = 1 + 2 * n_tracers
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 3.0 * n_rows), squeeze=False)

    col_titles = ["MRI (baseline input)"]
    for tn in tracer_names:
        col_titles += [f"{tn} (gen)", f"{tn} (real)"]

    for r in range(n_rows):
        ax0 = axes[r, 0]
        sns.heatmap(mri_slice, ax=ax0, cmap="gray", cbar=False, xticklabels=False, yticklabels=False)
        ax0.set_xlabel("")
        ax0.set_ylabel("")
        ax0.set_title(col_titles[0] if r == 0 else "")

        for j, tn in enumerate(tracer_names):
            c_gen = 1 + 2 * j
            c_real = c_gen + 1

            axg = axes[r, c_gen]
            sns.heatmap(gen_slices[r][j], ax=axg, cmap="hot", cbar=False, xticklabels=False, yticklabels=False, vmin=0.0, vmax=3.0)
            axg.set_title(col_titles[c_gen] if r == 0 else "")

            axr = axes[r, c_real]
            sns.heatmap(real_slices[r][j], ax=axr, cmap="hot", cbar=False, xticklabels=False, yticklabels=False, vmin=0.0, vmax=3.0)
            axr.set_title(col_titles[c_real] if r == 0 else "")

        axes[r, 0].set_ylabel(f"TP {r}", rotation=90)

    plt.tight_layout()
    out_path = os.path.join(sample_dir, f"test_edit_grid_subject_{subject}.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # -------- Save metrics txt (unchanged format) --------
    psnr_mean_3d = float(np.mean([v for _, _, v in psnr_rows_3d])) if psnr_rows_3d else float("nan")
    ssim_mean_3d = float(np.mean([v for _, _, v in ssim_rows_3d])) if ssim_rows_3d else float("nan")

    out_metrics = os.path.join(sample_dir, f"test_metrics_3d.txt")
    with open(out_metrics, "w", encoding="utf-8") as f:
        f.write(f"Epoch {epoch}\n")
        f.write(f"PSNR_mean_3d\t{psnr_mean_3d:.6f}\n")
        f.write(f"SSIM_mean_3d\t{ssim_mean_3d:.6f}\n\n")
        f.write("timepoint\ttracer\tpsnr_3d\n")
        for tp, tn, v in psnr_rows_3d:
            f.write(f"{tp}\t{tn}\t{v:.6f}\n")
        f.write("\n")
        f.write("timepoint\ttracer\tssim_3d\n")
        for tp, tn, v in ssim_rows_3d:
            f.write(f"{tp}\t{tn}\t{v:.6f}\n")

    return csv_rows


def test(opt):
    # 1. Setup directories
    exp_name = f"longitudinal_prediction"
    work_dir = os.path.join(opt.workdir, opt.model_name, exp_name)
    sample_dir = os.path.join(work_dir, "samples")
    os.makedirs(sample_dir, exist_ok=True)

    # 2. Load VAE (Frozen)
    print("Loading VAE...")
    vae = VAE(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        num_res_blocks=opt.num_res_blocks_vae,
        num_channels=opt.num_channels_vae,
        latent_channels=opt.latent_channels,
        attention_levels=opt.attention_levels_vae,
        norm_num_groups=opt.norm_num_groups_vae,
        norm_eps=1e-6,
        with_encoder_nonlocal_attn=opt.with_encoder_nonlocal_attn_vae,
        with_decoder_nonlocal_attn=opt.with_decoder_nonlocal_attn_vae,
        use_convtranspose=False,
        use_flash_attention=True,
    ).to(opt.device)

    vae_ckpt_path = "path_to_your_trained_vae_checkpoint.pth"  # <-- UPDATE THIS PATH
    if os.path.exists(vae_ckpt_path):
        state_vae = dict(optimizer=None, model=None, ema=vae, step=0)
        state_vae = restore_checkpoint(vae_ckpt_path, state_vae, opt.device, pretrain=True)
    else:
        print(f"WARNING: VAE checkpoint not found at {vae_ckpt_path}!")

    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False

    # 3. Load UNet
    print("Loading Diffusion UNet...")
    unet = DiffusionModelUNet(
        spatial_dims=3,
        in_channels=opt.latent_channels,
        out_channels=opt.latent_channels,
        num_res_blocks=opt.num_res_blocks,
        num_channels=opt.num_channels,
        num_head_channels=opt.num_head_channels,
        attention_levels=opt.attention_levels,
        norm_num_groups=opt.norm_num_groups,
        num_modalities=len(opt.modals_used),
        num_apoe=3,
        num_sex=2,
        gff_scale_age=opt.gff_scale_age,
        gff_scale_cdr=opt.gff_scale_cdr,
    ).to(opt.device)

    # 4. Scheduler & Inferer
    scheduler = DDIMScheduler(
        num_train_timesteps=opt.num_train_timesteps,
        num_inference_steps=opt.num_inference_steps,
        schedule=opt.schedule,
        clip_sample=opt.clip_sample,
        set_alpha_to_one=opt.set_alpha_to_one,
        steps_offset=opt.steps_offset,
        prediction_type=opt.prediction_type,
        clip_sample_max=opt.clip_sample_max,
        clip_sample_min=opt.clip_sample_min,
    ).to(opt.device)
    inferer = DDIMInferer(opt, scheduler)

    # 5. Restore UNet weights
    ckpt_path = "path_to_your_trained_unet_checkpoint.pth"  # <-- UPDATE THIS PATH
    state_unet = dict(optimizer=None, model=unet, ema=None, step=0)
    state_unet = restore_checkpoint(ckpt_path, state_unet, opt.device, pretrain=False)

    unet.eval()

    # 6. Data loader (use test_loader)
    _, _, test_loader = get_ADNI_dataset(opt)

    # 7. Run evaluation on N subjects + collect CSV
    scale_factor = opt.latent_scale_factor if hasattr(opt, "latent_scale_factor") else 1.0
    max_subjects = int(getattr(opt, "test_num_subjects", 1000))

    all_rows = []
    print(f"Running test on {max_subjects} subject(s). Saving outputs to: {sample_dir}")
    pbar = tqdm(enumerate(test_loader), total=min(len(test_loader), max_subjects), ncols=120)
    for i, (longitudianl_data, longitudianl_ids) in pbar:
        if i >= max_subjects:
            break
        rows = evaluate(
            unet=unet,
            vae=vae,
            inferer=inferer,
            scheduler=scheduler,
            opt=opt,
            epoch=i,
            sample_dir=sample_dir,
            longitudianl_data=longitudianl_data,
            longitudianl_ids=longitudianl_ids,
            scale_factor=scale_factor,
        )
        all_rows.extend(rows)

    # 8. Save CSV
    if all_rows:
        df = pd.DataFrame(all_rows)
        csv_path = os.path.join(sample_dir, "results.csv")
        df.to_csv(csv_path, sep=",", index=False, quoting=csv.QUOTE_MINIMAL, quotechar='"', encoding="utf-8")
        print(f"Saved CSV to: {csv_path}")
    else:
        print("No rows collected; CSV not saved.")


if __name__ == "__main__":
    option = Option()
    option.parser.add_argument(
        "--save_nii",
        action="store_true",
        default=True,
        help="Save real/syn volumes as .nii.gz under samples/nii/{subject}/{session}/TPxx/.",
    )
    option.parser.add_argument(
        "--device",
        type=torch.device,
        default=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"),
    )
    option.parser.add_argument(
        "--test_ckpt",
        type=str,
        default=None,
        help="Path to UNet checkpoint (.pth). If None, will try opt.workdir/opt.model_name/checkpoints-meta/checkpoint_unet.pth",
    )
    option.parser.add_argument(
        "--test_num_subjects",
        type=int,
        default=1000,
        help="How many test subjects (batches) to run from test_loader.",
    )
    option.parser.add_argument('--input_modal_test', type=list, default=['T1w'])
    opt = option.parse()
    opt = option.parser.parse_args()

    opt.is_testing = True
    opt.longitudinal = True  # test on cross-sectional data
    opt.eval_batchsize = 1  # for easier per-subject handling; can increase if GPU allows


    opt.metaroi_labels = {
        "FDG": FDG_meta_ROI_labels,
        "AV45": Abeta_meta_ROI_labels,
        "AV1451": Tau_meta_ROI_labels,
    }

    test(opt)