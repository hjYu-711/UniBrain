import os
import numpy as np
import datetime
import math
import random
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import autocast, GradScaler

# Models
from models.AutoEncoderKL import AutoencoderKL as VAE
from models.DiffusionUNet import DiffusionModelUNet
from models.DDIMScheduler import DDIMScheduler
from models.DDIMInferer import DDIMInferer
from models.EMA import EMA

from metrics.SSIM import SSIMMetric

# Data & Options
from data.datasets import get_ADNI_dataset
from utils import save_checkpoint, restore_checkpoint
from options.options_diffusion import Option

from tqdm import tqdm
from torch.utils import tensorboard

def train(opt):
    # 1. Setup Directories
    work_dir = os.path.join(opt.workdir, opt.model_name, datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    sample_dir = os.path.join(work_dir, "samples")
    ckpt_dir = os.path.join(work_dir, "checkpoints")
    os.makedirs(sample_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    
    writer = tensorboard.SummaryWriter(os.path.join(work_dir, "tensorboard"))
    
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
    
    # Load VAE weights (adjust path as needed)
    vae_ckpt_path = "path_to_your_trained_vae_checkpoint.pth"  # <-- UPDATE THIS PATH
    if os.path.exists(vae_ckpt_path):
        state_vae = dict(optimizer=None, model=None, ema=vae, step=0) 
        # Resume training when intermediate checkpoints are detected
        state_vae = restore_checkpoint(vae_ckpt_path, state_vae, opt.device, pretrain=True)
    else:
        print(f"WARNING: VAE checkpoint not found at {vae_ckpt_path}!")

    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False
        
    # 3. Setup Diffusion Model (UNet)
    print("Setting up Diffusion Model...")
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
        num_apoe=3, # 0,1,2 for valid APOE4 counts, -1 for unknown
        num_sex=2,  # 0 is female, 1 is male, -1 for unknown
        gff_scale_age=opt.gff_scale_age,
        gff_scale_cdr=opt.gff_scale_cdr,
    ).to(opt.device)
    
    # 4. Setup Scheduler & Inferer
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

    # 5. Data Loader
    train_loader, val_loader, test_loader = get_ADNI_dataset(opt)
    
    # 6. Optimizer & Scaler
    optimizer = torch.optim.AdamW(unet.parameters(), lr=opt.lr, weight_decay=opt.weight_decay)
    lr_scheduler = CosineAnnealingLR(optimizer, T_max=opt.epochs * len(train_loader), eta_min=0.0)
    scaler = GradScaler() # For Mixed Precision

    # 7. Exponential Moving Average (EMA) Model
    print("Setting up EMA Model...")
    ema_unet = EMA(beta=opt.ema_rate, num_updates=opt.num_updates, init_beta=0.5, model=unet.to(opt.device), device=opt.device)
    
    # 8. Resume from Checkpoint if available
    state_unet = dict(optimizer=optimizer, model=unet, ema=ema_unet.ema_model, step=0) 
    checkpoint_dir = os.path.join(work_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    # meta checkpoints
    checkpoint_meta_dir = os.path.join(os.path.dirname(work_dir), "checkpoints-meta")
    os.makedirs(checkpoint_meta_dir, exist_ok=True)
    state_unet = restore_checkpoint(os.path.join(checkpoint_meta_dir, f'checkpoint_unet.pth'), state_unet, opt.device)
    
    # 9. Training Loop
    step = 0
    # Latent Scale Factor (Normalizes latents to std=1 for diffusion)
    scale_factor = opt.latent_scale_factor if hasattr(opt, 'latent_scale_factor') else 1.0

    test_iter = iter(val_loader)
    
    for epoch in range(opt.epochs):
        unet.train()
        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), ncols=150)
        progress_bar.set_description(f"Epoch {epoch}")
        
        loss_epoch = 0.0
        loss_epoch_latent = 0.0
        loss_epoch_x0 = 0.0
        
        for idx, (batch, ids) in progress_bar:
            # Get Data
            mri_images = batch['t1w_image'].to(opt.device)  # [B,1,D,H,W]
            pet_images = batch['selected_pet_image'].to(opt.device)
            selected_pet_modal = batch['modality_pet'].to(opt.device)
            
            optimizer.zero_grad(set_to_none=True)
            
            with autocast(device_type=opt.device.type, enabled=True):
                # A. VAE Encode -> Latent
                with torch.no_grad():
                    ref_latents = vae.encode_stage_2_inputs(mri_images) 
                    pet_latents = vae.encode_stage_2_inputs(pet_images)
                    
                    ref_latents = ref_latents * scale_factor
                    pet_latents = pet_latents * scale_factor

                # B. Prepare Conditioning
                age = batch['Age'].to(opt.device)
                cdr = batch['CDR'].to(opt.device)
                cdr_mask = batch['CDR_mask'].to(opt.device)
                sex = batch['Sex'].to(opt.device)
                apoe = batch['APOE4'].to(opt.device)
                apoe_mask = batch['APOE_mask'].to(opt.device)

                context = {
                    'modality': selected_pet_modal,  # [B] modality index for each sample
                    'age': age,
                    'cdr': cdr,
                    'apoe': apoe,
                    'sex': sex,
                }
                context_mask = {
                    'cdr': cdr_mask,
                    'apoe': apoe_mask,
                }

                # Randomly drop conditioning for null-conditioned training
                # 0 means no condition, 1 means keep condition
                cond_mask = torch.where(
                    torch.rand(ref_latents.shape[0], device=opt.device) < opt.null_cond_prob,
                    torch.tensor(0.0, device=opt.device),
                    torch.tensor(1.0, device=opt.device),
                )
                
                # C. Predict Noise
                noise = torch.randn_like(ref_latents).to(opt.device)
                timesteps = torch.randint(
                    0, inferer.scheduler.num_train_timesteps, (opt.training_batchsize,), device=ref_latents.device
                ).long()
                pred_pet_latents, noisy_image = inferer(
                    input=pet_latents,
                    ref=ref_latents,
                    diffusion_model=unet,
                    noise=noise,
                    timesteps=timesteps,
                    context=context,
                    context_mask=context_mask,
                    cond_mask=cond_mask
                )

                # D. Predict Target Image
                pred_pet = vae.decode_stage_2_outputs(pred_pet_latents / scale_factor)  # decode expects unscaled latents
                
                # E. Loss
                loss_latent = F.mse_loss(pred_pet_latents.float(), pet_latents.float())
                loss_x0 = F.mse_loss(pred_pet.float(), pet_images.float())
                loss = loss_latent + loss_x0
            
            # Backward
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            lr_scheduler.step()
            
            # Logging
            loss_epoch += loss.item()
            loss_epoch_latent += loss_latent.item()
            loss_epoch_x0 += loss_x0.item()
            writer.add_scalar("train_loss", loss.item(), step)
            step += 1
            progress_bar.set_postfix({
                "loss": loss_epoch / (idx + 1),
                "loss_epsilon": loss_epoch_latent / (idx + 1),
                "loss_x0": loss_epoch_x0 / (idx + 1),
            })
            
        # End of Epoch
        print(f"Epoch {epoch} Loss: {loss_epoch / len(train_loader):.4f}")
        
        # Checkpoint
        if epoch % opt.save_interval == 0:
            save_checkpoint(os.path.join(ckpt_dir, f'checkpoint_epoch_{epoch}.pth'), state_unet)
            # Save meta checkpoint for resuming
            save_checkpoint(os.path.join(checkpoint_meta_dir, f'checkpoint_unet.pth'), state_unet)
            
if __name__ == "__main__":
    option = Option()
    option.parser.add_argument('--device', type=torch.device, default=torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    opt = option.parse()
    opt = option.parser.parse_args()
    train(opt)