import os
import math
import warnings
import datetime

import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn as nn  
from torch.nn import functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

from models.AutoEncoderKL import AutoencoderKL as VAE
from models.EMA import EMA
from models.losses import PatchAdversarialLoss
from models.PatchGANDiscriminator import PatchDiscriminator
from models.modality_prior import ModalityPriors

from metrics.SSIM import SSIMMetric
from data.datasets import get_ADNI_dataset
from utils import save_checkpoint, restore_checkpoint, compute_PSNR
from options.options_vae import Option
from monai.losses import SSIMLoss

from tqdm import tqdm
from torch.utils import tensorboard

from monai.utils import set_determinism
os.environ["TOKENIZERS_PARALLELISM"] = "false"

set_determinism(42)

def train(opt):
    # Create checkpoints directory
    work_dir = os.path.join(opt.workdir, opt.model_name, datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    
    sample_dir = os.path.join(work_dir, "samples")
    os.makedirs(sample_dir, exist_ok=True)

    tb_dir = os.path.join(work_dir, "tensorboard")
    os.makedirs(tb_dir, exist_ok=True)
    writer = tensorboard.SummaryWriter(tb_dir)

    modalities = opt.modals_used

    vae = VAE(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        num_res_blocks=opt.num_res_blocks,
        num_channels=opt.num_channels,
        latent_channels=opt.latent_channels,
        attention_levels=opt.attention_levels,
        norm_num_groups=opt.norm_num_groups,
        norm_eps=1e-6,
        with_encoder_nonlocal_attn=opt.with_encoder_nonlocal_attn,
        with_decoder_nonlocal_attn=opt.with_decoder_nonlocal_attn,
        use_convtranspose=False,
        use_flash_attention=torch.device(opt.device).type == "cuda",
    ).to(opt.device)
    

    # Create a dictionary to hold discriminators for each modality
    discriminators = {}

    for modality in modalities:
        discriminators[modality] = PatchDiscriminator(
            spatial_dims=3,
            num_layers_d=3,
            num_channels=16,
            in_channels=1,  # Adjust if needed based on modality
            out_channels=1,
            kernel_size=4,
        ).to(opt.device)

    adv_loss = PatchAdversarialLoss(criterion="least_squares")

    if not all(math.isfinite(w) and w >= 0 for w in (opt.dist_weight, opt.anchor_weight)):
        raise ValueError("Distribution and anchor weights must be finite and nonnegative")
    priors = None
    prior_config = dict(modalities=list(modalities), dist_weight=opt.dist_weight)
    params = list(vae.parameters())
    if opt.dist_weight:
        stride = 2 ** (len(opt.num_channels) - 1)
        shape = (opt.latent_channels, *(n // stride for n in opt.img_size))
        priors = ModalityPriors(modalities, shape, opt.bank_size, opt.prior_warmup_epochs).to(opt.device)
        params.extend(priors.parameters())
        prior_config.update(bank_size=opt.bank_size, warmup=opt.prior_warmup_epochs,
                            anchor_weight=opt.anchor_weight)
    optimizer_g = torch.optim.Adam(params, opt.lr)
    # Create optimizers for each discriminator
    optimizers_d = {
        modality: torch.optim.Adam(discriminators[modality].parameters(), lr=5e-4)
        for modality in modalities
    }
    
    train_loader, val_loader, _ = get_ADNI_dataset(opt)
        
    lr_scheduler_g = CosineAnnealingLR(optimizer_g, T_max=opt.epochs * len(train_loader), eta_min=0.0)
    # Create learning rate schedulers for each discriminator
    lr_schedulers_d = {
        modality: CosineAnnealingLR(optimizers_d[modality], T_max=opt.epochs * len(train_loader), eta_min=0.0)
        for modality in modalities
    }

    ema_vae = EMA(beta=opt.ema_rate, num_updates=opt.num_updates, init_beta=0.5, model=vae.to(opt.device), device=opt.device)
    ema_disc = {
        modality: EMA(beta=opt.ema_rate, num_updates=opt.num_updates, init_beta=0.5, model=discriminators[modality].to(opt.device), device=opt.device)
        for modality in modalities
    }
    
    state_vae = dict(optimizer=optimizer_g, model=vae, ema=ema_vae.ema_model, step=0, resume=None)
    state_disc = {
        modality: dict(optimizer=optimizers_d[modality], model=discriminators[modality], ema=ema_disc[modality].ema_model, step=0, resume=None)
        for modality in modalities
    }
       
    if torch.device(opt.device).type == "cuda" and torch.cuda.device_count() > 1:
        vae = nn.DataParallel(vae).to(opt.device)
        discriminators = {
            modality: nn.DataParallel(discriminators[modality]).to(opt.device)
            for modality in modalities
        }
    else:
        vae = vae.to(opt.device)
        discriminators = {
            modality: discriminators[modality].to(opt.device)
            for modality in modalities
        }
        
    # intermediate checkpoints
    checkpoint_dir = os.path.join(work_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    # meta checkpoints
    checkpoint_meta_dir = os.path.join(os.path.dirname(work_dir), "checkpoints-meta")
    os.makedirs(checkpoint_meta_dir, exist_ok=True)
    state_vae = restore_checkpoint(os.path.join(checkpoint_meta_dir, 'checkpoint_vae.pth'),
                                   state_vae, opt.device, expected_config=prior_config)
    state_disc = {
        modality: restore_checkpoint(os.path.join(checkpoint_meta_dir, f'checkpoint_disc_{modality}.pth'), state_disc[modality], opt.device)
        for modality in modalities
    }
    
    # Keep the bank and prior outside the VAE/EMA weights used by the LDM.
    start_epoch = step = 0
    resume = state_vae.pop('resume')
    if resume is not None:
        start_epoch, step = resume['next_epoch'], state_vae['step']
        if priors is not None:
            priors.load_state_dict(resume['priors'])
        lr_scheduler_g.load_state_dict(resume['scheduler'])
        ema_vae.step = resume['ema_step']
        for name, state in state_disc.items():
            disc_resume = state.pop('resume')
            if not disc_resume or state['step'] != step:
                raise ValueError(f"Missing or inconsistent discriminator checkpoint for {name}")
            lr_schedulers_d[name].load_state_dict(disc_resume['scheduler'])
            ema_disc[name].step = disc_resume['ema_step']
        del resume
    elif state_vae['step']:
        warnings.warn("Legacy VAE weights loaded without history. Restarting warm-up and optimizers.")
    writer.add_text("modality_prior/config", str(prior_config), step)
    ssim_loss_fn = SSIMLoss(spatial_dims=3, data_range=3.0)
    for epoch in range(start_epoch, opt.epochs):
        loss_accumulator = 0
        epoch_l1_loss = 0
        epoch_ssim_loss = 0
        epoch_kl_loss = 0
        epoch_gen_loss = 0
        epoch_disc_loss = 0
        vae.train()
        for modality in modalities:
            discriminators[modality].train()
        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), ncols=150)
        progress_bar.set_description(f"Epoch {epoch}")
        
        for index, (data, ids) in progress_bar:
            selected_images = data['selected_image'].to(opt.device)
            selected_modalities_idx = data['modality'].to(opt.device)

            # Zero grad
            optimizer_g.zero_grad(set_to_none=True)

            # VAE Forward
            images_pred, z_mu, z_sigma = vae(selected_images)
            
            # Reconstruction Loss (L1 + SSIM)
            l1_loss = F.l1_loss(images_pred, selected_images)
            ssim_loss_val = ssim_loss_fn(images_pred, selected_images) 
            recon_loss = l1_loss + opt.perceptual_weight * ssim_loss_val

            # KL Regularization
            kl_loss = 0.5 * torch.sum(z_mu.pow(2) + z_sigma.pow(2) - torch.log(z_sigma.pow(2)) - 1, dim=[1, 2, 3, 4])
            kl_loss = torch.sum(kl_loss) / kl_loss.shape[0]
            
            # Total Generator Base Loss
            loss_g = recon_loss + opt.kl_weight * kl_loss
            if priors is not None:
                match, anchor = priors(z_mu, data['modality'], epoch)
                loss_g = loss_g + opt.dist_weight * (match + opt.anchor_weight * anchor)
                writer.add_scalar("modality_prior/match_kl", match.item(), step)
                writer.add_scalar("modality_prior/anchor_kl", anchor.item(), step)
            
            if epoch > opt.discriminator_start_epoch and opt.use_adv == "True":
                # Discriminator part
                for modality in modalities:
                    target_modal_idx = modalities.index(modality)
                    mask = (selected_modalities_idx == target_modal_idx).squeeze()

                    if mask.ndim == 0: mask = mask.unsqueeze(0) # Handle batch_size=1
                    if mask.any():
                        valid_images_pred = images_pred[mask]
                        valid_images_real = selected_images[mask]
                        
                        # Update Discriminator
                        optimizers_d[modality].zero_grad(set_to_none=True)

                        # Detach generator output to freeze G
                        logits_fake = discriminators[modality](valid_images_pred.contiguous().detach())[-1]
                        loss_d_fake = adv_loss(logits_fake, target_is_real=False, for_discriminator=True)
                        
                        logits_real = discriminators[modality](valid_images_real.contiguous().detach())[-1]
                        loss_d_real = adv_loss(logits_real, target_is_real=True, for_discriminator=True)
                        
                        discriminator_loss = (loss_d_fake + loss_d_real) * 0.5 * opt.adv_weight
                        discriminator_loss.backward()
                        
                        # Gradient Clipping for Stability
                        torch.nn.utils.clip_grad_norm_(discriminators[modality].parameters(), max_norm=1.0)
                        optimizers_d[modality].step()
                        lr_schedulers_d[modality].step()
                        ema_disc[modality].step_ema(discriminators[modality])

                        epoch_disc_loss += discriminator_loss.item() # Logging

                        # Calculate Generator ADV Loss
                        # No detach here! We want gradients to flow back to G
                        logits_fake_for_g = discriminators[modality](valid_images_pred.contiguous())[-1]
                        generator_adv_loss = adv_loss(logits_fake_for_g, target_is_real=True, for_discriminator=False)
                        
                        loss_g = loss_g + opt.adv_weight * generator_adv_loss
                        epoch_gen_loss += generator_adv_loss.item() # Logging

            # Backward
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), max_norm=1.0) # Clipping for VAE too
            optimizer_g.step()
            if priors is not None:
                priors.enqueue(z_mu, data['modality'])
            lr_scheduler_g.step()
            ema_vae.step_ema(vae)

            loss_accumulator += loss_g.detach().item()
            epoch_l1_loss += l1_loss.item()
            epoch_ssim_loss += ssim_loss_val.item()
            epoch_kl_loss += kl_loss.item()
            progress_bar.set_postfix(
                {
                    "total": loss_accumulator / (index + 1),
                    "l1": epoch_l1_loss / (index + 1),
                    "ssim": epoch_ssim_loss / (index + 1),
                    "kl": epoch_kl_loss / (index + 1),
                    "gen": epoch_gen_loss / (index + 1),
                    "disc": epoch_disc_loss / (index + 1),
                }
            )

            writer.add_scalar("training_loss", loss_g.item(), step)
            writer.add_scalar("l1_loss", l1_loss.item(), step)
            writer.add_scalar("ssim_loss", ssim_loss_val.item(), step)
            writer.add_scalar("kl_loss", kl_loss.item(), step)
            writer.add_scalar("lr", lr_scheduler_g.get_last_lr()[0], step)
            
            
            step += 1
            state_vae['step'] = step
            for modality in modalities:
                state_disc[modality]['step'] = step
            
        progress_bar.close()
        # Save a temporary checkpoint to resume training after pre-emption periodically
        if epoch % opt.save_interval == 0 or epoch == opt.epochs - 1:
            save_checkpoint(os.path.join(checkpoint_dir, f'checkpoint_vae_{epoch}.pth'), state_vae)
            for modality in modalities:
                save_checkpoint(os.path.join(checkpoint_dir, f'checkpoint_disc_{modality}_{epoch}.pth'), state_disc[modality])
        
        save_checkpoint(os.path.join(checkpoint_meta_dir, 'checkpoint_vae.pth'), state_vae,
                        resume=dict(next_epoch=epoch + 1, config=prior_config,
                                    priors=priors.state_dict() if priors is not None else None,
                                    scheduler=lr_scheduler_g.state_dict(), ema_step=ema_vae.step))
        for modality in modalities:
            save_checkpoint(os.path.join(checkpoint_meta_dir, f'checkpoint_disc_{modality}.pth'), state_disc[modality],
                            resume=dict(scheduler=lr_schedulers_d[modality].state_dict(),
                                        ema_step=ema_disc[modality].step))
        
        # Report the loss on an evaluation dataset periodically
        if epoch % opt.eval_interval == 0:
            vae.eval()
            psnr = [[] for _ in range(len(modalities))]
            ssim = [[] for _ in range(len(modalities))]
            eval_progress_bar = tqdm(enumerate(val_loader), total=len(val_loader), ncols=130)
            with torch.no_grad():
                for valid_step, (eval_data, eval_ids) in eval_progress_bar:
                    images = eval_data['image'].to(opt.device)
                    modal_available = eval_data['modal_available'].to(opt.device)
                    
                    images_batch = []
                    batch_modality_indices = []
                    for batch_idx in range(images.shape[0]):
                        for modal_idx, modal in enumerate(modalities):
                            if modal_available[batch_idx, modal_idx]:
                                images_batch.append(images[batch_idx, modal_idx:modal_idx+1, ...])
                                batch_modality_indices.append(modal_idx)
                    images_batch = torch.stack(images_batch, dim=0)
                    batch_modality_indices = torch.tensor(batch_modality_indices, device=opt.device)

                    latents = ema_vae.ema_model.encode_stage_2_inputs(images_batch)                    
                    images_pred = ema_vae.ema_model.decode_stage_2_outputs(latents)
                    
                    for batch_index in range(images_batch.shape[0]):
                        image = images_batch[batch_index, 0, ...].unsqueeze(0).unsqueeze(0)
                        image_pred = images_pred[batch_index, 0, ...].unsqueeze(0).unsqueeze(0)
                        ssim_metric = SSIMMetric(spatial_dims=3, reduction="mean", data_range=3.0)
                        image_index = batch_modality_indices[batch_index].item()
                        psnr[image_index].append(compute_PSNR(image_pred, image, max_pixel=3.0).item())
                        ssim[image_index].append(torch.mean(ssim_metric(image_pred, image)).item())
                            
                    
                    if valid_step == 0:      
                        print(np.mean(latents.cpu().numpy(), axis=(0, 2, 3, 4)))
                        print(np.std(latents.cpu().numpy(), axis=(0, 2, 3, 4))) 
                        vmin = 0
                        vmax = 3.0 
                        fig, ax = plt.subplots(len(images_batch) * 2, 1, figsize=(3, 3 * len(images_batch) * 2))
                        cbar_ax = fig.add_axes([.91, .3, .03, .4])
                        for batch_index in range(images_batch.shape[0]):
                            image = images_batch[batch_index, 0, :, :, images_batch.shape[-1]//2].cpu()
                            sns.heatmap(image, ax=ax[batch_index * 2], xticklabels=False, yticklabels=False, cbar_ax=cbar_ax, vmin=vmin, vmax=vmax, cmap='hot')
                            image = images_pred[batch_index, 0, :, :, images_pred.shape[-1]//2].cpu()
                            sns.heatmap(image, ax=ax[batch_index * 2 + 1], xticklabels=False, yticklabels=False, cbar_ax=cbar_ax, vmin=vmin, vmax=vmax, cmap='hot')
                            
                        plt.savefig(os.path.join(sample_dir, f"validation_{epoch}.png"))
                        plt.close()
                    

                for image_index, modality in enumerate(modalities):
                    if len(psnr[image_index]) != 0:
                        psnr_scalar = torch.tensor(psnr[image_index]).mean().item()
                        ssim_scalar = torch.tensor(ssim[image_index]).mean().item()
                        writer.add_scalar(f"eval_psnr_{modality}", psnr_scalar, epoch)
                        writer.add_scalar(f"eval_ssim_{modality}", ssim_scalar, epoch)
                        print(f"PSNR {modality}: {psnr_scalar}")
                        print(f"SSIM {modality}: {ssim_scalar}")
                    else:
                        print(f"No valid samples for modality {modality} during evaluation.")

            eval_progress_bar.close()
        torch.cuda.empty_cache()
    writer.close()


if __name__ == "__main__":
    option = Option()
    option.parser.add_argument('--device', type=torch.device, default=torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    opt = option.parse()

    train(opt)
