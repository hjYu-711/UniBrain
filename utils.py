import re
import torch.nn as nn
import numpy as np
import torch 
import random
import os
import logging
from skimage.metrics import structural_similarity as ssim

def compute_SSIM(img1, img2):
    img1 = img1.cpu().numpy()
    img2 = img2.cpu().numpy()
    ssim_value = ssim(img1, img2, data_range=img1.max() - img1.min(), multichannel=True)
    return ssim_value

def compute_MSE(pred, target):
    return torch.mean((pred - target) ** 2)

def compute_PSNR(pred, target, max_pixel=3.0):
    # pred = (pred - torch.min(pred)) / (torch.max(pred) - torch.min(pred))
    # target = (target - torch.min(target)) / (torch.max(target) - torch.min(target))
    mse = compute_MSE(pred, target)
    if mse == 0:
        return torch.tensor(100.0)
    else:
        B = target.shape[0]
        psnr = 10 * torch.log10(max_pixel ** 2 / mse)
    return psnr

def condition_weight_cosine(num_train_timesteps):
    t = np.linspace(0, num_train_timesteps, num_train_timesteps + 1)
    weight = np.cos((t / num_train_timesteps) * np.pi * 0.5) ** 2
    return weight

def restore_checkpoint(ckpt_dir, state, device, pretrain=False, *, expected_config=None):
    if not os.path.exists(ckpt_dir):
        os.makedirs(os.path.dirname(ckpt_dir), exist_ok=True)
        logging.warning(f"No checkpoint found at {ckpt_dir}. "
                        f"Returned the same state as input")
        return state
    else:
        print(f"Restoring checkpoint from {ckpt_dir}")
        loaded_state = torch.load(ckpt_dir, map_location=device, weights_only=True)
        if pretrain:
            state['ema'].load_state_dict(loaded_state['ema'], strict=False)
        else:
            # Only training callers opting into resume metadata restore optimizer state.
            if 'resume' in state and loaded_state.get('resume') is not None:
                if expected_config is not None and loaded_state['resume'].get('config') != expected_config:
                    raise ValueError("Modality prior settings changed. Use a new --model_name for a fresh run.")
                state['resume'] = loaded_state['resume']
                state['optimizer'].load_state_dict(loaded_state['optimizer'])
            state['model'].load_state_dict(loaded_state['model'], strict=False)
            if state['ema'] is not None and 'ema' in loaded_state.keys():
                state['ema'].load_state_dict(loaded_state['ema'], strict=False)
            state['step'] = loaded_state['step']
        return state
    
def save_checkpoint(ckpt_dir, state, *, resume=None):
    saved_state = {
        'optimizer': state['optimizer'].state_dict(),
        'model': state['model'].state_dict(),
        'ema': state['ema'].state_dict(),
        'step': state['step'],
        'adapter': state['adapter'].state_dict() if 'adapter' in state.keys() else None
    }
    if resume is not None:
        saved_state['resume'] = resume
    torch.save(saved_state, ckpt_dir)
