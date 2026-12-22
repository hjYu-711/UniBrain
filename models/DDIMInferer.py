# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import math
from collections.abc import Callable

from numpy import dtype
from regex import T
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

def _as_batch_tensor(v: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(v):
        raise TypeError(type(v))
    return v.view(1) if v.ndim == 0 else v

def _match_ndim_for_cat(vs: torch.Tensor, vt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    vs = _as_batch_tensor(vs)
    vt = _as_batch_tensor(vt)
    if vs.ndim == vt.ndim:
        return vs, vt

    # common case: [B] vs [B,1]
    if (vs.ndim == 1) and (vt.ndim == 2) and (vt.shape[1] == 1):
        return vs.unsqueeze(1), vt
    if (vt.ndim == 1) and (vs.ndim == 2) and (vs.shape[1] == 1):
        return vs, vt.unsqueeze(1)

    # generic: unsqueeze last dim until match
    while vs.ndim < vt.ndim:
        vs = vs.unsqueeze(-1)
    while vt.ndim < vs.ndim:
        vt = vt.unsqueeze(-1)
    return vs, vt

def _cat_ctx_value(vs, vt):
    if torch.is_tensor(vs) and torch.is_tensor(vt):
        vs, vt = _match_ndim_for_cat(vs, vt)
        return torch.cat([vs, vt], dim=0)
    return [vs, vt]

def _pair_ctx(src: dict, tgt: dict) -> dict:
    # expects identical keys
    return {k: _cat_ctx_value(src[k], tgt[k]) for k in src.keys()}

def _cfg_repeat_dict(d: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """
    Repeat all tensor values in a context/context_mask dict along batch dim (dim=0) by factor 2.
    Used for CFG where we run (uncond, cond) in a single forward with batch=2B.
    """
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            out[k] = v.repeat(2, *([1] * (v.ndim - 1)))
        else:
            out[k] = v
    return out


def _cfg_cond_mask_from(Batchsize: torch.Tensor) -> torch.Tensor:
    """
    Build cond_mask for CFG: [0...0, 1...1] with shape [2B] or [2B,1] depending on base_mask.
    base_mask can be [B] or [B,1].
    """
    return torch.cat([torch.zeros(Batchsize), torch.ones(Batchsize)], dim=0)

class DDIMInferer():
    """
    DiffusionInferer takes a trained diffusion model and a scheduler and can be used to perform a signal forward pass
    for a training iteration, and sample from the model.

    Args:
        scheduler: diffusion scheduler.
    """

    def __init__(self, opt, scheduler: nn.Module) -> None:
        self.scheduler = scheduler
        self.opt = opt

    def __call__(
        self,
        input: torch.Tensor,
        ref: torch.Tensor,
        diffusion_model: Callable[..., torch.Tensor],
        noise: torch.Tensor,
        timesteps: torch.Tensor,
        context: dict[str, torch.Tensor],
        context_mask: dict[str, torch.Tensor],
        cond_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Implements the forward pass for a supervised training iteration.

        Args:
            inputs: Input image to which noise is added.
            diffusion_model: diffusion model.
            noise: random noise, of the same shape as the input.
            timesteps: random timesteps.
            context: Conditioning for network input.
        """

        noisy_image = self.scheduler.add_noise(original_sample=input, noise=noise, timesteps=timesteps)
        prediction = diffusion_model(x=noisy_image, ref=ref, timesteps=timesteps, context=context, context_mask=context_mask, cond_mask=cond_mask)

        return prediction, noisy_image
    

    @torch.no_grad()
    def sample(
        self,
        inputs: torch.Tensor,
        ref: torch.Tensor,
        diffusion_model: Callable[..., torch.Tensor],
        context: dict[str, torch.Tensor],
        context_mask: dict[str, torch.Tensor],
        scheduler: Callable[..., torch.Tensor] | None = None,
        save_intermediates: bool | None = False,
        intermediate_steps: int | None = 100,
        verbose: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Args:
            input_noise: random noise, of the same shape as the desired sample.
            diffusion_model: model to sample from.
            scheduler: diffusion scheduler. If none provided will use the class attribute scheduler
            save_intermediates: whether to return intermediates along the sampling change
            intermediate_steps: if save_intermediates is True, saves every n steps
            conditioning: Conditioning for network input.
            verbose: if true, prints the progression bar of the sampling process.
        """

        if not scheduler:
            scheduler = self.scheduler
        # stack follow column
        noisy_image = torch.randn_like(inputs)

        if verbose:
            progress_bar = tqdm(scheduler.timesteps)
        else:
            progress_bar = iter(scheduler.timesteps)
        intermediates = []

        B = inputs.shape[0]
        cond_mask = torch.ones(B, device=inputs.device)  # for non-CFG sampling, cond_mask is all 1s since we always condition on context

        for t in progress_bar:
            timesteps = torch.Tensor((t, )).long().to(self.opt.device)
            timesteps = timesteps.repeat(noisy_image.shape[0])
            # 1. predict noise model_output
            model_output = diffusion_model(
                noisy_image, ref, timesteps=timesteps, context=context, context_mask=context_mask, cond_mask=cond_mask
            )

            # 2. compute previous image: x_t -> x_t-1
            noisy_image, _ = scheduler.ddim_step(model_output=model_output, timestep=t, sample=noisy_image)
            if save_intermediates and t % intermediate_steps == 0:
                intermediates.append(noisy_image)
                             
        if save_intermediates:
            return noisy_image, intermediates
        else:
            return noisy_image

    @torch.no_grad()
    def CFG_sample(
        self,
        inputs: torch.Tensor,
        ref: torch.Tensor,
        guidance_scale: torch.Tensor,
        diffusion_model: Callable[..., torch.Tensor],
        context: dict[str, torch.Tensor],
        context_mask: dict[str, torch.Tensor],
        scheduler: Callable[..., torch.Tensor] | None = None,
        save_intermediates: bool | None = False,
        intermediate_steps: int | None = 100,
        verbose: bool = True,
        eta: float = 0.0,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """
        classifier free generation
        Args:
            input_noise: random noise, of the same shape as the desired sample.
            diffusion_model: model to sample from.
            scheduler: diffusion scheduler. If none provided will use the class attribute scheduler
            save_intermediates: whether to return intermediates along the sampling change
            intermediate_steps: if save_intermediates is True, saves every n steps
            conditioning: Conditioning for network input.
            verbose: if true, prints the progression bar of the sampling process.
        """

        if not scheduler:
            scheduler = self.scheduler
        # stack follow column
        noisy_image = torch.randn_like(inputs)
        guidance_scale = 7.5 if guidance_scale is None else guidance_scale

        if verbose:
            progress_bar = tqdm(scheduler.timesteps)
        else:
            progress_bar = iter(scheduler.timesteps)

        intermediates = []
        # CFG requires context/context_mask to be 2B when input is 2B
        context_cfg = _cfg_repeat_dict(context)
        context_mask_cfg = _cfg_repeat_dict(context_mask)

        ref_input = torch.cat([ref, ref], dim=0)

        B = inputs.shape[0]
        cond_mask = _cfg_cond_mask_from(B).to(inputs.device)  # for CFG sampling, cond_mask is [0...0, 1...1] to indicate which samples are uncond vs cond
        for t in progress_bar:
            noisy_input = torch.cat([noisy_image, noisy_image], dim=0)
            
            timesteps = torch.Tensor((t, )).to(self.opt.device)
            timesteps = timesteps.repeat(noisy_input.shape[0])
            # 1. predict noise model_output
            model_output = diffusion_model(
                noisy_input,
                ref_input,
                timesteps=timesteps,
                context=context_cfg,
                context_mask=context_mask_cfg,
                cond_mask=cond_mask,
            )
            pred_uncond, pred_text = model_output.chunk(2, dim=0)
            pred = pred_uncond + guidance_scale * (pred_text - pred_uncond)
            # 2. compute previous image: x_t -> x_t-1
            noisy_image, _ = scheduler.ddim_step(model_output=pred, timestep=t, sample=noisy_image, eta=eta)
            if save_intermediates and t % intermediate_steps == 0:
                intermediates.append(noisy_image)

        if verbose:
            progress_bar.close()    

        if save_intermediates:
            return noisy_image, intermediates
        else:
            return noisy_image