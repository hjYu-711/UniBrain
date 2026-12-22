"""Training-only regularization of spatial VAE posterior means."""

import torch
from torch import nn


def diagonal_kl(mean_q, logvar_q, mean_p, logvar_p):
    """KL(Q || P) per latent coordinate, averaged over channels and voxels."""
    delta = logvar_q - logvar_p
    return 0.5 * (torch.expm1(delta) - delta
                  + (mean_q - mean_p).square() * torch.exp(-logvar_p)).mean()


def moments(values):
    # Reduce over subjects only. No sampling noise or posterior variances enter.
    var, mean = torch.var_mean(values, dim=0, unbiased=False)
    return mean, var.clamp_min(1e-6).log()


class ModalityPrior(nn.Module):
    """One FIFO, one frozen empirical reference, and one learnable Gaussian."""

    def __init__(self, shape, capacity):
        super().__init__()
        if capacity < 2:
            raise ValueError("A reference requires at least two historical means")
        self.mean = nn.Parameter(torch.zeros(shape))
        self.logvar = nn.Parameter(torch.zeros(shape))
        self.register_buffer("reference_mean", torch.zeros(shape))
        self.register_buffer("reference_logvar", torch.zeros(shape))
        self.register_buffer("initialized", torch.tensor(False))
        self.register_buffer("bank", torch.zeros(capacity, *shape))
        self.register_buffer("seen", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def enqueue(self, current):
        capacity = self.bank.shape[0]
        # Keep the last capacity entries even for batches larger than the FIFO.
        n = min(current.shape[0], capacity)
        if not n:
            return
        self.seen.add_(current.shape[0])
        slots = (torch.arange(n, device=self.bank.device) + self.seen - n) % capacity
        self.bank.index_copy_(0, slots, current[-n:].detach().to(self.bank.dtype))

    def forward(self, current):
        history = self.bank[:int(self.seen)].detach()
        if len(history) < 2:
            return None
        if not self.initialized:
            # Fit once, before this modality's first post-warm-up update.
            with torch.no_grad():
                mean, logvar = moments(history)
                self.reference_mean.copy_(mean)
                self.reference_logvar.copy_(logvar)
                self.mean.copy_(mean)
                self.logvar.copy_(logvar)
                self.initialized.fill_(True)
        mean, logvar = moments(torch.cat((history, current.float()), dim=0))
        logvar_p = self.logvar.clamp(-20, 20)
        match = diagonal_kl(mean, logvar, self.mean, logvar_p)
        anchor = diagonal_kl(self.mean, logvar_p, self.reference_mean, self.reference_logvar)
        return match, anchor


class ModalityPriors(nn.Module):
    """Compute both KLs only for present modalities with enough past examples."""

    def __init__(self, modalities, shape, capacity, warmup_epochs):
        super().__init__()
        if warmup_epochs < 0:
            raise ValueError("prior_warmup_epochs must be nonnegative")
        self.warmup_epochs = warmup_epochs
        self.priors = nn.ModuleList(ModalityPrior(shape, capacity) for _ in modalities)

    def _groups(self, mu, ids):
        if mu.shape[1:] != self.priors[0].mean.shape or ids.numel() != len(mu):
            raise ValueError("Expected one modality ID per complete latent mean map")
        groups = {}
        for position, index in enumerate(ids.reshape(-1).tolist()):
            if not 0 <= index < len(self.priors):
                raise ValueError(f"Invalid modality index {index}")
            groups.setdefault(index, []).append(position)
        for index, positions in groups.items():
            yield self.priors[index], mu[positions]

    def forward(self, mu, ids, epoch):
        losses = []
        if epoch >= self.warmup_epochs:
            for prior, current in self._groups(mu, ids):
                pair = prior(current)
                if pair is not None:
                    losses.append(torch.stack(pair))
        if not losses:
            return mu.new_zeros(()), mu.new_zeros(())
        return torch.stack(losses).mean(dim=0).unbind()

    @torch.no_grad()
    def enqueue(self, mu, ids):
        """Call once after the generator update, including during warm-up."""
        for prior, current in self._groups(mu.detach(), ids):
            prior.enqueue(current)
