"""CrossQ whose hidden weights keep unit length.

Plain CrossQ never learned to lap here: batch normalisation hides growing weights from the loss, so they
grew without limit and over half of the driver's units went dead. Dividing each unit's weights by their
length (as in "Scaling Off-Policy RL with Batch and Weight Normalization", 2025) stops that.
"""
from __future__ import annotations

import torch
from sb3_contrib import CrossQ
from sb3_contrib.common.torch_layers import BatchRenorm


def normalised_pairs(net: torch.nn.Module) -> list[tuple[torch.nn.Linear, BatchRenorm]]:
    """Every linear layer with the normalisation that follows it. Output layers have none and stay free."""
    pairs = []
    for stack in net.modules():
        if not isinstance(stack, torch.nn.Sequential):
            continue
        layers = list(stack)
        for k, layer in enumerate(layers):
            after = next((m for m in layers[k + 1:] if isinstance(m, (torch.nn.Linear, BatchRenorm))), None)
            if isinstance(layer, torch.nn.Linear) and isinstance(after, BatchRenorm):
                pairs.append((layer, after))
    return pairs


@torch.no_grad()
def normalise(pairs) -> None:
    """Scale each unit to length 1, and its running statistics with it, so the network computes the same."""
    for linear, norm in pairs:
        length = torch.sqrt((linear.weight**2).sum(dim=1) + linear.bias**2).clamp_min(1e-8)
        linear.weight /= length[:, None]
        linear.bias /= length
        norm.ra_mean /= length
        norm.ra_var /= length**2


class NormalisedCrossQ(CrossQ):
    def _setup_model(self) -> None:
        super()._setup_model()
        for net in (self.actor, self.critic):
            pairs = normalised_pairs(net)
            normalise(pairs)
            net.optimizer.register_step_post_hook(lambda *_, pairs=pairs: normalise(pairs))
