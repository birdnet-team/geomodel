"""Loss for encounter-rate targets.

A training row is one cell, week and taxon group with effort ``n`` (observer-days).
Its target for each species of the group is the encounter rate ``k / n``, a number
in [0, 1], not a 0/1 label. Binary cross-entropy against that soft target is the
binomial log-likelihood per observer-day, so ``sigmoid(logit)`` learns the rate
itself. Each row is weighted by ``n / (n + c)``: a row with plenty of effort
counts fully, a row backed by one observer-day little, and a cell with 50,000
checklists does not outweigh a thousand cells with 50. Species of other groups
are masked out (a mammal survey says nothing about birds).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class EncounterLoss:
    c: float = 15.0

    def __call__(self, logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                 effort: torch.Tensor) -> torch.Tensor:
        """Weighted mean over rows of the summed per-species loss.

        Args:
            logits: ``[rows, species]`` network outputs.
            target: ``[rows, species]`` encounter rates.
            mask: ``[rows, species]``, 1 for the species of the row's group.
            effort: ``[rows]`` observer-days behind each row.
        """
        loss = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
        per_row = (loss * mask).sum(1)
        weight = effort / (effort + self.c)
        return (weight * per_row).sum() / weight.sum().clamp_min(1e-8)
