from __future__ import annotations

from datetime import date
from functools import lru_cache

import torch
from torch import nn
import torch.nn.functional as F

from .tokenizer import CONDITION_DIM, DATE_COMPONENT_DIMS, YEAR_MIN


class ConditionalDateVAE(nn.Module):
    def __init__(
        self,
        *,
        latent_dim: int = 32,
        condition_dim: int = CONDITION_DIM,
        date_component_dims: tuple[int, int, int] = DATE_COMPONENT_DIMS,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        self.date_component_dims = date_component_dims
        date_dim = sum(date_component_dims)

        self.encoder_body = nn.Sequential(
            nn.Linear(date_dim + condition_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.mu = nn.Linear(128, latent_dim)
        self.logvar = nn.Linear(128, latent_dim)

        self.decoder_body = nn.Sequential(
            nn.Linear(latent_dim + condition_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
        )
        self.day_head = nn.Linear(512, date_component_dims[0])
        self.month_head = nn.Linear(512, date_component_dims[1])
        self.year_head = nn.Linear(512, date_component_dims[2])
        self.weekday_head = nn.Linear(512, 7)

    def encode(self, date_components: torch.Tensor, conditions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        date_one_hot = self._date_components_to_one_hot(date_components)
        hidden = self.encoder_body(torch.cat([date_one_hot, conditions.float()], dim=-1))
        return self.mu(hidden), self.logvar(hidden)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(
        self,
        z: torch.Tensor,
        conditions: torch.Tensor,
        *,
        return_weekday: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if conditions.dim() == 1:
            conditions = conditions.unsqueeze(0)
        if conditions.size(0) == 1 and z.size(0) > 1:
            conditions = conditions.expand(z.size(0), -1)

        hidden = self.decoder_body(torch.cat([z, conditions.float()], dim=-1))
        day_logits = self.day_head(hidden)
        month_logits = self.month_head(hidden)
        year_logits = self.year_head(hidden)
        if return_weekday:
            return day_logits, month_logits, year_logits, self.weekday_head(hidden)
        return day_logits, month_logits, year_logits

    def forward(
        self,
        date_components: torch.Tensor,
        conditions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(date_components, conditions)
        z = self.reparameterize(mu, logvar)
        day_logits, month_logits, year_logits, weekday_logits = self.decode(z, conditions, return_weekday=True)
        return day_logits, month_logits, year_logits, weekday_logits, mu, logvar

    def _date_components_to_one_hot(self, date_components: torch.Tensor) -> torch.Tensor:
        day = F.one_hot(date_components[:, 0], self.date_component_dims[0])
        month = F.one_hot(date_components[:, 1], self.date_component_dims[1])
        year = F.one_hot(date_components[:, 2], self.date_component_dims[2])
        return torch.cat([day, month, year], dim=-1).float()


def cvae_loss(
    day_logits: torch.Tensor,
    month_logits: torch.Tensor,
    year_logits: torch.Tensor,
    targets: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
    *,
    weekday_logits: torch.Tensor | None = None,
    weekday_targets: torch.Tensor | None = None,
    weekday_weight: float = 0.0,
    consistency_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    day_loss = F.cross_entropy(day_logits, targets[:, 0])
    month_loss = F.cross_entropy(month_logits, targets[:, 1])
    year_loss = F.cross_entropy(year_logits, targets[:, 2])
    reconstruction = day_loss + month_loss + year_loss
    kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
    weekday_loss = torch.zeros((), device=targets.device)
    weekday_accuracy = torch.zeros((), device=targets.device)
    if weekday_logits is not None and weekday_targets is not None and weekday_weight > 0:
        weekday_loss = F.cross_entropy(weekday_logits, weekday_targets)
        weekday_accuracy = (weekday_logits.argmax(dim=-1) == weekday_targets).float().mean()

    consistency_loss = torch.zeros((), device=targets.device)
    if weekday_targets is not None and consistency_weight > 0:
        consistency_loss = weekday_consistency_loss(day_logits, month_logits, year_logits, weekday_targets)

    loss = reconstruction + weekday_weight * weekday_loss + consistency_weight * consistency_loss + beta * kl
    metrics = {
        "loss": float(loss.detach().cpu()),
        "reconstruction_loss": float(reconstruction.detach().cpu()),
        "day_loss": float(day_loss.detach().cpu()),
        "month_loss": float(month_loss.detach().cpu()),
        "year_loss": float(year_loss.detach().cpu()),
        "weekday_loss": float(weekday_loss.detach().cpu()),
        "weekday_accuracy": float(weekday_accuracy.detach().cpu()),
        "weekday_consistency_loss": float(consistency_loss.detach().cpu()),
        "kl_loss": float(kl.detach().cpu()),
        "beta": float(beta),
    }
    return loss, metrics


def weekday_consistency_loss(
    day_logits: torch.Tensor,
    month_logits: torch.Tensor,
    year_logits: torch.Tensor,
    weekday_targets: torch.Tensor,
    *,
    topk_day: int = 7,
    topk_month: int = 3,
    topk_year: int = 20,
) -> torch.Tensor:
    day_probs = F.softmax(day_logits, dim=-1)
    month_probs = F.softmax(month_logits, dim=-1)
    year_probs = F.softmax(year_logits, dim=-1)

    day_values, day_indices = torch.topk(day_probs, min(topk_day, day_probs.size(-1)), dim=-1)
    month_values, month_indices = torch.topk(month_probs, min(topk_month, month_probs.size(-1)), dim=-1)
    year_values, year_indices = torch.topk(year_probs, min(topk_year, year_probs.size(-1)), dim=-1)

    weekday_table = get_weekday_index_table(day_logits.device)
    weekdays = weekday_table[
        day_indices[:, :, None, None],
        month_indices[:, None, :, None],
        year_indices[:, None, None, :],
    ]

    masses = day_values[:, :, None, None] * month_values[:, None, :, None] * year_values[:, None, None, :]
    valid = weekdays >= 0
    weekdays = weekdays.clamp_min(0)
    masses = masses * valid.float()

    batch_size = day_logits.size(0)
    weekday_probs = torch.zeros(batch_size, 7, device=day_logits.device)
    weekday_probs.scatter_add_(1, weekdays.reshape(batch_size, -1), masses.reshape(batch_size, -1))
    weekday_probs = weekday_probs / weekday_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return F.nll_loss(torch.log(weekday_probs.clamp_min(1e-8)), weekday_targets)


def get_weekday_index_table(device: torch.device) -> torch.Tensor:
    return _weekday_index_table_cpu().to(device)


@lru_cache(maxsize=1)
def _weekday_index_table_cpu() -> torch.Tensor:
    table = torch.full(DATE_COMPONENT_DIMS, -1, dtype=torch.long)
    for day_class in range(DATE_COMPONENT_DIMS[0]):
        day = day_class + 1
        for month_class in range(DATE_COMPONENT_DIMS[1]):
            month = month_class + 1
            for year_class in range(DATE_COMPONENT_DIMS[2]):
                year = YEAR_MIN + year_class
                try:
                    table[day_class, month_class, year_class] = date(year, month, day).weekday()
                except ValueError:
                    continue
    return table
