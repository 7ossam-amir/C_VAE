from __future__ import annotations

import json
import os
import random
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, random_split


WEEKDAY_MAP = {"MON": 0, "TUE": 1, "WED": 2, "THU": 3, "FRI": 4, "SAT": 5, "SUN": 6}
MONTH_MAP = {
    "JAN": 0,
    "FEB": 1,
    "MAR": 2,
    "APR": 3,
    "MAY": 4,
    "JUN": 5,
    "JUL": 6,
    "AUG": 7,
    "SEP": 8,
    "OCT": 9,
    "NOV": 10,
    "DEC": 11,
}
LEAP_MAP = {"False": 0, "True": 1}
DECADE_MAP = {str(decade): decade - 180 for decade in range(180, 221)}
INV_WEEKDAY = {value: key for key, value in WEEKDAY_MAP.items()}
INV_MONTH = {value: key for key, value in MONTH_MAP.items()}
INV_LEAP = {value: key for key, value in LEAP_MAP.items()}
INV_DECADE = {value: key for key, value in DECADE_MAP.items()}
CONDITION_DIM = 62
YEAR_MIN = 1800
YEAR_MAX = 2200


@dataclass(frozen=True)
class Config:
    data_path: str = "/kaggle/input/cvae-date-data/data.txt"
    output_dir: str = "/kaggle/working"
    seed: int = 42
    batch_size: int = 512
    epochs: int = 40
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    latent_dim: int = 32
    beta_max: float = 1.0
    beta_warmup_fraction: float = 0.3
    weekday_weight: float = 2.0
    consistency_weight: float = 3.0
    eval_samples: int = 2048
    strict_max_attempts: int = 512


def strip_brackets(token: str) -> str:
    token = token.strip()
    return token[1:-1] if token.startswith("[") and token.endswith("]") else token


def is_leap_year(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def parse_line(line: str):
    weekday, month, leap, decade, value = line.strip().split()
    weekday = strip_brackets(weekday).upper()
    month = strip_brackets(month).upper()
    leap = strip_brackets(leap)
    decade = strip_brackets(decade)
    day, month_number, year = [int(piece) for piece in value.split("-")]
    date(year, month_number, day)
    return (weekday, month, leap, decade), (day - 1, month_number - 1, year - YEAR_MIN)


def encode_condition(condition) -> torch.Tensor:
    weekday, month, leap, decade = condition
    parts = [
        F.one_hot(torch.tensor(WEEKDAY_MAP[weekday]), 7),
        F.one_hot(torch.tensor(MONTH_MAP[month]), 12),
        F.one_hot(torch.tensor(LEAP_MAP[leap]), 2),
        F.one_hot(torch.tensor(DECADE_MAP[decade]), 41),
    ]
    return torch.cat(parts).float()


def condition_to_indices(condition) -> tuple[int, int, int, int]:
    weekday, month, leap, decade = condition
    return WEEKDAY_MAP[weekday], MONTH_MAP[month], LEAP_MAP[leap], DECADE_MAP[decade]


class DateDataset(Dataset):
    def __init__(self, path: str):
        path_obj = find_data_file(path)
        print(json.dumps({"resolved_data_path": str(path_obj)}))
        condition_vectors = []
        condition_indices = []
        date_components = []
        for line in path_obj.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            condition, components = parse_line(line)
            condition_vectors.append(encode_condition(condition))
            condition_indices.append(condition_to_indices(condition))
            date_components.append(torch.tensor(components, dtype=torch.long))

        self.condition_vectors = torch.stack(condition_vectors)
        self.condition_indices = torch.tensor(condition_indices, dtype=torch.long)
        self.date_components = torch.stack(date_components)

    def __len__(self) -> int:
        return self.date_components.size(0)

    def __getitem__(self, idx: int):
        return {
            "conditions": self.condition_vectors[idx],
            "condition_indices": self.condition_indices[idx],
            "dates": self.date_components[idx],
        }


def find_data_file(path: str) -> Path:
    path_obj = Path(path)
    if path_obj.exists():
        return path_obj

    local = Path("data.txt")
    if local.exists():
        return local

    input_root = Path("/kaggle/input")
    if input_root.exists():
        matches = sorted(input_root.rglob("data.txt"))
        if matches:
            return matches[0]

    visible = []
    if input_root.exists():
        visible = [str(item) for item in sorted(input_root.rglob("*"))[:50]]
    raise FileNotFoundError(
        f"Could not find data.txt. Tried {path!r}, local data.txt, and /kaggle/input/**/data.txt. "
        f"First visible /kaggle/input entries: {visible}"
    )


class ConditionalDateVAE(nn.Module):
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(31 + 12 + 401 + CONDITION_DIM, 512),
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
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + CONDITION_DIM, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
        )
        self.day_head = nn.Linear(512, 31)
        self.month_head = nn.Linear(512, 12)
        self.year_head = nn.Linear(512, 401)
        self.weekday_head = nn.Linear(512, 7)

    def date_one_hot(self, dates: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                F.one_hot(dates[:, 0], 31),
                F.one_hot(dates[:, 1], 12),
                F.one_hot(dates[:, 2], 401),
            ],
            dim=-1,
        ).float()

    def encode(self, dates: torch.Tensor, conditions: torch.Tensor):
        hidden = self.encoder(torch.cat([self.date_one_hot(dates), conditions.float()], dim=-1))
        return self.mu(hidden), self.logvar(hidden)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z: torch.Tensor, conditions: torch.Tensor, return_weekday: bool = False):
        if conditions.dim() == 1:
            conditions = conditions.unsqueeze(0)
        if conditions.size(0) == 1 and z.size(0) > 1:
            conditions = conditions.expand(z.size(0), -1)
        hidden = self.decoder(torch.cat([z, conditions.float()], dim=-1))
        day_logits = self.day_head(hidden)
        month_logits = self.month_head(hidden)
        year_logits = self.year_head(hidden)
        if return_weekday:
            return day_logits, month_logits, year_logits, self.weekday_head(hidden)
        return day_logits, month_logits, year_logits

    def forward(self, dates: torch.Tensor, conditions: torch.Tensor):
        mu, logvar = self.encode(dates, conditions)
        z = self.reparameterize(mu, logvar)
        return (*self.decode(z, conditions, return_weekday=True), mu, logvar)


def loss_fn(outputs, targets: torch.Tensor, weekday_targets: torch.Tensor, beta: float, config: Config):
    day_logits, month_logits, year_logits, weekday_logits, mu, logvar = outputs
    day_loss = F.cross_entropy(day_logits, targets[:, 0])
    month_loss = F.cross_entropy(month_logits, targets[:, 1])
    year_loss = F.cross_entropy(year_logits, targets[:, 2])
    weekday_loss = F.cross_entropy(weekday_logits, weekday_targets)
    weekday_accuracy = (weekday_logits.argmax(dim=-1) == weekday_targets).float().mean()
    consistency_loss = weekday_consistency_loss(day_logits, month_logits, year_logits, weekday_targets)
    recon = day_loss + month_loss + year_loss
    kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
    loss = recon + config.weekday_weight * weekday_loss + config.consistency_weight * consistency_loss + beta * kl
    return loss, recon, kl, weekday_loss, weekday_accuracy, consistency_loss


def weekday_consistency_loss(
    day_logits: torch.Tensor,
    month_logits: torch.Tensor,
    year_logits: torch.Tensor,
    weekday_targets: torch.Tensor,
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

    table = weekday_index_table(day_logits.device)
    weekdays = table[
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


_WEEKDAY_INDEX_TABLE_CPU = None


def weekday_index_table(device: torch.device) -> torch.Tensor:
    global _WEEKDAY_INDEX_TABLE_CPU
    if _WEEKDAY_INDEX_TABLE_CPU is None:
        table = torch.full((31, 12, 401), -1, dtype=torch.long)
        for day_class in range(31):
            day = day_class + 1
            for month_class in range(12):
                month = month_class + 1
                for year_class in range(401):
                    year = YEAR_MIN + year_class
                    try:
                        table[day_class, month_class, year_class] = date(year, month, day).weekday()
                    except ValueError:
                        continue
        _WEEKDAY_INDEX_TABLE_CPU = table
    return _WEEKDAY_INDEX_TABLE_CPU.to(device)


def valid_date(day: int, month: int, year: int) -> bool:
    try:
        date(year, month, day)
    except ValueError:
        return False
    return YEAR_MIN <= year <= YEAR_MAX


def decode_condition_indices(indices):
    return INV_WEEKDAY[int(indices[0])], INV_MONTH[int(indices[1])], INV_LEAP[int(indices[2])], INV_DECADE[int(indices[3])]


def condition_passes(day: int, month: int, year: int, condition) -> dict[str, bool]:
    if not valid_date(day, month, year):
        return {"valid_date": False, "weekday": False, "month": False, "leap": False, "decade": False, "all": False}
    weekday, expected_month, leap, decade = condition
    checks = {
        "valid_date": True,
        "weekday": date(year, month, day).weekday() == WEEKDAY_MAP[weekday],
        "month": month == MONTH_MAP[expected_month] + 1,
        "leap": is_leap_year(year) == (leap == "True"),
        "decade": year // 10 == int(decade),
    }
    checks["all"] = all(checks.values())
    return checks


def evaluate_raw_generation(model: ConditionalDateVAE, batch, device: torch.device) -> dict[str, float]:
    model.eval()
    count = min(batch["conditions"].size(0), Config.eval_samples)
    conditions = batch["conditions"][:count].to(device)
    condition_indices = batch["condition_indices"][:count]
    with torch.no_grad():
        z = torch.randn(count, model.latent_dim, device=device)
        day_logits, month_logits, year_logits = model.decode(z, conditions)
        components = torch.stack(
            [
                torch.argmax(day_logits, dim=-1),
                torch.argmax(month_logits, dim=-1),
                torch.argmax(year_logits, dim=-1),
            ],
            dim=-1,
        ).cpu()

    totals = Counter()
    unique = set()
    for component_row, condition_row in zip(components, condition_indices):
        day = int(component_row[0]) + 1
        month = int(component_row[1]) + 1
        year = int(component_row[2]) + YEAR_MIN
        unique.add((day, month, year))
        checks = condition_passes(day, month, year, decode_condition_indices(condition_row.tolist()))
        for key, passed in checks.items():
            totals[key] += int(passed)

    return {
        "raw_valid_date_rate": totals["valid_date"] / count,
        "raw_weekday_pass_rate": totals["weekday"] / count,
        "raw_month_pass_rate": totals["month"] / count,
        "raw_leap_pass_rate": totals["leap"] / count,
        "raw_decade_pass_rate": totals["decade"] / count,
        "raw_all_pass_rate": totals["all"] / count,
        "raw_unique_dates": float(len(unique)),
    }


def deterministic_fallback(condition):
    weekday, expected_month, leap, decade = condition
    month = MONTH_MAP[expected_month] + 1
    for year in range(int(decade) * 10, min(int(decade) * 10 + 9, YEAR_MAX) + 1):
        if is_leap_year(year) != (leap == "True"):
            continue
        for day in range(1, 32):
            if condition_passes(day, month, year, condition)["all"]:
                return f"{day}-{month}-{year}"
    raise ValueError(f"No fallback date for {condition}")


def strict_sample(model: ConditionalDateVAE, condition, device: torch.device, max_attempts: int) -> tuple[str, bool]:
    model.eval()
    condition_vector = encode_condition(condition).to(device)
    with torch.no_grad():
        for _ in range(max_attempts):
            z = torch.randn(1, model.latent_dim, device=device)
            day_logits, month_logits, year_logits = model.decode(z, condition_vector)
            day = int(torch.argmax(day_logits, dim=-1).item()) + 1
            month = int(torch.argmax(month_logits, dim=-1).item()) + 1
            year = int(torch.argmax(year_logits, dim=-1).item()) + YEAR_MIN
            if condition_passes(day, month, year, condition)["all"]:
                return f"{day}-{month}-{year}", False
    return deterministic_fallback(condition), True


def beta_for_epoch(epoch: int, config: Config) -> float:
    warmup = max(1, int(config.epochs * config.beta_warmup_fraction))
    return min(config.beta_max, config.beta_max * epoch / warmup)


def choose_device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")

    try:
        test = torch.tensor([1.0], device="cuda")
        _ = test * 2
        torch.cuda.synchronize()
        return torch.device("cuda")
    except Exception as exc:
        print(json.dumps({"cuda_unusable": str(exc), "fallback_device": "cpu"}))
        return torch.device("cpu")


def cuda_device_info() -> dict:
    if not torch.cuda.is_available():
        return {"cuda_available": False, "cuda_device_count": 0, "cuda_device_names": []}
    return {
        "cuda_available": True,
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_device_names": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
    }


def unwrap_model(model: nn.Module) -> ConditionalDateVAE:
    return model.module if isinstance(model, nn.DataParallel) else model


def main() -> None:
    config = Config(
        epochs=int(os.environ.get("EPOCHS", Config.epochs)),
        batch_size=int(os.environ.get("BATCH_SIZE", Config.batch_size)),
        latent_dim=int(os.environ.get("LATENT_DIM", Config.latent_dim)),
        weekday_weight=float(os.environ.get("WEEKDAY_WEIGHT", Config.weekday_weight)),
        consistency_weight=float(os.environ.get("CONSISTENCY_WEIGHT", Config.consistency_weight)),
    )
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    device = choose_device()
    print(json.dumps({"device": str(device), **cuda_device_info(), "config": config.__dict__}))

    dataset = DateDataset(config.data_path)
    train_size = int(len(dataset) * 0.9)
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(config.seed),
    )
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    base_model = ConditionalDateVAE(config.latent_dim).to(device)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(base_model)
        print(json.dumps({"data_parallel": True, "device_count": torch.cuda.device_count()}))
    else:
        model = base_model
        print(json.dumps({"data_parallel": False, "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0}))
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(config.epochs, 1))
    history = []

    for epoch in range(1, config.epochs + 1):
        beta = beta_for_epoch(epoch, config)
        model.train()
        total_loss = total_recon = total_kl = batches = 0
        total_weekday_loss = total_weekday_accuracy = total_consistency_loss = 0
        for batch in train_loader:
            conditions = batch["conditions"].to(device)
            condition_indices = batch["condition_indices"].to(device)
            dates = batch["dates"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, recon, kl, weekday_loss, weekday_accuracy, consistency_loss = loss_fn(
                model(dates, conditions),
                dates,
                condition_indices[:, 0],
                beta,
                config,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu())
            total_recon += float(recon.detach().cpu())
            total_kl += float(kl.detach().cpu())
            total_weekday_loss += float(weekday_loss.detach().cpu())
            total_weekday_accuracy += float(weekday_accuracy.detach().cpu())
            total_consistency_loss += float(consistency_loss.detach().cpu())
            batches += 1

        scheduler.step()
        val_batch = next(iter(val_loader))
        inference_model = unwrap_model(model)
        raw_metrics = evaluate_raw_generation(inference_model, val_batch, device)
        sample_conditions = [decode_condition_indices(row.tolist()) for row in val_batch["condition_indices"][:128]]
        strict_results = [strict_sample(inference_model, condition, device, config.strict_max_attempts) for condition in sample_conditions]
        fallback_rate = sum(1 for _, used_fallback in strict_results if used_fallback) / max(len(strict_results), 1)
        epoch_metrics = {
            "epoch": epoch,
            "loss": total_loss / max(batches, 1),
            "reconstruction_loss": total_recon / max(batches, 1),
            "kl_loss": total_kl / max(batches, 1),
            "weekday_loss": total_weekday_loss / max(batches, 1),
            "weekday_accuracy": total_weekday_accuracy / max(batches, 1),
            "weekday_consistency_loss": total_consistency_loss / max(batches, 1),
            "beta": beta,
            "learning_rate": scheduler.get_last_lr()[0],
            **raw_metrics,
            "strict_all_pass_rate": 1.0,
            "strict_fallback_rate": fallback_rate,
        }
        history.append(epoch_metrics)
        print(json.dumps(epoch_metrics, sort_keys=True))

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": unwrap_model(model).state_dict(),
            "config": config.__dict__,
            "metrics": history,
        },
        output_dir / "cvae_date_generator.pt",
    )
    (output_dir / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    sample_payload = []
    inference_model = unwrap_model(model)
    for condition in [("THU", "NOV", "False", "217"), ("WED", "JAN", "False", "180")]:
        generated, used_fallback = strict_sample(inference_model, condition, device, config.strict_max_attempts)
        sample_payload.append({"condition": condition, "date": generated, "used_fallback": used_fallback})
    (output_dir / "sample_generations.json").write_text(json.dumps(sample_payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
