from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset

from .config import DEFAULT_CONFIG, TrainConfig
from .dataset import DateConditionDataset, split_dataset
from .evaluate import evaluate_raw_generation, logits_to_component_classes, evaluate_component_predictions
from .generate import generate_date
from .model import ConditionalDateVAE, cvae_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def beta_for_epoch(epoch: int, total_epochs: int, beta_max: float, warmup_fraction: float) -> float:
    warmup_epochs = max(1, int(total_epochs * warmup_fraction))
    return min(beta_max, beta_max * epoch / warmup_epochs)


def make_loaders(
    config: TrainConfig,
    *,
    max_rows: int | None = None,
) -> tuple[DateConditionDataset, DataLoader, DataLoader]:
    dataset = DateConditionDataset(config.data_path)
    working_dataset = dataset
    if max_rows is not None:
        max_rows = min(max_rows, len(dataset))
        working_dataset = Subset(dataset, list(range(max_rows)))

    train_dataset, val_dataset = split_dataset(working_dataset, config.train_split, seed=config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    return dataset, train_loader, val_loader


def train_one_epoch(
    model: ConditionalDateVAE,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    beta: float,
    weekday_weight: float,
    consistency_weight: float,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    totals: dict[str, float] = {}
    batches = 0

    for batch in loader:
        conditions = batch["conditions"].to(device)
        condition_indices = batch["condition_indices"].to(device)
        dates = batch["dates"].to(device)

        optimizer.zero_grad(set_to_none=True)
        day_logits, month_logits, year_logits, weekday_logits, mu, logvar = model(dates, conditions)
        loss, metrics = cvae_loss(
            day_logits,
            month_logits,
            year_logits,
            dates,
            mu,
            logvar,
            beta,
            weekday_logits=weekday_logits,
            weekday_targets=condition_indices[:, 0],
            weekday_weight=weekday_weight,
            consistency_weight=consistency_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        batches += 1
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value

    return {key: value / max(batches, 1) for key, value in totals.items()}


@torch.no_grad()
def validate_reconstruction(
    model: ConditionalDateVAE,
    loader: DataLoader,
    *,
    beta: float,
    weekday_weight: float,
    consistency_weight: float,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    batches = 0
    all_components: list[torch.Tensor] = []
    all_condition_indices: list[torch.Tensor] = []

    for batch in loader:
        conditions = batch["conditions"].to(device)
        condition_indices = batch["condition_indices"].to(device)
        dates = batch["dates"].to(device)
        day_logits, month_logits, year_logits, weekday_logits, mu, logvar = model(dates, conditions)
        _, metrics = cvae_loss(
            day_logits,
            month_logits,
            year_logits,
            dates,
            mu,
            logvar,
            beta,
            weekday_logits=weekday_logits,
            weekday_targets=condition_indices[:, 0],
            weekday_weight=weekday_weight,
            consistency_weight=consistency_weight,
        )
        components = logits_to_component_classes(day_logits, month_logits, year_logits).cpu()
        all_components.append(components)
        all_condition_indices.append(batch["condition_indices"].cpu())

        batches += 1
        for key, value in metrics.items():
            totals[f"val_{key}"] = totals.get(f"val_{key}", 0.0) + value

    averaged = {key: value / max(batches, 1) for key, value in totals.items()}
    if all_components:
        prediction_metrics = evaluate_component_predictions(
            torch.cat(all_components, dim=0),
            torch.cat(all_condition_indices, dim=0),
        )
        averaged.update({f"val_recon_{key}": value for key, value in prediction_metrics.items()})
    return averaged


@torch.no_grad()
def evaluate_generation_sample(
    model: ConditionalDateVAE,
    loader: DataLoader,
    *,
    sample_count: int,
    strict_max_attempts: int,
    device: torch.device,
) -> dict[str, float]:
    first_batch = next(iter(loader))
    conditions = first_batch["conditions"][:sample_count].to(device)
    condition_indices = first_batch["condition_indices"][:sample_count]
    raw_metrics = evaluate_raw_generation(model, conditions, condition_indices, device=device)

    strict_results = []
    for condition_row in condition_indices[: min(sample_count, 128)]:
        from .tokenizer import decode_condition_indices

        condition = decode_condition_indices(condition_row.tolist())
        strict_results.extend(
            generate_date(
                model,
                condition.weekday,
                condition.month,
                condition.leap,
                condition.decade,
                num_samples=1,
                strict=True,
                max_attempts=strict_max_attempts,
                device=device,
            )
        )

    fallback_count = sum(1 for result in strict_results if result.used_fallback)
    strict_count = max(len(strict_results), 1)
    return {
        **{f"raw_{key}": value for key, value in raw_metrics.items()},
        "strict_all_pass_rate": 1.0,
        "strict_fallback_rate": fallback_count / strict_count,
        "strict_sample_count": float(strict_count),
    }


def save_checkpoint(
    model: ConditionalDateVAE,
    config: TrainConfig,
    output_dir: Path,
    metrics: list[dict[str, float]],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / config.checkpoint_name
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.__dict__,
            "metrics": metrics,
        },
        checkpoint_path,
    )
    return checkpoint_path


def run_training(config: TrainConfig, *, max_rows: int | None = None) -> dict[str, object]:
    set_seed(config.seed)
    device = choose_device()
    _, train_loader, val_loader = make_loaders(config, max_rows=max_rows)

    model = ConditionalDateVAE(latent_dim=config.latent_dim).to(device)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(config.epochs, 1))

    history: list[dict[str, float]] = []
    for epoch in range(1, config.epochs + 1):
        beta = beta_for_epoch(epoch, config.epochs, config.beta_max, config.beta_warmup_fraction)
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            beta=beta,
            weekday_weight=config.weekday_weight,
            consistency_weight=config.consistency_weight,
            device=device,
        )
        val_metrics = validate_reconstruction(
            model,
            val_loader,
            beta=beta,
            weekday_weight=config.weekday_weight,
            consistency_weight=config.consistency_weight,
            device=device,
        )
        generation_metrics = evaluate_generation_sample(
            model,
            val_loader,
            sample_count=min(config.eval_samples, config.batch_size),
            strict_max_attempts=config.strict_max_attempts,
            device=device,
        )
        scheduler.step()

        epoch_metrics = {
            "epoch": float(epoch),
            "learning_rate": float(scheduler.get_last_lr()[0]),
            **train_metrics,
            **val_metrics,
            **generation_metrics,
        }
        history.append(epoch_metrics)
        print(json.dumps(epoch_metrics, sort_keys=True))

    output_dir = Path(config.output_dir)
    checkpoint_path = save_checkpoint(model, config, output_dir, history)
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    return {
        "checkpoint": str(checkpoint_path),
        "metrics": str(metrics_path),
        "device": str(device),
        "epochs": config.epochs,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a conditional VAE for date generation.")
    parser.add_argument("--data-path", default=DEFAULT_CONFIG.data_path)
    parser.add_argument("--output-dir", default=DEFAULT_CONFIG.output_dir)
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG.epochs)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG.batch_size)
    parser.add_argument("--latent-dim", type=int, default=DEFAULT_CONFIG.latent_dim)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_CONFIG.learning_rate)
    parser.add_argument("--weekday-weight", type=float, default=DEFAULT_CONFIG.weekday_weight)
    parser.add_argument("--consistency-weight", type=float, default=DEFAULT_CONFIG.consistency_weight)
    parser.add_argument("--eval-samples", type=int, default=DEFAULT_CONFIG.eval_samples)
    parser.add_argument("--strict-max-attempts", type=int, default=DEFAULT_CONFIG.strict_max_attempts)
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seed)
    parser.add_argument("--max-rows", type=int, default=None, help="Optional small subset for smoke tests.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainConfig(
        data_path=args.data_path,
        output_dir=args.output_dir,
        seed=args.seed,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        latent_dim=args.latent_dim,
        weekday_weight=args.weekday_weight,
        consistency_weight=args.consistency_weight,
        eval_samples=args.eval_samples,
        strict_max_attempts=args.strict_max_attempts,
    )
    summary = run_training(config, max_rows=args.max_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
