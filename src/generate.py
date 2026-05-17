from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .config import DEFAULT_CONFIG
from .evaluate import condition_passes, deterministic_fallback
from .model import ConditionalDateVAE
from .tokenizer import (
    Condition,
    component_classes_to_values,
    decode_date_components,
    encode_conditions,
    normalize_condition,
)


def choose_device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        test = torch.tensor([1.0], device="cuda")
        _ = test * 2
        torch.cuda.synchronize()
        return torch.device("cuda")
    except Exception:
        return torch.device("cpu")


@dataclass(frozen=True)
class GenerationResult:
    date: str
    condition: Condition
    used_fallback: bool
    attempts: int
    raw_day: int | None = None
    raw_month: int | None = None
    raw_year: int | None = None


def load_model(
    checkpoint_path: str | Path,
    *,
    map_location: torch.device | str | None = None,
) -> tuple[ConditionalDateVAE, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=map_location or "cpu")
    config = checkpoint.get("config", {})
    model = ConditionalDateVAE(latent_dim=int(config.get("latent_dim", DEFAULT_CONFIG.latent_dim)))
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    state_dict = _normalize_state_dict_keys(state_dict)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model, checkpoint


def _normalize_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    normalized = {}
    for key, value in state_dict.items():
        new_key = key
        if new_key.startswith("module."):
            new_key = new_key[len("module.") :]
        if new_key.startswith("encoder."):
            new_key = "encoder_body." + new_key[len("encoder.") :]
        elif new_key.startswith("decoder."):
            new_key = "decoder_body." + new_key[len("decoder.") :]
        normalized[new_key] = value
    return normalized


@torch.no_grad()
def generate_date(
    model: ConditionalDateVAE,
    weekday: str,
    month: str,
    leap: str | bool,
    decade: str | int,
    *,
    num_samples: int = 1,
    strict: bool = True,
    max_attempts: int = DEFAULT_CONFIG.strict_max_attempts,
    batch_attempts: int = 64,
    padded: bool = False,
    device: torch.device | str | None = None,
) -> list[GenerationResult]:
    device = torch.device(device or next(model.parameters()).device)
    model.eval()
    condition = normalize_condition(weekday, month, leap, decade)
    condition_vector = encode_conditions(
        condition.weekday,
        condition.month,
        condition.leap,
        condition.decade,
        device=device,
    )

    results: list[GenerationResult] = []
    while len(results) < num_samples:
        result = _generate_one(
            model,
            condition,
            condition_vector,
            strict=strict,
            max_attempts=max_attempts,
            batch_attempts=batch_attempts,
            padded=padded,
            device=device,
        )
        results.append(result)
    return results


@torch.no_grad()
def _generate_one(
    model: ConditionalDateVAE,
    condition: Condition,
    condition_vector: torch.Tensor,
    *,
    strict: bool,
    max_attempts: int,
    batch_attempts: int,
    padded: bool,
    device: torch.device,
) -> GenerationResult:
    attempts = 0

    while attempts < max_attempts:
        current_batch = min(batch_attempts, max_attempts - attempts)
        z = torch.randn(current_batch, model.latent_dim, device=device)
        day_logits, month_logits, year_logits = model.decode(z, condition_vector)

        day_classes = torch.argmax(day_logits, dim=-1).cpu().tolist()
        month_classes = torch.argmax(month_logits, dim=-1).cpu().tolist()
        year_classes = torch.argmax(year_logits, dim=-1).cpu().tolist()

        for day_class, month_class, year_class in zip(day_classes, month_classes, year_classes):
            attempts += 1
            try:
                day, month, year = component_classes_to_values(day_class, month_class, year_class)
            except ValueError:
                if not strict:
                    return GenerationResult(
                        date=f"INVALID({int(day_class) + 1}-{int(month_class) + 1}-{int(year_class) + 1800})",
                        condition=condition,
                        used_fallback=False,
                        attempts=attempts,
                    )
                continue

            if not strict or condition_passes(day, month, year, condition)["all"]:
                return GenerationResult(
                    date=decode_date_components(day_class, month_class, year_class, padded=padded),
                    condition=condition,
                    used_fallback=False,
                    attempts=attempts,
                    raw_day=day,
                    raw_month=month,
                    raw_year=year,
                )

    day, month, year = deterministic_fallback(condition)
    return GenerationResult(
        date=f"{day:02d}-{month:02d}-{year}" if padded else f"{day}-{month}-{year}",
        condition=condition,
        used_fallback=True,
        attempts=max_attempts,
        raw_day=day,
        raw_month=month,
        raw_year=year,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dates with a trained conditional VAE.")
    parser.add_argument("--checkpoint", default=str(Path(DEFAULT_CONFIG.output_dir) / DEFAULT_CONFIG.checkpoint_name))
    parser.add_argument("--weekday", required=True, help="Weekday token, e.g. THU or [THU]")
    parser.add_argument("--month", required=True, help="Month token, e.g. NOV or [NOV]")
    parser.add_argument("--leap", required=True, help="True/False token")
    parser.add_argument("--decade", required=True, help="Decade token, e.g. 217 or [217]")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--raw", action="store_true", help="Disable strict validation/resampling.")
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_CONFIG.strict_max_attempts)
    parser.add_argument("--padded", action="store_true", help="Return dd-mm-yyyy instead of matching data.txt.")
    args = parser.parse_args()

    device = choose_device()
    model, _ = load_model(args.checkpoint, map_location=device)
    model.to(device)
    results = generate_date(
        model,
        args.weekday,
        args.month,
        args.leap,
        args.decade,
        num_samples=args.num_samples,
        strict=not args.raw,
        max_attempts=args.max_attempts,
        padded=args.padded,
        device=device,
    )
    print(json.dumps([asdict(result) for result in results], indent=2))


if __name__ == "__main__":
    main()
