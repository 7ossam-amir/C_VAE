from __future__ import annotations

from collections import Counter
from datetime import date
from typing import Iterable

import torch

from .tokenizer import (
    Condition,
    component_classes_to_values,
    condition_from_date,
    decode_condition_indices,
    is_leap_year,
    month_map,
    normalize_condition,
    validate_date_components,
    weekday_map,
)


def is_valid_date(day: int, month: int, year: int) -> bool:
    try:
        validate_date_components(day, month, year)
    except ValueError:
        return False
    return True


def condition_passes(day: int, month: int, year: int, condition: Condition) -> dict[str, bool]:
    if not is_valid_date(day, month, year):
        return {
            "valid_date": False,
            "weekday": False,
            "month": False,
            "leap": False,
            "decade": False,
            "all": False,
        }

    expected = normalize_condition(condition.weekday, condition.month, condition.leap, condition.decade)
    actual_weekday = date(year, month, day).weekday()
    checks = {
        "valid_date": True,
        "weekday": actual_weekday == weekday_map[expected.weekday],
        "month": month == month_map[expected.month] + 1,
        "leap": is_leap_year(year) == (expected.leap == "True"),
        "decade": year // 10 == int(expected.decade),
    }
    checks["all"] = all(checks.values())
    return checks


def deterministic_fallback(condition: Condition) -> tuple[int, int, int]:
    expected = normalize_condition(condition.weekday, condition.month, condition.leap, condition.decade)
    target_month = month_map[expected.month] + 1
    year_start = int(expected.decade) * 10
    year_end = min(year_start + 9, 2200)

    for year in range(year_start, year_end + 1):
        if year < 1800 or year > 2200:
            continue
        if is_leap_year(year) != (expected.leap == "True"):
            continue
        for day in range(1, 32):
            if not is_valid_date(day, target_month, year):
                continue
            if condition_passes(day, target_month, year, expected)["all"]:
                return day, target_month, year

    raise ValueError(f"No supported date satisfies {expected}")


def logits_to_component_classes(
    day_logits: torch.Tensor,
    month_logits: torch.Tensor,
    year_logits: torch.Tensor,
) -> torch.Tensor:
    return torch.stack(
        [
            torch.argmax(day_logits, dim=-1),
            torch.argmax(month_logits, dim=-1),
            torch.argmax(year_logits, dim=-1),
        ],
        dim=-1,
    )


def evaluate_component_predictions(
    components: torch.Tensor,
    condition_indices: torch.Tensor,
) -> dict[str, float]:
    totals = Counter()
    unique_dates = set()

    for component_row, condition_row in zip(components.cpu(), condition_indices.cpu()):
        condition = decode_condition_indices(condition_row.tolist())
        try:
            day, month, year = component_classes_to_values(
                int(component_row[0]),
                int(component_row[1]),
                int(component_row[2]),
            )
            unique_dates.add((day, month, year))
            checks = condition_passes(day, month, year, condition)
        except ValueError:
            checks = {
                "valid_date": False,
                "weekday": False,
                "month": False,
                "leap": False,
                "decade": False,
                "all": False,
            }

        for key, passed in checks.items():
            totals[key] += int(passed)

    count = max(int(components.size(0)), 1)
    return {
        "valid_date_rate": totals["valid_date"] / count,
        "weekday_pass_rate": totals["weekday"] / count,
        "month_pass_rate": totals["month"] / count,
        "leap_pass_rate": totals["leap"] / count,
        "decade_pass_rate": totals["decade"] / count,
        "all_pass_rate": totals["all"] / count,
        "unique_dates": float(len(unique_dates)),
        "sample_count": float(count),
    }


@torch.no_grad()
def evaluate_raw_generation(
    model: torch.nn.Module,
    conditions: torch.Tensor,
    condition_indices: torch.Tensor,
    *,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    z = torch.randn(conditions.size(0), model.latent_dim, device=device)
    day_logits, month_logits, year_logits = model.decode(z, conditions.to(device))
    components = logits_to_component_classes(day_logits, month_logits, year_logits)
    return evaluate_component_predictions(components, condition_indices)


def summarize_metrics(metrics: Iterable[dict[str, float]]) -> dict[str, float]:
    metrics = list(metrics)
    if not metrics:
        return {}
    keys = metrics[0].keys()
    return {key: sum(metric[key] for metric in metrics) / len(metrics) for key in keys}

