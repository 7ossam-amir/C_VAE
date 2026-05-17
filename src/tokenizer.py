from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable

import torch
import torch.nn.functional as F


weekday_map = {
    "MON": 0,
    "TUE": 1,
    "WED": 2,
    "THU": 3,
    "FRI": 4,
    "SAT": 5,
    "SUN": 6,
}

month_map = {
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

leap_map = {"False": 0, "True": 1}
decade_map = {str(decade): decade - 180 for decade in range(180, 221)}

inverse_weekday_map = {idx: token for token, idx in weekday_map.items()}
inverse_month_map = {idx: token for token, idx in month_map.items()}
inverse_leap_map = {idx: token for token, idx in leap_map.items()}
inverse_decade_map = {idx: token for token, idx in decade_map.items()}

CONDITION_DIM = len(weekday_map) + len(month_map) + len(leap_map) + len(decade_map)
DATE_COMPONENT_DIMS = (31, 12, 401)
YEAR_MIN = 1800
YEAR_MAX = 2200


@dataclass(frozen=True)
class Condition:
    weekday: str
    month: str
    leap: str
    decade: str


def _strip_brackets(token: str) -> str:
    token = token.strip()
    if token.startswith("[") and token.endswith("]"):
        return token[1:-1]
    return token


def normalize_condition(
    weekday: str,
    month: str,
    leap: str | bool,
    decade: str | int,
) -> Condition:
    weekday_token = _strip_brackets(str(weekday)).upper()
    month_token = _strip_brackets(str(month)).upper()

    if isinstance(leap, bool):
        leap_token = "True" if leap else "False"
    else:
        leap_raw = _strip_brackets(str(leap))
        leap_token = "True" if leap_raw.lower() == "true" else "False"

    decade_token = _strip_brackets(str(decade))

    if weekday_token not in weekday_map:
        raise ValueError(f"Unknown weekday token: {weekday!r}")
    if month_token not in month_map:
        raise ValueError(f"Unknown month token: {month!r}")
    if leap_token not in leap_map:
        raise ValueError(f"Unknown leap token: {leap!r}")
    if decade_token not in decade_map:
        raise ValueError(f"Unknown decade token: {decade!r}")

    return Condition(weekday_token, month_token, leap_token, decade_token)


def parse_line(line: str) -> tuple[Condition, tuple[int, int, int]]:
    parts = line.strip().split()
    if len(parts) != 5:
        raise ValueError(f"Expected 5 fields, got {len(parts)}: {line!r}")

    condition = normalize_condition(parts[0], parts[1], parts[2], parts[3])
    return condition, parse_date(parts[4])


def parse_date(value: str) -> tuple[int, int, int]:
    pieces = value.strip().split("-")
    if len(pieces) != 3:
        raise ValueError(f"Expected d-m-yyyy date, got {value!r}")
    day, month, year = (int(piece) for piece in pieces)
    validate_date_components(day, month, year)
    return day, month, year


def validate_date_components(day: int, month: int, year: int) -> None:
    if year < YEAR_MIN or year > YEAR_MAX:
        raise ValueError(f"Year {year} outside supported range [{YEAR_MIN}, {YEAR_MAX}]")
    date(year, month, day)


def is_leap_year(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def encode_conditions(
    weekday: str,
    month: str,
    leap: str | bool,
    decade: str | int,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    condition = normalize_condition(weekday, month, leap, decade)
    indices = (
        weekday_map[condition.weekday],
        month_map[condition.month],
        leap_map[condition.leap],
        decade_map[condition.decade],
    )
    return encode_condition_indices(indices, device=device)


def encode_condition(condition: Condition, *, device: torch.device | str | None = None) -> torch.Tensor:
    return encode_conditions(
        condition.weekday,
        condition.month,
        condition.leap,
        condition.decade,
        device=device,
    )


def encode_condition_indices(
    indices: Iterable[int],
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    weekday_idx, month_idx, leap_idx, decade_idx = [int(index) for index in indices]
    parts = [
        F.one_hot(torch.tensor(weekday_idx, device=device), len(weekday_map)),
        F.one_hot(torch.tensor(month_idx, device=device), len(month_map)),
        F.one_hot(torch.tensor(leap_idx, device=device), len(leap_map)),
        F.one_hot(torch.tensor(decade_idx, device=device), len(decade_map)),
    ]
    return torch.cat(parts).float()


def condition_to_indices(condition: Condition) -> tuple[int, int, int, int]:
    return (
        weekday_map[condition.weekday],
        month_map[condition.month],
        leap_map[condition.leap],
        decade_map[condition.decade],
    )


def decode_condition_indices(indices: Iterable[int]) -> Condition:
    weekday_idx, month_idx, leap_idx, decade_idx = [int(index) for index in indices]
    return Condition(
        inverse_weekday_map[weekday_idx],
        inverse_month_map[month_idx],
        inverse_leap_map[leap_idx],
        inverse_decade_map[decade_idx],
    )


def encode_date(day: int, month: int, year: int, *, device: torch.device | str | None = None) -> torch.Tensor:
    validate_date_components(day, month, year)
    return torch.tensor([day - 1, month - 1, year - YEAR_MIN], dtype=torch.long, device=device)


def decode_date_components(
    day_class: int,
    month_class: int,
    year_class: int,
    *,
    padded: bool = False,
) -> str:
    day = int(day_class) + 1
    month = int(month_class) + 1
    year = int(year_class) + YEAR_MIN
    validate_date_components(day, month, year)
    if padded:
        return f"{day:02d}-{month:02d}-{year}"
    return f"{day}-{month}-{year}"


def component_classes_to_values(day_class: int, month_class: int, year_class: int) -> tuple[int, int, int]:
    day = int(day_class) + 1
    month = int(month_class) + 1
    year = int(year_class) + YEAR_MIN
    validate_date_components(day, month, year)
    return day, month, year


def condition_from_date(day: int, month: int, year: int) -> Condition:
    validate_date_components(day, month, year)
    dt = date(year, month, day)
    return Condition(
        inverse_weekday_map[dt.weekday()],
        inverse_month_map[month - 1],
        "True" if is_leap_year(year) else "False",
        str(year // 10),
    )

