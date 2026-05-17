from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset, random_split

from .tokenizer import (
    Condition,
    condition_to_indices,
    encode_condition,
    encode_date,
    parse_line,
)


class DateConditionDataset(Dataset):
    def __init__(self, data_path: str | Path):
        self.data_path = Path(data_path)
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        self.conditions: list[Condition] = []
        condition_vectors: list[torch.Tensor] = []
        condition_indices: list[tuple[int, int, int, int]] = []
        date_components: list[torch.Tensor] = []

        for line_number, line in enumerate(self.data_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                condition, (day, month, year) = parse_line(line)
            except ValueError as exc:
                raise ValueError(f"{self.data_path}:{line_number}: {exc}") from exc

            self.conditions.append(condition)
            condition_vectors.append(encode_condition(condition))
            condition_indices.append(condition_to_indices(condition))
            date_components.append(encode_date(day, month, year))

        if not date_components:
            raise ValueError(f"No rows found in {self.data_path}")

        self.condition_vectors = torch.stack(condition_vectors).float()
        self.condition_indices = torch.tensor(condition_indices, dtype=torch.long)
        self.date_components = torch.stack(date_components).long()

    def __len__(self) -> int:
        return self.date_components.size(0)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "conditions": self.condition_vectors[index],
            "condition_indices": self.condition_indices[index],
            "dates": self.date_components[index],
        }


def split_dataset(
    dataset: Dataset,
    train_fraction: float,
    *,
    seed: int,
) -> tuple[Dataset, Dataset]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")

    train_size = int(len(dataset) * train_fraction)
    val_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_size, val_size], generator=generator)

