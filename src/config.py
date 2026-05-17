from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    data_path: str = "data.txt"
    output_dir: str = "outputs"
    seed: int = 42
    train_split: float = 0.9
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
    num_workers: int = 0
    checkpoint_name: str = "cvae_date_generator.pt"


DEFAULT_CONFIG = TrainConfig()
