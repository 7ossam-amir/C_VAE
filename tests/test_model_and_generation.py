import torch

from src.generate import _normalize_state_dict_keys, generate_date
from src.model import ConditionalDateVAE
from src.tokenizer import encode_conditions, encode_date


def test_model_forward_shapes():
    model = ConditionalDateVAE(latent_dim=8)
    dates = torch.stack(
        [
            encode_date(1, 1, 1800),
            encode_date(2, 11, 2175),
            encode_date(29, 2, 2000),
            encode_date(31, 12, 2200),
        ]
    )
    conditions = torch.stack(
        [
            encode_conditions("WED", "JAN", "False", "180"),
            encode_conditions("THU", "NOV", "False", "217"),
            encode_conditions("TUE", "FEB", "True", "200"),
            encode_conditions("WED", "DEC", "False", "220"),
        ]
    )

    day_logits, month_logits, year_logits, weekday_logits, mu, logvar = model(dates, conditions)

    assert day_logits.shape == (4, 31)
    assert month_logits.shape == (4, 12)
    assert year_logits.shape == (4, 401)
    assert weekday_logits.shape == (4, 7)
    assert mu.shape == (4, 8)
    assert logvar.shape == (4, 8)


def test_strict_generation_falls_back_to_valid_date():
    model = ConditionalDateVAE(latent_dim=8)
    model.eval()

    result = generate_date(
        model,
        "THU",
        "NOV",
        "False",
        "217",
        strict=True,
        max_attempts=0,
    )[0]

    assert result.used_fallback
    assert result.date.count("-") == 2


def test_kaggle_checkpoint_key_names_are_normalized():
    state_dict = {
        "encoder.0.weight": torch.ones(1),
        "decoder.0.weight": torch.ones(1),
        "module.day_head.weight": torch.ones(1),
    }

    normalized = _normalize_state_dict_keys(state_dict)

    assert "encoder_body.0.weight" in normalized
    assert "decoder_body.0.weight" in normalized
    assert "day_head.weight" in normalized
