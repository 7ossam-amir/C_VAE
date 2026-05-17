from src.evaluate import condition_passes, deterministic_fallback
from src.tokenizer import (
    CONDITION_DIM,
    condition_from_date,
    decode_date_components,
    encode_conditions,
    is_leap_year,
    parse_line,
)


def test_parse_line_and_condition_from_date():
    condition, date_components = parse_line("[THU] [NOV] [False] [217] 2-11-2175")

    assert condition.weekday == "THU"
    assert condition.month == "NOV"
    assert condition.leap == "False"
    assert condition.decade == "217"
    assert date_components == (2, 11, 2175)
    assert condition_from_date(*date_components) == condition


def test_condition_vector_shape_and_date_decode():
    condition = encode_conditions("[THU]", "[NOV]", "[False]", "[217]")

    assert condition.shape[0] == CONDITION_DIM
    assert float(condition.sum()) == 4.0
    assert decode_date_components(1, 10, 375) == "2-11-2175"
    assert decode_date_components(1, 10, 375, padded=True) == "02-11-2175"


def test_leap_year_and_fallback_pass_conditions():
    assert is_leap_year(2000)
    assert not is_leap_year(1900)

    day, month, year = deterministic_fallback(parse_line("[THU] [NOV] [False] [217] 2-11-2175")[0])
    checks = condition_passes(day, month, year, parse_line("[THU] [NOV] [False] [217] 2-11-2175")[0])
    assert checks["all"]

