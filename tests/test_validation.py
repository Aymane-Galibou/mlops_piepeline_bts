import pytest
from pydantic import ValidationError

from sample_data import VALID
from serving.validation import LightGbmInput


def test_valid_input():
    assert LightGbmInput(**VALID).distance == 2475


@pytest.mark.parametrize("field", list(VALID))
def test_every_field_is_required(field):
    data = {k: v for k, v in VALID.items() if k != field}
    with pytest.raises(ValidationError):
        LightGbmInput(**data)


@pytest.mark.parametrize("field, value", [
    ("is_weekend", 2),
    ("is_holiday", -1),
    ("month", 3.5),
    ("distance", "far"),
    ("dep_part_of_day", 5),
    ("airline_id", None),
])
def test_invalid_values(field, value):
    with pytest.raises(ValidationError):
        LightGbmInput(**{**VALID, field: value})