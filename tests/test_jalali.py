"""Jalali date validation, leap years, tuple parsing and comparison (M1)."""
import pytest

from schema import (
    compare_jalali,
    is_jalali_leap_year,
    jalali_le,
    jalali_lt,
    jalali_month_length,
    parse_jalali_tuple,
    validate_jalali_date,
)
from data_gen.generator import add_jalali_days


@pytest.mark.parametrize("date,expected", [
    ("1403/01/01", (1403, 1, 1)),
    ("1399/12/30", (1399, 12, 30)),
    ("1404/09/30", (1404, 9, 30)),
])
def test_parse_valid(date, expected):
    assert parse_jalali_tuple(date) == expected
    assert validate_jalali_date(date) == date


@pytest.mark.parametrize("date", [
    "1402-01-01",     # wrong separator
    "1402/1/1",       # not zero-padded
    "1402/13/01",     # month out of range
    "1402/00/10",     # month zero
    "1402/07/31",     # month 7 has 30 days
    "1402/12/30",     # 1402 is not leap -> Esfand has 29 days
    "1403/06/32",     # day out of range
    "1403/01/00",     # day zero
    "abcd/01/01",     # non-numeric
    "",               # empty
])
def test_invalid_dates_rejected(date):
    with pytest.raises(ValueError):
        parse_jalali_tuple(date)


@pytest.mark.parametrize("year", [1399, 1403, 1408, 1375])
def test_leap_years(year):
    assert is_jalali_leap_year(year)
    assert jalali_month_length(year, 12) == 30


@pytest.mark.parametrize("year", [1400, 1401, 1402, 1404, 1405])
def test_non_leap_years(year):
    assert not is_jalali_leap_year(year)
    assert jalali_month_length(year, 12) == 29


def test_leap_day_valid():
    assert parse_jalali_tuple("1403/12/30") == (1403, 12, 30)


def test_month_lengths():
    assert jalali_month_length(1403, 1) == 31
    assert jalali_month_length(1403, 6) == 31
    assert jalali_month_length(1403, 7) == 30
    assert jalali_month_length(1403, 11) == 30


@pytest.mark.parametrize("a,b,expected", [
    ("1402/01/01", "1403/01/01", -1),
    ("1403/05/10", "1403/02/10", 1),
    ("1403/02/10", "1403/02/10", 0),
    ("1403/12/30", "1404/01/01", -1),
])
def test_compare(a, b, expected):
    assert compare_jalali(a, b) == expected
    assert compare_jalali(b, a) == -expected


def test_tuple_ordering_helpers():
    assert jalali_lt("1401/11/29", "1402/01/01")
    assert jalali_le("1402/01/01", "1402/01/01")
    assert not jalali_lt("1402/01/01", "1402/01/01")


@pytest.mark.parametrize("start,days,expected", [
    ("1403/12/29", 1, "1403/12/30"),  # leap year Esfand
    ("1403/12/30", 1, "1404/01/01"),
    ("1402/12/29", 1, "1403/01/01"),  # non-leap year rollover
    ("1403/06/31", 1, "1403/07/01"),
    ("1403/01/01", 366, "1404/01/01"),  # 1403 is leap (366 days)
])
def test_add_jalali_days(start, days, expected):
    assert add_jalali_days(start, days) == expected