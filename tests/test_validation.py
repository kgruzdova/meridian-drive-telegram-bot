import pytest

from meridian_bot.validation import field_issue


@pytest.mark.parametrize(
    "key,value",
    [
        ("visit", "29.02.2028 23:59"),
        ("visit", "2027-01-16 00:00"),
        ("interview", "16 января 2027 в 14:00"),
        ("handover", "16.01.2025"),
        ("budget", "Можно записать бюджет до 3 млн?"),
        ("visit", "не знаю"),
    ],
)
def test_valid_field_values(key, value):
    assert field_issue(key, value) is None


@pytest.mark.parametrize(
    "value",
    [
        "31.04.2027 14:00",
        "00.01.2027 12:00",
        "01.13.2027 12:00",
        "16.01 14:00",
        "завтра 14:00",
        "16.01.2027 14:99",
    ],
)
def test_bad_calendar_or_time(value):
    assert field_issue("visit", value)
