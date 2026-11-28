"""Small parsing helpers used when loading API data."""

from f1rag.ingest.load_structured import lap_time_to_ms, to_int


def test_lap_time_with_minutes():
    assert lap_time_to_ms("1:32.608") == 92_608


def test_lap_time_seconds_only():
    assert lap_time_to_ms("58.123") == 58_123


def test_lap_time_missing():
    assert lap_time_to_ms("") is None
    assert lap_time_to_ms(None) is None


def test_to_int():
    assert to_int("17") == 17
    assert to_int("") is None
    assert to_int(None) is None
