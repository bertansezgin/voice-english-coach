import pytest

from coach.metrics import Usage, cost_per_minute, cost_usd, percentile


def test_percentile_matches_linear_interpolation():
    xs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert percentile(xs, 50) == 5.5
    assert percentile(xs, 95) == pytest.approx(9.55)
    assert percentile([7], 95) == 7


def test_cost_parts():
    u = Usage(stt_seconds=60, llm_in=1_000_000, llm_out=1_000_000, tts_chars=1000)
    c = cost_usd(u, "openai/gpt-oss-20b")
    assert c["stt"] == pytest.approx(0.0048)
    assert c["llm"] == pytest.approx(0.17 + 0.36)
    assert c["tts"] == pytest.approx(0.030)
    assert c["total"] == pytest.approx(0.0048 + 0.53 + 0.030)


def test_cost_per_minute_divides_by_conversation_time():
    u = Usage(stt_seconds=120, tts_chars=2000)
    c = cost_per_minute(u, "openai/gpt-oss-20b", 120)
    assert c["stt"] == pytest.approx(0.0048)
    assert c["tts"] == pytest.approx(0.030)
