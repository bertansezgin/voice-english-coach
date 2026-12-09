import asyncio

from coach.config import PROFILES
from coach.pipeline import CoachSession
from coach.services import SttEvent

from .fakes import fake_services

SEC = 32_000  # bytes per second of 16 kHz int16


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


async def run(profile, script, deltas, seconds=2.0):
    s = fake_services(script, deltas)
    sent_json, sent_bytes = [], []
    clock = Clock()

    async def sj(o):
        sent_json.append(o)

    async def sb(b):
        sent_bytes.append(b)

    sess = CoachSession(s, PROFILES[profile], sj, sb, clock=clock)
    await sess.start()
    for _ in range(int(seconds * 50)):
        clock.t += 0.02
        await sess.feed_audio(b"\x00" * 640)
        await asyncio.sleep(0)
    summary = await sess.close()
    return s, sent_json, sent_bytes, summary


FINAL = SttEvent(kind="final", text="I go to school yesterday", speech_final=True, last_word_end=0.9)
DELTAS = ['Small fix: "I went to school ', 'yesterday." What did ', "you learn there?"]


async def test_endpointing_profile_closes_turn_on_speech_final():
    s, js, bs, summary = await run("improved", [(SEC, FINAL)], DELTAS)
    assert [t["user_text"] for t in summary["turns"]] == ["I go to school yesterday"]
    # streamed TTS: one request per sentence
    assert s.tts.texts == ['Small fix: "I went to school yesterday."', "What did you learn there?"]
    assert bs and summary["tts_chars"] == sum(len(t) for t in s.tts.texts)
    assert any(m["type"] == "turn_end" for m in js)


async def test_baseline_waits_for_utterance_end_and_speaks_once():
    script = [(SEC, FINAL), (int(1.5 * SEC), SttEvent(kind="utterance_end", last_word_end=0.9))]
    s, js, bs, summary = await run("baseline", script, DELTAS)
    assert len(summary["turns"]) == 1
    assert s.tts.texts == ['Small fix: "I went to school yesterday." What did you learn there?']
    m = summary["turns"][0]
    # speech ended at 0.9 s of audio; turn closed when the 1.5 s chunk arrived
    assert 590 <= m["stt_wait_ms"] <= 620


async def test_speech_end_maps_audio_time_to_arrival_time():
    s, js, bs, summary = await run("improved", [(SEC, FINAL)], DELTAS)
    m = summary["turns"][0]
    # last word ends at 0.9 s; that audio arrived at t=0.90 s; turn closed at t=1.00 s
    assert m["stt_wait_ms"] == 100.0


async def test_history_is_sent_on_the_next_turn():
    second = SttEvent(kind="final", text="I learned maths", speech_final=True, last_word_end=1.8)
    s, *_ , summary = await run("improved", [(SEC, FINAL), (2 * SEC, second)], DELTAS, seconds=2.5)
    assert len(summary["turns"]) == 2
    roles = [m["role"] for m in s.llm.calls[1]]
    assert roles == ["system", "user", "assistant", "user"]


async def test_usage_is_summed():
    s, js, bs, summary = await run("improved", [(SEC, FINAL)], DELTAS)
    assert summary["llm_in"] == 100 and summary["llm_out"] == 20
    assert summary["stt_seconds"] == 2.0


async def test_improved_warms_connections_once_per_turn():
    partial = SttEvent(kind="partial", text="I go")
    s, *_ = await run("improved", [(SEC // 2, partial), (SEC, FINAL)], DELTAS)
    assert s.llm.warmed == 1 and s.tts.warmed == 1


async def test_baseline_does_not_warm():
    partial = SttEvent(kind="partial", text="I go")
    s, *_ = await run("endpointing", [(SEC // 2, partial), (SEC, FINAL)], DELTAS)
    assert s.llm.warmed == 0 and s.tts.warmed == 0
