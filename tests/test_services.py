import httpx

from coach.config import PROFILES
from coach.services import DeepgramTTS


def tts_with(handler) -> DeepgramTTS:
    t = DeepgramTTS("test-key", PROFILES["improved"])
    t._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return t


async def test_tts_retries_one_server_error():
    calls = []

    def handler(req):
        calls.append(req)
        return httpx.Response(503) if len(calls) == 1 else httpx.Response(200, content=b"\x01\x02\x03\x04\x05")

    out = b"".join([c async for c in tts_with(handler).stream("hi")])
    assert len(calls) == 2
    assert out == b"\x01\x02\x03\x04"  # odd trailing byte is held back


async def test_tts_gives_up_after_retries():
    tts = tts_with(lambda req: httpx.Response(503))
    try:
        [c async for c in tts.stream("hi")]
    except httpx.HTTPStatusError:
        return
    raise AssertionError("expected HTTPStatusError")
