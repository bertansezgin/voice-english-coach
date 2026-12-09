# Voice English Coach

A small voice app for practicing spoken English. You talk into the browser; the
coach fixes one grammar or word-choice mistake ("Small fix: ...") and keeps the
conversation going, out loud.

It is also a measurement project: every turn is timed end to end, every session
is priced per minute, and a small eval set checks whether the coach's
corrections are right. The numbers below come from `bench/` and are re-runnable.

## How it works

```
browser mic ──16 kHz PCM, 20 ms frames──▶ FastAPI WebSocket /ws
                                            │
                                            ├─▶ Deepgram Nova-3 live STT (WebSocket, interim results)
                                            │      turn ends on endpointing (300 ms silence) or UtteranceEnd
                                            ├─▶ Groq gpt-oss-20b, streamed
                                            │      sentence chunker cuts the reply as it is written
                                            └─▶ Deepgram Aura-2 TTS per sentence, streamed
browser speaker ◀──24 kHz PCM──────────────┘
```

- `coach/pipeline.py` – one conversation: audio in, turn detection, LLM, TTS, timestamps.
- `coach/services.py` – vendor clients (STT, LLM, TTS). `tests/fakes.py` has offline fakes with the same interface.
- `coach/server.py` – FastAPI app, `/` page and `/ws?profile=...`.
- `coach/config.py` – profiles (pipeline settings compared in the benchmark) and unit prices.
- `static/` – browser page: AudioWorklet resampling to 16 kHz, gapless playback.
- `bench/` – eval set, synthesized learner audio, latency/cost benchmark, text eval, report.

## Run it

```bash
uv venv && uv pip install -e ".[dev]"
cp .env.example .env   # add DEEPGRAM_API_KEY and GROQ_API_KEY
.venv/bin/python -m uvicorn coach.server:app --port 8000
```

Open http://localhost:8000, press **Start talking**, use headphones.
Each coach message shows its voice-to-voice latency; stopping shows the session's cost per minute.

```bash
.venv/bin/python -m pytest                                  # offline tests, no keys needed
.venv/bin/python -m bench.make_audio                        # re-synthesize learner audio (optional)
.venv/bin/python -m bench.latency --profiles baseline stream_tts low_reasoning endpointing improved --repeats 2
.venv/bin/python -m bench.eval_text --profile improved --repeats 3
.venv/bin/python -m bench.report                            # prints the tables below
```

## Results

Measured on 2026-12-10 from Istanbul (home connection) against the vendors' public
APIs; client and server on the same laptop. 26 eval sentences × 2 repeats = 52
turns per profile, 260 turns in total. Raw rows: `results/latency_*.json`.

**Voice-to-voice latency** = time from the client sending the 20 ms frame that holds
the learner's last speech sample to the first coach audio frame arriving back at
the client. It does not include the browser's playback scheduling (20 ms) and audio output
latency, or a real mic's capture delay.

| Profile | Change | Voice-to-voice p50 | p95 | STT wait p50 | LLM first token p50 | TTS first byte p50 | Audio-path pass | Cost / min |
|---|---|---|---|---|---|---|---|---|
| baseline | first version: wait for UtteranceEnd (1 s), speak the full reply at once, reasoning medium | 2907 ms | 3314 ms | 1820 ms | 537 ms | 680 ms | 51/52 | $0.0201 |
| stream_tts | + speak sentence by sentence while the LLM writes | 2863 ms | 3312 ms | 1809 ms | 589 ms | 710 ms | 52/52 | $0.0203 |
| low_reasoning | + reasoning effort low | 2694 ms | 2971 ms | 1823 ms | 389 ms | 673 ms | 52/52 | $0.0205 |
| endpointing | + end the turn on Deepgram endpointing (300 ms silence) | 1825 ms | 2203 ms | 818 ms | 408 ms | 726 ms | 51/51 | $0.0218 |
| improved | + open LLM/TTS connections when the learner starts speaking | 1307 ms | 2037 ms | 832 ms | 336 ms | 244 ms | 52/52 | $0.0224 |

Each profile adds one change to the one above it (see `coach/config.py`).

### What changed the numbers

| Step | Effect on p50 | Why |
|---|---|---|
| Speak sentence by sentence | −44 ms (within noise) | Replies are short and on Groq gpt-oss-20b finishes the whole reply a median 29 ms after its first visible token, so there was little to overlap. The first sentence ("Small fix: ...") is most of the reply. Kept: it matters for longer replies. |
| Reasoning effort low | −169 ms | Fewer hidden reasoning tokens before the first visible token (LLM first token p50 589 → 389 ms). Correction quality unchanged (text eval below). |
| End turn on endpointing | −869 ms | The baseline waited for Deepgram's `UtteranceEnd` (1 s gap). Ending the turn on `speech_final` after 300 ms of silence cut STT wait p50 1809 → 818 ms. No turn was split in two in these runs. |
| Warm connections | −518 ms | Each session made a new TLS connection to the TTS and LLM APIs on the first turn. Opening them as soon as the first partial transcript arrives cut TTS first byte p50 726 → 244 ms. |

**Baseline → improved: p50 2907 → 1307 ms, p95 3314 → 2037 ms.**

What is left in the 1.3 s: ~0.8 s is the STT deciding the learner has stopped
(300 ms of silence plus finalization), ~0.3 s the LLM's first token, ~0.25 s the
first TTS audio. The next step would be to start the LLM on the interim
transcript before the turn is final.

### Cost per conversation minute

Prices: Deepgram pay-as-you-go page and Groq models page, read 2026-12-10
(`coach/config.py`). Usage is counted per turn: streamed audio seconds (STT),
prompt and completion tokens reported by Groq (LLM), characters sent to TTS.
A conversation minute is modelled as learner speech + wait + coach speech, with
the mic streaming the whole time, so STT is a flat $0.0048/min.

| | STT | LLM | TTS | Total |
|---|---|---|---|---|
| improved, per minute | $0.0048 | $0.0003 | $0.0172 | **$0.0224** |

TTS is about three quarters of the cost; the LLM is under 2 %. These are list
prices times counted usage, not invoice figures. Deepgram's STT price is a
promotion (regular $0.0077/min).

### Correction quality

`bench/data/eval_set.jsonl`: 18 sentences with a typical learner mistake and
8 correct sentences. A reply passes if it says "Small fix" and contains the
corrected phrase (mistake items), or does not say "Small fix" (correct items).

| Check | Runs | Corrections right | False corrections |
|---|---|---|---|
| Text in, baseline (reasoning medium) | 3 × 26 | 54/54 | 0/24 |
| Text in, improved (reasoning low) | 3 × 26 | 54/54 | 0/24 |
| Audio in (through STT), all profiles | 259 turns | see "Audio-path pass" above | 0 |

In the audio path the baseline missed one (e16, "make my homework") once.
The STT changed the wording of 2 of the 26 sentences ("There is many people"
→ "There's many people", "a big company" → "the big company") and only the
punctuation of 2 more; the coach still fixed the mistakes.

### Limits

- The learner audio is synthesized (Deepgram Aura-2, one US English voice),
  not recordings of real learners with accents. Real speech will give the STT a
  harder time.
- The eval set is small and the rule-based check is strict about wording, so
  100 % here means "these 26 cases", not a general accuracy figure.
- One run in 260 failed on a single 503 from the TTS endpoint; the TTS client now
  retries once (added after these runs).
- No barge-in: if the learner talks while the coach is speaking, the new turn
  waits until the coach's reply is done.
- Single process, no auth, no persistence. It is a practice and measurement project.
