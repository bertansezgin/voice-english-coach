const $ = (id) => document.getElementById(id);
let ws, ctx, stream, node, playAt = 0, coachEl = null;

function add(cls, who, text) {
  const el = document.createElement("div");
  el.className = "msg " + cls;
  el.innerHTML = `<div class="who"></div><div class="t"></div><div class="m"></div>`;
  el.querySelector(".who").textContent = who;
  el.querySelector(".t").textContent = text;
  $("log").prepend(el);
  return el;
}

function play(buf) {
  const pcm = new Int16Array(buf);
  const audio = ctx.createBuffer(1, pcm.length, 24000);
  const ch = audio.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 0x8000;
  const src = ctx.createBufferSource();
  src.buffer = audio;
  src.connect(ctx.destination);
  playAt = Math.max(playAt, ctx.currentTime + 0.02);
  src.start(playAt);
  playAt += audio.duration;
}

async function start() {
  ctx = new AudioContext();
  await ctx.audioWorklet.addModule("/static/pcm-worklet.js");
  stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws?profile=${$("profile").value}`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (e) => {
    if (typeof e.data !== "string") return play(e.data);
    const m = JSON.parse(e.data);
    if (m.type === "ready") $("status").textContent = "listening (" + m.profile + ")";
    else if (m.type === "transcript") $("live").textContent = m.text;
    else if (m.type === "turn_start") { $("live").textContent = ""; add("you", "You", m.user_text); coachEl = add("coach", "Coach", ""); }
    else if (m.type === "coach_text" && coachEl) coachEl.querySelector(".t").textContent += m.delta;
    else if (m.type === "turn_end" && coachEl) {
      const x = m.metrics;
      coachEl.querySelector(".m").textContent =
        `voice-to-voice ${x.voice_to_voice_ms} ms · STT wait ${x.stt_wait_ms} · LLM first token ${x.llm_ttft_ms} · TTS first byte ${x.tts_ttfb_ms}`;
    } else if (m.type === "session_end") {
      const c = m.summary.cost_per_min_usd;
      $("status").textContent = c ? `ended · $${c.total.toFixed(4)} per minute` : "ended";
    } else if (m.type === "error") $("status").textContent = "error: " + m.message;
  };
  ws.onopen = () => {
    const src = ctx.createMediaStreamSource(stream);
    node = new AudioWorkletNode(ctx, "pcm-worklet");
    node.port.onmessage = (e) => { if (ws.readyState === 1) ws.send(e.data); };
    src.connect(node);
  };
  ws.onclose = () => stop(false);
  $("start").textContent = "Stop";
  $("start").classList.add("stop");
}

function stop(sendStop = true) {
  if (sendStop && ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "stop" }));
  if (node) node.disconnect();
  if (stream) stream.getTracks().forEach((t) => t.stop());
  node = stream = null;
  $("start").textContent = "Start talking";
  $("start").classList.remove("stop");
}

$("start").onclick = () => (stream ? stop() : start().catch((e) => ($("status").textContent = e.message)));
