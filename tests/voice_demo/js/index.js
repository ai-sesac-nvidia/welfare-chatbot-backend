const form = document.querySelector("#composer");
const input = document.querySelector("#prompt");
const send = form.querySelector('button[type="submit"]');
const microphone = form.querySelector("#microphone");
const newChatBtn = document.querySelector("#new-chat");
const log = document.querySelector("#messages");
const SENTENCE_PAUSE = 0.16;
const MIN_SPEECH_CHARS = 60;
let conversationId = null;
let speech = null;
let playbackContext = null;
let playbackNodePromise = null;
let playbackNode = null;
let speechPlaying = false;
let speechIdle = null;

function stopAnswerAudio(exceptPlayer) {
    speech?.stop();
    speech = null;
    log.querySelectorAll("audio").forEach(player => {
        if (player !== exceptPlayer) player.pause();
    });
}

function prepareAnswerAudio() {
    stopAnswerAudio();
    try {
        playbackContext ??= new AudioContext();
        if (playbackContext.state !== "running") playbackContext.resume().catch(() => {});
    } catch { /* 오디오를 쓸 수 없으면 답변이 끝난 뒤 숨은 재생기로 넘긴다. */ }
}

function clearPlayback() {
    playbackNode?.port.postMessage({ type: "clear" });
    speechPlaying = false;
    const done = speechIdle;
    speechIdle = null;
    done?.();
}

function resample(samples, fromRate, toRate) {
    if (!samples.length || fromRate === toRate) return samples;
    const length = Math.max(1, Math.round(samples.length * toRate / fromRate));
    const output = new Int16Array(length);
    const step = fromRate / toRate;
    for (let i = 0; i < length; i++) {
        const position = i * step;
        const left = Math.floor(position);
        const right = Math.min(left + 1, samples.length - 1);
        const mix = position - left;
        output[i] = samples[left] * (1 - mix) + samples[right] * mix;
    }
    return output;
}

function openPlayback() {
    playbackNodePromise ??= playbackContext.audioWorklet.addModule(log.dataset.speechWorklet).then(() => {
        const node = new AudioWorkletNode(playbackContext, "speech-playback");
        node.connect(playbackContext.destination);
        node.port.onmessage = () => {
            speechPlaying = false;
            const done = speechIdle;
            speechIdle = null;
            done?.();
        };
        playbackNode = node;
        return node;
    });
    return playbackNodePromise;
}

function queueSamples(samples, fromRate) {
    if (!playbackNode || !samples.length) return;
    const output = resample(samples, fromRate, playbackContext.sampleRate);
    speechPlaying = true;
    playbackNode.port.postMessage({ type: "pcm", samples: output });
}

function pcmWave(parts, rate) {
    const size = parts.reduce((total, part) => total + part.byteLength, 0);
    const header = new DataView(new ArrayBuffer(44));
    header.setUint32(0, 0x52494646); // RIFF
    header.setUint32(4, size + 36, true);
    header.setUint32(8, 0x57415645); // WAVE
    header.setUint32(12, 0x666d7420); // fmt
    header.setUint32(16, 16, true);
    header.setUint16(20, 1, true);
    header.setUint16(22, 1, true);
    header.setUint32(24, rate, true);
    header.setUint32(28, rate * 2, true);
    header.setUint16(32, 2, true);
    header.setUint16(34, 16, true);
    header.setUint32(36, 0x64617461); // data
    header.setUint32(40, size, true);
    return new Blob([header, ...parts], { type: "audio/wav" });
}

function startSpeech(bubble) {
    const request = new AbortController();
    const parts = [];
    let live = Boolean(playbackContext);
    let rate = 0;
    let played = false;
    let queue = Promise.resolve();
    let failed = false;
    let firstUtterance = true;
    function stopLive() {
        live = false;
        clearPlayback();
    }
    request.signal.addEventListener("abort", stopLive, { once: true });
    const notice = document.createElement("small");
    notice.className = "mt-2 block text-xs text-zinc-600";
    notice.textContent = "답변 음성을 준비하고 있습니다.";
    bubble.append(notice);
    const stop = document.createElement("button");
    stop.type = "button";
    stop.className = "underline";
    stop.textContent = "음성 재생 중지";
    stop.addEventListener("click", () => {
        stopLive();
        request.abort();
        notice.remove();
    });

    async function synthesize(text, { bufferWhole = false } = {}) {
        const response = await fetch("/tts", {
            method: "POST",
            headers: {"Content-Type": "application/json", "Accept": "audio/x-pcm"},
            body: JSON.stringify({ text }),
            signal: request.signal,
        });
        if (!response.ok) throw new Error();
        const sampleRate = Number(response.headers.get("X-Sample-Rate"));
        if (!Number.isInteger(sampleRate) || sampleRate <= 0 || (rate && sampleRate !== rate)) throw new Error();
        if (live && playbackContext.state !== "running") {
            try {
                await playbackContext.resume();
            } catch {
                live = false;
            }
            if (playbackContext.state !== "running") live = false;
        }
        if (live) {
            try {
                await openPlayback();
            } catch {
                live = false;
            }
        }
        if (live && rate) queueSamples(new Int16Array(Math.round(playbackContext.sampleRate * SENTENCE_PAUSE)), playbackContext.sampleRate);
        rate = sampleRate;
        let carry = null;
        let received = false;
        const bufferedParts = [];
        let bufferedBytes = 0;
        for await (let bytes of response.body) {
            if (!bytes.length) continue;
            received = true;
            if (carry !== null) {
                const joined = new Uint8Array(bytes.length + 1);
                joined[0] = carry;
                joined.set(bytes, 1);
                bytes = joined;
            }
            carry = bytes.length % 2 ? bytes[bytes.length - 1] : null;
            const even = carry === null ? bytes : bytes.subarray(0, bytes.length - 1);
            if (!even.length) continue;
            const copy = new Uint8Array(even);
            parts.push(copy);
            if (!live) continue;
            if (bufferWhole) {
                bufferedParts.push(copy);
                bufferedBytes += copy.byteLength;
                continue;
            }
            if (!played) notice.replaceChildren(stop);
            played = true;
            queueSamples(new Int16Array(copy.buffer, copy.byteOffset, copy.byteLength / 2), sampleRate);
        }
        if (!received || carry !== null) throw new Error();
        if (live && bufferWhole && bufferedBytes > 0) {
            const combined = new Uint8Array(bufferedBytes);
            let offset = 0;
            for (const part of bufferedParts) {
                combined.set(part, offset);
                offset += part.byteLength;
            }
            if (!played) notice.replaceChildren(stop);
            played = true;
            queueSamples(new Int16Array(combined.buffer, combined.byteOffset, combined.byteLength / 2), sampleRate);
        }
        if (live) playbackNode?.port.postMessage({ type: "flush" });
    }

    const session = {
        say(text) {
            text = text.replace(/\s+/g, " ").trim();
            if (!text) return;
            const isFirst = firstUtterance;
            firstUtterance = false;
            queue = queue
                .then(() => failed || request.signal.aborted ? undefined : synthesize(text, { bufferWhole: isFirst }))
                .catch(() => { failed = true; });
        },
        async finish() {
            await queue;
            if (speech === session) speech = null;
            if (failed || !parts.length) {
                stopLive();
                if (request.signal.aborted || !failed) notice.remove();
                else notice.textContent = "답변 음성을 불러오지 못했습니다 (TTS 미설치 또는 중지됨).";
                return;
            }
            if (speechPlaying) {
                playbackNode?.port.postMessage({ type: "flush" });
                await new Promise(resolve => { speechIdle = resolve; });
            }
            notice.remove();
            if (!played && !request.signal.aborted) {
                const player = document.createElement("audio");
                player.src = URL.createObjectURL(pcmWave(parts, rate));
                player.addEventListener("play", () => stopAnswerAudio(player));
                bubble.append(player);
                player.play().catch(() => {});
            }
        },
        stop() {
            request.abort();
        },
    };
    return session;
}

function takeSentences(text, flush) {
    const sentences = [];
    let start = 0;
    for (const match of text.matchAll(/[.!?…](?=\s)|\n+/g)) {
        const end = match.index + match[0].length;
        if (text.slice(start, end).trim().length >= MIN_SPEECH_CHARS) {
            sentences.push(text.slice(start, end));
            start = end;
        }
    }
    const rest = text.slice(start);
    if (flush && rest.trim()) return [[...sentences, rest], ""];
    return [sentences, rest];
}

microphone.addEventListener("click", prepareAnswerAudio);
window.addEventListener("pagehide", stopAnswerAudio);

function addBubble(role, text) {
    const bubble = document.createElement("div");
    const colors = role === "user"
        ? "self-end rounded-br-sm bg-indigo-900 text-white"
        : "self-start rounded-bl-sm bg-zinc-100 text-zinc-800";
    bubble.className = "max-w-[85%] whitespace-pre-wrap wrap-anywhere rounded-2xl px-4 py-2.5 text-[15px] leading-relaxed " + colors;
    bubble.textContent = text;
    log.append(bubble);
    log.scrollTop = log.scrollHeight;
    return bubble;
}

async function typeText(bubble, text) {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
        bubble.textContent = text;
        log.scrollTop = log.scrollHeight;
        return;
    }
    const output = document.createTextNode("");
    bubble.replaceChildren(output);
    for (const letter of text) {
        output.appendData(letter);
        log.scrollTop = log.scrollHeight;
        await new Promise(resolve => setTimeout(resolve, 25));
    }
}

async function showGreeting() {
    input.disabled = send.disabled = microphone.disabled = true;
    const bubble = addBubble("assistant", "");
    const greeting = document.createElement("div");
    bubble.append(greeting);
    await typeText(greeting, log.dataset.greeting);
    input.disabled = send.disabled = microphone.disabled = false;
}

newChatBtn?.addEventListener("click", () => {
    stopAnswerAudio();
    conversationId = null;
    log.replaceChildren();
    void showGreeting();
});

showGreeting();

function appendBoldText(parent, text) {
    let offset = 0;
    for (const match of text.matchAll(/\*\*(?=\S)([\s\S]*?\S)\*\*/g)) {
        const bold = document.createElement("strong");
        bold.textContent = match[1];
        parent.append(text.slice(offset, match.index), bold);
        offset = match.index + match[0].length;
    }
    parent.append(text.slice(offset));
}

const headingSizes = ["text-2xl", "text-xl", "text-lg", "text-base", "text-[15px]", "text-sm"];

function renderAnswer(bubble, text) {
    const content = document.createDocumentFragment();
    let offset = 0;
    let fence = "";
    for (const line of text.matchAll(/^ {0,3}(#{1,6}(?=[ \t]|$)|`{3,}|~{3,})(.*)$/gm)) {
        const [, marker, title] = line;
        if (marker[0] !== "#") {
            if (!fence) fence = marker;
            else if (marker.startsWith(fence) && !title.trim()) fence = "";
            continue;
        }
        if (fence) continue;

        appendBoldText(content, text.slice(offset, line.index));
        const heading = document.createElement("h" + marker.length);
        heading.className = "inline font-semibold " + headingSizes[marker.length - 1];
        appendBoldText(heading, title.replace(/[ \t]+#+[ \t]*$/, "").trim());
        content.append(heading);
        offset = line.index + line[0].length;
    }
    appendBoldText(content, text.slice(offset));
    bubble.replaceChildren(content);
}

// 백엔드 실제 /api/v1 세션·대화 생성 (HttpOnly 쿠키 자동 공유)
async function ensureConversation() {
    if (conversationId) return conversationId;
    const statusRes = await fetch("/api/v1/sessions/current", { credentials: "same-origin" });
    if (!statusRes.ok) {
        const createSessionRes = await fetch("/api/v1/sessions", {
            method: "POST",
            credentials: "same-origin",
        });
        if (!createSessionRes.ok) throw new Error("채팅 세션을 생성하지 못했습니다.");
    }
    const convRes = await fetch("/api/v1/conversations", {
        method: "POST",
        credentials: "same-origin",
    });
    if (!convRes.ok) throw new Error("대화를 시작하지 못했습니다.");
    const conv = await convRes.json();
    conversationId = conv.id;
    return conversationId;
}

async function readAnswer(message, bubble, answerBox) {
    const id = await ensureConversation();
    const response = await fetch(`/api/v1/conversations/${id}/messages`, {
        method: "POST",
        credentials: "same-origin",
        headers: {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        body: JSON.stringify({ content: message }),
    });
    if (response.status === 401 || response.status === 404 || response.status === 409) {
        conversationId = null;
    }
    if (!response.ok) {
        const body = await response.json().catch(() => null);
        throw new Error(body?.error?.message || body?.detail || "채팅 서버에 연결할 수 없습니다.");
    }

    let pending = "";
    let ackText = "";
    let answer = "";
    let unspoken = "";
    let spokeAny = false;
    let voice = null;
    let renderFrame = 0;
    const displayedText = () => (ackText && answer ? `${ackText}\n\n${answer}` : ackText || answer);
    const flushRender = () => {
        if (renderFrame) {
            cancelAnimationFrame(renderFrame);
            renderFrame = 0;
        }
        renderAnswer(answerBox, displayedText());
        log.scrollTop = log.scrollHeight;
    };
    const scheduleRender = () => {
        if (renderFrame) return;
        renderFrame = requestAnimationFrame(() => {
            renderFrame = 0;
            renderAnswer(answerBox, displayedText());
            log.scrollTop = log.scrollHeight;
        });
    };
    const say = text => {
        if (!text || !text.trim()) return;
        spokeAny = true;
        voice ??= speech = startSpeech(bubble);
        voice.say(text);
    };
    try {
        for await (const chunk of response.body.pipeThrough(new TextDecoderStream())) {
            const events = (pending + chunk).split(/\r?\n\r?\n/);
            pending = events.pop();
            for (const event of events) {
                const lines = event.split(/\r?\n/);
                const type = lines.find(line => line.startsWith("event:"))?.slice(6).trim();
                if (!["ack", "delta", "done", "cancelled", "error"].includes(type)) continue;
                const data = JSON.parse(lines.filter(line => line.startsWith("data:"))
                    .map(line => line.slice(5)).join("\n"));
                if (type === "error") throw new Error(data?.error?.message || data?.detail || "답변 생성 중 오류가 발생했습니다.");
                if (type === "cancelled") {
                    void voice?.finish();
                    return;
                }
                if (type === "done") {
                    const finalAnswer = data?.assistant_message?.content || data?.answer || "";
                    if (!finalAnswer) throw new Error("서버에서 빈 답변을 받았습니다.");
                    answer = finalAnswer;
                    flushRender();
                    const remaining = takeSentences(unspoken, true)[0];
                    if (remaining.length) {
                        remaining.forEach(say);
                    } else if (!spokeAny) {
                        say(finalAnswer);
                    }
                    void voice?.finish();
                    return;
                }
                if (type === "ack") {
                    ackText = data.text || "";
                    say(ackText);
                } else {
                    const text = data.text || "";
                    answer += text;
                    const [sentences, rest] = takeSentences(unspoken + text, false);
                    sentences.forEach(say);
                    unspoken = rest;
                }
                scheduleRender();
            }
        }
    } catch (error) {
        if (renderFrame) cancelAnimationFrame(renderFrame);
        voice?.stop();
        throw error;
    }
    if (renderFrame) cancelAnimationFrame(renderFrame);
    voice?.stop();
    throw new Error("응답을 끝까지 받지 못했습니다. 다시 시도해 주세요.");
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const content = input.value.trim();
    if (!content || send.disabled) return;
    prepareAnswerAudio();
    input.disabled = send.disabled = microphone.disabled = true;
    input.value = "";
    const user = addBubble("user", content);
    const reply = addBubble("assistant", "");
    const answerBox = document.createElement("div");
    answerBox.append(document.querySelector("#typing").content.firstElementChild.cloneNode(true));
    reply.append(answerBox);
    try {
        await readAnswer(content, reply, answerBox);
    } catch (error) {
        user.remove();
        reply.remove();
        input.value = content;
        await Swal.fire({ icon: "error", title: "답변을 받지 못했어요", text: error.message, confirmButtonText: "확인" });
    } finally {
        input.disabled = send.disabled = microphone.disabled = false;
        input.focus();
    }
});
