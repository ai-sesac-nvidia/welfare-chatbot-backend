import { speechConfig } from "./speech-config.js";
import { createOutput } from "./pcm-output.js";

const limit = Math.min(95, speechConfig.chunkChars);
const playbackGain = 2; // 통화 음성만 약 +6 dB
const sentenceEnd = /(?<!\d)\.|(?<=\d)\.(?=\s)|[!?。！？…\n]/;
const streamLeadSeconds = 0.30;

// 한 답변 안에서 완성된 문장만 순서대로 합성하고, 도착하는 PCM을 바로 재생한다.
export function createSpeech(context, onStart, onFinish) {
    const request = new AbortController();
    const sources = new Set();
    let queue = Promise.resolve();
    let sent = 0;
    let nextTime = 0;
    let complete = false;
    let playbackError;
    let firstCaption;
    let firstAudio = true;
    let underruns = 0;
    let output;

    function getOutput() {
        // Select one playback path for the entire turn, even if registration
        // finishes after the first frame.
        if (output === undefined) {
            output = createOutput(context, onStart, () => {
                if (firstCaption !== undefined) console.debug("[통화] 첫 자막 → 음성 출력 (ms)",
                    Math.round(performance.now() - firstCaption));
            }, count => {
                console.debug("[통화] 음성 재생 버퍼 부족 횟수", count);
                onFinish(playbackError);
            }, fail);
        }
        return output;
    }

    function finishAudio() {
        if (output) {
            output.end();
            return;
        }
        if (!firstAudio) console.debug("[통화] 음성 재생 버퍼 부족 횟수", underruns);
        complete = true;
        if (!sources.size) onFinish(playbackError);
    }

    function streamFrame(frame, header) {
        if (request.signal.aborted) return;
        if (frame === "ack") return;
        if (frame === "caption") {
            firstCaption ??= performance.now();
            return;
        }
        if (frame === "end") {
            finishAudio();
            return;
        }
        if (frame === "error") {
            playbackError = new Error("TTS unavailable");
            return;
        }
        const rate = header?.rate;
        if (!Number.isInteger(rate) || rate < 8000 || rate > 192000 ||
            !frame.byteLength || frame.byteLength % 2) throw new Error("Invalid PCM");
        const report = firstAudio && !header.wait && !header.ack;
        const received = performance.now();
        play(new Uint8Array(frame), rate, !header.wait && !header.ack);
        if (report) {
            firstAudio = false;
            if (output) {
                console.debug("[통화] 첫 자막 → PCM 수신 (ms)", Math.round(received - firstCaption));
                return;
            }
            const start = nextTime - frame.byteLength / (2 * rate);
            console.debug("[통화] 첫 자막 기준 (ms)", {
                firstPCM: Math.round(received - firstCaption),
                scheduledPlayback: Math.round(performance.now() - firstCaption + (start - context.currentTime) * 1000),
            });
        }
    }

    function stop() {
        request.abort();
        output?.stop();
        for (const source of sources) {
            source.onended = null;
            source.stop();
            source.disconnect();
        }
        sources.clear();
    }

    function play(bytes, rate, live = false) {
        const count = bytes.byteLength / 2;
        const input = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        const sink = getOutput();
        const buffer = sink ? null : context.createBuffer(1, count, rate);
        const samples = sink ? new Float32Array(count) : buffer.getChannelData(0);
        for (let i = 0; i < count; i++) {
            const sample = input.getInt16(i * 2, true) / 32768 * playbackGain;
            // 큰 소리만 부드럽게 제한해 증폭 후에도 파형이 잘리지 않게 한다.
            const level = Math.abs(sample);
            samples[i] = level <= 0.8 ? sample
                : Math.sign(sample) * (0.8 + 0.2 * Math.tanh((level - 0.8) / 0.2));
        }

        if (sink) sink.write(samples, rate, !live);
        else schedule(buffer, live);
    }

    function schedule(buffer, live = false) {
        const source = context.createBufferSource();
        source.buffer = buffer;
        source.connect(context.destination);
        sources.add(source);
        source.onended = () => {
            sources.delete(source);
            source.disconnect();
            if (complete && !sources.size) onFinish(playbackError);
        };
        if (!nextTime) onStart();
        // 재생 장치와 모델의 샘플레이트가 달라도 Web Audio가 변환해 준다.
        const now = context.currentTime;
        let start = nextTime > now ? nextTime : now + 0.035;
        if (live && (firstAudio || nextTime <= now)) {
            // 대기 멘트가 남아 있으면 그 시간을 버퍼로 사용한다.
            // 연속된 조각에는 지연을 추가하지 않고, 버퍼가 비었을 때만 다시 확보한다.
            if (!firstAudio) underruns++;
            const lead = Math.min(0.6, streamLeadSeconds + underruns * 0.1);
            start = Math.max(nextTime, now + lead);
        }
        source.start(start);
        nextTime = start + buffer.duration;
    }

    async function synthesize(text, prompt = false) {
        if (request.signal.aborted) return;
        if (context.state !== "running") throw new Error("Audio playback unavailable");
        const response = await fetch("/tts", {
            method: "POST",
            headers: {"Content-Type": "application/json", "Accept": "audio/x-pcm"},
            body: JSON.stringify({text}),
            signal: request.signal,
        });
        const rate = Number(response.headers.get("X-Sample-Rate"));
        if (!response.ok || !response.body || response.headers.get("Content-Type") !== "audio/x-pcm" ||
            !Number.isInteger(rate) || rate < 8000 || rate > 192000) {
            await response.body?.cancel();
            throw new Error("Invalid TTS response");
        }

        // HTTP chunks can split 16-bit samples. Preserve the trailing byte.
        let carry;
        let received = false;
        for await (let bytes of response.body) {
            if (request.signal.aborted) return;
            if (!bytes.length) continue;
            if (carry !== undefined) {
                const joined = new Uint8Array(bytes.length + 1);
                joined[0] = carry;
                joined.set(bytes, 1);
                bytes = joined;
            }
            carry = bytes.length % 2 ? bytes.at(-1) : undefined;
            if (carry !== undefined) bytes = bytes.subarray(0, bytes.length - 1);
            if (!bytes.length) continue;
            play(bytes, rate, !prompt);
            firstAudio = false;
            received = true;
        }
        if (!received || carry !== undefined) throw new Error("Incomplete PCM stream");
    }

    function fail(error) {
        if (request.signal.aborted) return;
        stop();
        onFinish(error);
    }

    function push(answer, final, preResponse = false) {
        if (request.signal.aborted) return;
        let pending = answer.slice(sent);
        if (preResponse) {
            sent = answer.length;
            const text = pending.trim();
            if (text) {
                queue = queue.then(() => synthesize(text, true)).catch(() => {
                    // 선응답 합성만 실패한 경우 본답변은 계속 읽는다.
                    if (!request.signal.aborted) console.warn("선응답 음성 합성을 건너뜁니다.");
                });
            }
            return;
        }
        while (pending) {
            const boundary = pending.slice(0, limit).match(sentenceEnd);
            if (!boundary && !final && pending.length <= limit) break;
            let end = boundary ? boundary.index + 1 : pending.length;
            if (!boundary && pending.length > limit) {
                const comma = pending.lastIndexOf(", ", limit - 1) + 1;
                const space = pending.lastIndexOf(" ", limit);
                end = comma >= Math.floor(limit / 2) ? comma : space > 0 ? space : limit;
            }
            const text = pending.slice(0, end).trim();
            sent += end;
            pending = pending.slice(end);
            if (text && /[\p{L}\p{N}]/u.test(text)) {
                queue = queue.then(() => synthesize(text)).catch(fail);
            }
        }
        if (final) {
            queue.then(() => {
                if (request.signal.aborted) return;
                finishAudio();
            });
        }
    }

    async function greet() {
        try {
            // Do not hold up the conversation while a cold TTS worker is loading.
            for (let attempt = 0; attempt < 3 && !request.signal.aborted; attempt++) {
                const response = await fetch("/greeting.wav", {signal: request.signal});
                if (response.status === 202 && attempt < 2) {
                    await new Promise(resolve => setTimeout(resolve, 1000));
                    continue;
                }
                if (response.status !== 200) break;
                const buffer = await context.decodeAudioData(await response.arrayBuffer());
                if (!request.signal.aborted) schedule(buffer);
                break;
            }
        } catch {
            // The first utterance can still start immediately if greeting audio is unavailable.
        } finally {
            complete = true;
            if (!request.signal.aborted && !sources.size) onFinish();
        }
    }

    return {push, stop, greet, streamFrame};
}

