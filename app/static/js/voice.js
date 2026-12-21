import { speechConfig } from "./speech-config.js";

const assets = new URL("../vendor/silero/", import.meta.url).href;
const tooLong = `한 번에 ${speechConfig.maxSeconds}초 이내로 말씀해 주세요.`;

async function transcribe(audio) {
    const response = await fetch("/transcribe", {
        method: "POST",
        headers: {"Content-Type": "audio/wav"},
        body: window.vad.utils.encodeWAV(audio, 1, speechConfig.sampleRate, 1, 16),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok || !result.text?.trim()) {
        throw new Error(result.detail || "음성을 인식하지 못했습니다. 다시 말씀해 주세요.");
    }
    return result.text.trim();
}

export function createVoiceInput(button, status, enqueueTurn, onState) {
    const icon = button.querySelector("i");
    const idleTitle = button.title;
    const listening = "듣고 있어요. 말을 마치면 자동으로 전송됩니다.";
    let active = null;

    function update(state, message) {
        status.textContent = message;
        onState(state, message);
    }

    function stop(message = "") {
        const session = active;
        active = null;
        clearTimeout(session?.limit);
        session?.stream?.getTracks().forEach(track => track.stop());
        session?.detector?.destroy().catch(console.warn);
        button.setAttribute("aria-pressed", "false");
        button.title = idleTitle;
        icon.className = "fa-solid fa-microphone";
        update("off", message);
    }

    async function start() {
        if (active) return;
        if (!navigator.mediaDevices?.getUserMedia) {
            stop("마이크를 사용하려면 localhost 또는 HTTPS로 접속해 주세요.");
            return;
        }
        const session = {};
        active = session;
        button.setAttribute("aria-pressed", "true");
        button.title = "마이크 끄기";
        icon.className = "fa-solid fa-stop";
        update("starting", "마이크 준비 중…");
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                audio: {channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true},
            });
            if (active !== session) {
                stream.getTracks().forEach(track => track.stop());
                return;
            }
            session.stream = stream;
            stream.getAudioTracks()[0].onended = () => {
                if (active === session) stop("마이크 연결이 끊겼습니다.");
            };
            session.detector = await window.vad.MicVAD.new({
                model: "v6",
                baseAssetPath: assets,
                onnxWASMBasePath: assets,
                getStream: async () => stream,
                redemptionMs: speechConfig.silenceMs,
                minSpeechMs: speechConfig.minSpeechMs,
                preSpeechPadMs: speechConfig.preSpeechMs,
                submitUserSpeechOnPause: false,
                onSpeechRealStart() {
                    // 재생 중에도 같은 마이크를 유지하고 Silero가 발화를 확인하면 끼어든다.
                    if (active !== session) return;
                    update("hearing", "말씀을 듣고 있어요…");
                    session.limit = setTimeout(() => {
                        if (active === session) stop(tooLong);
                    }, speechConfig.maxSeconds * 1000);
                },
                onSpeechEnd(audio) {
                    if (active !== session) return;
                    clearTimeout(session.limit);
                    if (audio.length > speechConfig.sampleRate * speechConfig.maxSeconds) {
                        stop(tooLong);
                        return;
                    }
                    update("listening", listening);
                    enqueueTurn(transcribe(audio));
                },
            });
            if (active !== session) {
                await session.detector.destroy();
                return;
            }
            update("listening", listening);
        } catch (error) {
            if (active !== session) return;
            const messages = {
                NotAllowedError: "브라우저에서 마이크 사용을 허용해 주세요.",
                NotFoundError: "연결된 마이크를 찾을 수 없습니다.",
                NotReadableError: "마이크가 다른 프로그램에서 사용 중인지 확인해 주세요.",
            };
            stop(messages[error.name] || "음성 입력을 시작하지 못했습니다. 다시 시도해 주세요.");
        }
    }

    button.addEventListener("click", () => active ? stop() : start());
    window.addEventListener("pagehide", () => stop());
    document.addEventListener("visibilitychange", () => {
        if (document.hidden && active) stop();
    });
    return {start, stop};
}
