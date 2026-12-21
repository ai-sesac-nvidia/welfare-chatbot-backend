import { createSpeech } from "./tts.js";
import { prepareOutput } from "./pcm-output.js";

export async function chooseMode(prepareAudio) {
    const result = await window.Swal.fire({
        title: "어떤 방식으로 대화할까요?",
        imageUrl: document.querySelector("#call-name img").src,
        imageAlt: "Moduro",
        imageWidth: 52,
        imageHeight: 52,
        showDenyButton: true,
        preConfirm: prepareAudio,
        confirmButtonText: '<i class="fa-solid fa-phone" aria-hidden="true"></i>통화로 진행<small>말로 대화하기</small>',
        denyButtonText: '<i class="fa-solid fa-comment-dots" aria-hidden="true"></i>챗봇으로 진행<small>글로 대화하기</small>',
        customClass: {
            container: "mode-picker",
            confirmButton: "mode-option mode-call",
            denyButton: "mode-option",
        },
        backdrop: "rgba(22, 25, 57, .32)",
        buttonsStyling: false,
        allowOutsideClick: false,
        heightAuto: false,
        returnFocus: false,
    });
    return result.isConfirmed ? "call" : "chat";
}

export function createCall(voice, interruptTurn) {
    const dialog = document.querySelector("#call-dialog");
    const timer = document.querySelector("#call-duration");
    const status = document.querySelector("#call-state");
    const caption = document.querySelector("#call-caption");
    const mic = document.querySelector("#call-mic");
    const speaker = document.querySelector("#call-speaker");
    let context = null;
    let micState = "off";
    let micError = "";
    let interval;
    let turnId = 0;
    let phase = "";
    let reading = null;
    const canSpeak = Boolean(window.AudioContext);
    let sound = canSpeak;
    let playbackError = false;

    // 모바일 브라우저에서도 통화 버튼을 누르는 시점에 오디오를 활성화한다.
    function prepareAudio() {
        if (!canSpeak || !sound) return;
        try {
            context ??= new AudioContext();
            prepareOutput(context);
            if (context.state !== "running") context.resume().catch(() => {});
        } catch {
            sound = false;
            playbackError = true;
        }
    }

    function update() {
        const state = phase || micState;
        dialog.dataset.state = state;
        const label = {
            starting: "마이크 연결 중…",
            listening: playbackError ? "음성 재생 실패 · 자막으로 진행" : "듣고 있어요",
            hearing: "말씀을 듣고 있어요",
            transcribing: "음성 인식 중…",
            thinking: "답변을 준비하고 있어요",
            answering: "답변 중…",
            synthesizing: "답변 음성을 준비하고 있어요",
            reading: "답변을 읽고 있어요",
            off: micError ? "마이크를 확인해 주세요" : "마이크가 꺼져 있어요",
        }[state];
        if (status.textContent !== label) status.textContent = label;
        const muted = micState === "off";
        mic.setAttribute("aria-pressed", String(!muted));
        mic.querySelector("i").className = muted ? "fa-solid fa-microphone-slash" : "fa-solid fa-microphone";
        mic.querySelector("span").textContent = muted ? "마이크 켜기" : "마이크 끄기";
        speaker.setAttribute("aria-pressed", String(sound));
        speaker.querySelector("i").className = sound ? "fa-solid fa-volume-high" : "fa-solid fa-volume-xmark";
        speaker.disabled = !canSpeak;
        speaker.querySelector("span").textContent = !canSpeak ? "자막만" : sound ? "소리 끄기" : "소리 켜기";
        speaker.title = canSpeak ? "" : "이 브라우저에서는 자막으로 답변을 표시합니다.";
    }

    function showCaption(text) {
        caption.textContent = text;
        caption.scrollTop = 0;
    }

    function onMic(state, message) {
        if (!dialog.open) return;
        micState = state;
        micError = state === "off" ? message : "";
        if (micError) {
            stopReading();
            showCaption(micError);
        }
        if (state === "listening" && !interval) {
            const started = Date.now();
            interval = setInterval(() => {
                const seconds = Math.floor((Date.now() - started) / 1000);
                timer.textContent = [Math.floor(seconds / 60), seconds % 60]
                    .map(n => String(n).padStart(2, "0")).join(":");
            }, 1000);
            if (sound && context) {
                showCaption(dialog.dataset.greeting);
                phase = "synthesizing";
                void startReading().greet();
            }
        }
        if (state === "hearing") {
            // 이전 답변의 늦은 조각이 재생을 다시 시작하지 않도록 먼저 무효화한다.
            turnId++;
            interruptTurn();
            stopReading();
            phase = "";
            showCaption("말을 마치면 자동으로 전송됩니다.");
        }
        update();
    }

    function stopReading() {
        if (!reading) return;
        reading.stop();
        reading = null;
        phase = "";
        update();
    }

    function startReading() {
        const player = createSpeech(context, () => {
            if (reading !== player) return;
            phase = "reading";
            update();
        }, error => {
            if (reading !== player) return;
            reading = null;
            phase = "";
            if (error) {
                sound = false;
                playbackError = true;
            }
            update();
        });
        reading = player;
        return player;
    }

    function beginTurn() {
        if (!dialog.open) return;
        stopReading();
        const id = ++turnId;
        let player = null;
        phase = "transcribing";
        showCaption("");
        update();
        let streaming = false;
        return (stage, text, raw = text) => {
            if (!dialog.open || id !== turnId) return;
            if (stage === "canStream") return sound && Boolean(context);
            if (stage === "stream") {
                streaming = true;
                if (sound && context) {
                    player ??= startReading();
                    if (player === reading) player.streamFrame(text, raw);
                }
                return;
            }
            if (stage === "pre_response" || stage === "answering" || stage === "done") {
                const atBottom = caption.scrollHeight - caption.scrollTop - caption.clientHeight < 12;
                caption.textContent = text;
                if (atBottom) caption.scrollTop = caption.scrollHeight;
                if (sound && context && !streaming) {
                    player ??= startReading();
                    if (player === reading) player.push(raw, stage === "done", stage === "pre_response");
                }
                if (phase !== "reading") {
                    phase = stage === "done" ? (reading ? "synthesizing" : "") : "answering";
                }
                if (streaming && stage === "done" && player && player === reading) player.streamFrame("end");
            } else {
                if (stage === "error") stopReading();
                phase = stage === "error" ? "" : stage;
                showCaption(text);
            }
            update();
        };
    }

    function open() {
        if (dialog.open) return;
        voice.stop();
        prepareAudio();
        timer.textContent = "00:00";
        showCaption("편하게 말씀해 주세요. 말을 마치면 자동으로 전송됩니다.");
        dialog.showModal();
        voice.start();
    }

    function hangUp() {
        if (!dialog.open) return;
        turnId++;
        interruptTurn();
        clearInterval(interval);
        interval = null;
        stopReading();
        context?.close().catch(() => {});
        context = null;
        phase = "";
        dialog.close();
        voice.stop();
        document.querySelector("#prompt").focus();
    }

    mic.addEventListener("click", () => {
        stopReading();
        if (micState === "off") {
            if (micError) showCaption("");
            voice.start();
        } else {
            voice.stop();
        }
    });
    speaker.addEventListener("click", () => {
        sound = !sound;
        playbackError = false;
        if (!sound) stopReading();
        else prepareAudio();
        update();
    });
    document.querySelector("#end-call").addEventListener("click", hangUp);
    dialog.addEventListener("cancel", event => {
        event.preventDefault();
        hangUp();
    });
    document.addEventListener("visibilitychange", () => {
        if (document.hidden) hangUp();
    });
    window.addEventListener("pagehide", hangUp);
    return {open, onMic, beginTurn, prepareAudio};
}
