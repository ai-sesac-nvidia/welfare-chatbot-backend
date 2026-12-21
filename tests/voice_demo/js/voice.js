const button = document.querySelector("#microphone");
const input = document.querySelector("#prompt");
const send = document.querySelector('#composer button[type="submit"]');
const status = document.querySelector("#voice-status");
let active = null;

function stopCapture(session) {
    if (!session.context) return;
    session.stream?.getTracks().forEach(track => {
        track.onended = null;
        track.stop();
    });
    session.source?.disconnect();
    session.recorder?.port.close();
    session.recorder?.disconnect();
    if (session.context.state !== "closed") session.context.close().catch(() => {});
    session.context = null;
}

function finish(session, message = "") {
    if (active !== session) return;
    active = null;
    stopCapture(session);
    session.socket?.close();
    button.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-label", "음성 입력");
    button.title = "음성 입력";
    send.disabled = input.disabled;
    status.textContent = message;
}

function insertTranscript(text) {
    const start = input.selectionStart;
    const end = input.selectionEnd;
    const before = /\S$/.test(input.value.slice(0, start)) ? " " : "";
    const after = /^\S/.test(input.value.slice(end)) ? " " : "";
    input.setRangeText(before + text + after, start, end, "end");
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.focus();
}

button.addEventListener("click", async () => {
    if (active) {
        finish(active, "음성 입력을 취소했습니다.");
        return;
    }
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
        status.textContent = "마이크 입력을 사용하려면 HTTPS 또는 localhost에서 열어 주세요.";
        return;
    }

    const session = {};
    active = session;
    send.disabled = true;
    button.setAttribute("aria-pressed", "true");
    button.setAttribute("aria-label", "음성 입력 취소");
    button.title = "음성 입력 취소";
    status.textContent = "마이크를 준비하고 있습니다.";
    try {
        const context = session.context = new AudioContext({ sampleRate: 16000 });
        await context.resume();
        if (active !== session) return;
        const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, sampleRate: 16000 } });
        if (active !== session) {
            stream.getTracks().forEach(track => track.stop());
            return;
        }
        session.stream = stream;
        stream.getAudioTracks()[0].onended = () => finish(session, "마이크 연결이 종료되었습니다.");
        await context.audioWorklet.addModule(new URL("./pcm-worklet.js", import.meta.url));
        if (active !== session) return;
        const source = session.source = context.createMediaStreamSource(stream);
        const recorder = session.recorder = new AudioWorkletNode(context, "voice-capture", {
            channelCount: 1, channelCountMode: "explicit", outputChannelCount: [1]
        });
        const url = new URL("/voice", location.href);
        url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
        const socket = session.socket = new WebSocket(url);
        recorder.port.onmessage = ({ data }) => {
            if (session.context && socket.readyState === WebSocket.OPEN) socket.send(data);
        };
        recorder.onprocessorerror = () => finish(session, "마이크 소리를 읽을 수 없습니다.");
        socket.onerror = socket.onclose = () => finish(session, "음성 인식 서버에 연결할 수 없습니다.");
        socket.onmessage = ({ data }) => {
            if (active !== session) return;
            const event = JSON.parse(data);
            switch (event.type) {
                case "ready":
                    source.connect(recorder).connect(context.destination);
                    status.textContent = "듣고 있어요. 말씀이 끝나거나 30초가 되면 자동으로 보냅니다.";
                    break;
                case "processing":
                    stopCapture(session);
                    status.textContent = "음성을 글자로 바꾸고 있습니다.";
                    break;
                case "result": {
                    const text = event.text.trim();
                    finish(session, text ? "" : "인식된 말이 없습니다. 다시 말씀해 주세요.");
                    if (text) {
                        insertTranscript(text);
                        send.form.requestSubmit(send);
                    }
                    break;
                }
                case "error":
                    finish(session, event.message || "음성 인식에 실패했습니다.");
                    break;
            }
        };
    } catch (error) {
        const message = error.name === "NotAllowedError"
            ? "브라우저에서 마이크 사용을 허용해 주세요."
            : "마이크를 열 수 없습니다. 장치 연결과 브라우저 설정을 확인해 주세요.";
        finish(session, message);
    }
});

window.addEventListener("pagehide", () => { if (active) finish(active); });
