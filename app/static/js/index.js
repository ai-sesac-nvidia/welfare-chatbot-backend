import { createVoiceInput } from "./voice.js";
import { chooseMode, createCall } from "./call.js";

const form = document.querySelector("#composer");
const input = document.querySelector("#prompt");
const send = form.querySelector('button[type="submit"]');
const mic = document.querySelector("#voice-input");
const log = document.querySelector("#messages");
const newChat = document.querySelector("#new-chat");
const startCall = document.querySelector("#start-call");
const threadKey = "moduro.conversationId";
let threadId = sessionStorage.getItem(threadKey);
let queue = Promise.resolve();
let activeTurn = null;
const voice = createVoiceInput(mic, document.querySelector("#voice-status"), enqueueTurn,
    (state, message) => call.onMic(state, message));
const call = createCall(voice, () => activeTurn?.cancel());
startCall.addEventListener("click", call.open);

function setLoading(loading) {
    input.disabled = send.disabled = mic.disabled = newChat.disabled = startCall.disabled = loading;
}

function addBubble(role, text) {
    const bubble = document.createElement("div");
    const colors = role === "user" ? "self-end rounded-br-sm bg-indigo-900 text-white"
                                                                 : "self-start rounded-bl-sm bg-zinc-100 text-zinc-800";
    bubble.className = "max-w-[85%] whitespace-pre-wrap wrap-anywhere rounded-2xl px-4 py-2.5 text-[15px] leading-relaxed " + colors;
    bubble.textContent = text;
    log.append(bubble);
    log.scrollTop = log.scrollHeight;
    return bubble;
}

async function ensureSession() {
    const current = await fetch("/api/v1/sessions/current", {cache: "no-store"});
    if (current.ok) return;
    if (current.status !== 404 || !(await fetch("/api/v1/sessions", {method: "POST"})).ok) {
        throw new Error("채팅 세션을 열지 못했습니다.");
    }
}

async function openChat() {
    setLoading(true);
    log.replaceChildren();
    try {
        await ensureSession();
        if (threadId) {
            const response = await fetch("/chat", {
                headers: {"X-Thread-ID": threadId},
                cache: "no-store",
            });
            if (response.status === 404 || response.status === 401) {
                threadId = null;
            } else {
                if (!response.ok) throw new Error("대화를 불러오지 못했습니다.");
                for (const {role, content} of await response.json()) {
                    const bubble = addBubble(role, content);
                    if (role === "assistant") renderAnswer(bubble, content);
                }
            }
        }
        if (!threadId) {
            const response = await fetch("/api/v1/conversations", {method: "POST"});
            if (!response.ok) throw new Error("대화를 시작하지 못했습니다.");
            threadId = (await response.json()).id;
            sessionStorage.setItem(threadKey, threadId);
        }
        if (!log.childElementCount) {
            addBubble("assistant", "안녕하세요, AI Assistant 입니다. 무엇을 도와드릴까요?");
        }
        setLoading(false);
    } catch {
        addBubble("assistant", "대화를 불러오지 못했습니다. 새로고침하거나 새 대화를 시작해 주세요.");
        newChat.disabled = false;
    }
}

newChat.addEventListener("click", async () => {
    voice.stop();
    threadId = null;
    input.value = "";
    await openChat();
    input.focus();
});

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

function readCallSocket(message, conversation, bubble, notify, active) {
    return new Promise((resolve, reject) => {
        const url = new URL("/call/stream", location.href);
        url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
        const socket = new WebSocket(url);
        socket.binaryType = "arraybuffer";
        let sent = false;
        let answer = "";
        let header;
        let done = false;
        let closed = false;
        const finish = (value, error) => {
            if (closed) return;
            closed = true;
            clearTimeout(timer);
            active.closeSocket = null;
            socket.close();
            if (error && !done) reject(error);
            else resolve(done && error ? answer : value);
        };
        // Only retry over HTTP before sending the prompt, to avoid duplicate turns.
        const timer = setTimeout(() => finish(undefined), 3000);
        active.closeSocket = () => finish(null);
        socket.onopen = () => {
            if (closed) return;
            clearTimeout(timer);
            socket.send(JSON.stringify({thread_id: conversation, message}));
            sent = true;
        };
        socket.onclose = () => finish(undefined, sent ? new Error("통화 연결이 종료되었습니다.") : null);
        socket.onmessage = ({data}) => {
            if (closed) return;
            try {
                if (data instanceof ArrayBuffer) {
                    notify("stream", data, header);
                    return;
                }
                const part = JSON.parse(data);
                if (part.error) throw new Error(part.error);
                if (part.rate) header = part;
                if (part.audio_error) notify("stream", "error");
                if (part.finished) {
                    if (!done) throw new Error("답변을 끝까지 받지 못했습니다.");
                    finish(answer);
                } else if (part.pre_response) {
                    notify("stream", "ack");
                    notify("pre_response", part.message.content);
                } else if (part.message || part.done) {
                    done = Boolean(part.done);
                    answer = done ? part.answer || answer : answer + part.message.content;
                    renderAnswer(bubble, answer);
                    log.scrollTop = log.scrollHeight;
                    notify("stream", "caption");
                    notify("answering", bubble.textContent);
                }
            } catch (error) {
                finish(null, error);
            }
        };
    });
}

async function readAnswer(message, bubble, notifyCall) {
    const conversation = threadId;
    let messageId;
    let interrupted = false;
    let cancellation;
    const active = {
        cancel() {
            interrupted = true;
            active.closeSocket?.();
            if (messageId && !cancellation) {
                cancellation = fetch(`/api/v1/conversations/${conversation}/messages/${messageId}/cancel`, {
                    method: "POST",
                }).catch(() => {});
            }
        },
    };
    activeTurn = active;
    try {
        if (notifyCall?.("canStream") && window.WebSocket) {
            const result = await readCallSocket(message, conversation, bubble, notifyCall, active);
            if (result !== undefined || interrupted) return result ?? null;
        }
        const response = await fetch("/chat", {
            method: "POST",
            headers: {"Content-Type": "application/json", "X-Thread-ID": conversation},
            body: JSON.stringify({message, call_mode: Boolean(notifyCall)}),
        });
        if (!response.ok || !response.body) {
            const error = await response.json().catch(() => ({}));
            throw new Error(typeof error.detail === "string" ? error.detail : "채팅 서버에 연결할 수 없습니다.");
        }

        let pending = "";
        let ack = "";
        let answer = "";
        for await (const chunk of response.body.pipeThrough(new TextDecoderStream())) {
            const lines = (pending + chunk).split("\n");
            pending = lines.pop();
            let updated = false;
            for (const line of lines) {
                if (!line.trim()) continue;
                const part = JSON.parse(line);
                if (part.message_id) {
                    messageId = part.message_id;
                    if (interrupted) active.cancel();
                }
                if (interrupted) {
                    if (cancellation) {
                        await cancellation;
                        return null;
                    }
                    continue;
                }
                if (part.error) throw new Error(part.error);
                if (part.done) {
                    const final = part.answer || answer;
                    renderAnswer(bubble, final);
                    log.scrollTop = log.scrollHeight;
                    return ack + (final.startsWith(answer) ? final : answer || final);
                }
                if (part.pre_response && part.message?.content) {
                    ack += part.message.content + "\n";
                    notifyCall?.("pre_response", ack.trimEnd(), ack);
                } else if (part.message?.content) {
                    answer += part.message.content;
                    updated = true;
                }
            }
            if (updated) {
                renderAnswer(bubble, answer);
                log.scrollTop = log.scrollHeight;
                notifyCall?.("answering", bubble.textContent, ack + answer);
            }
        }
        if (interrupted) return null;
        throw new Error("응답을 끝까지 받지 못했습니다. 다시 시도해 주세요.");
    } finally {
        if (activeTurn === active) activeTurn = null;
    }
}

function enqueueTurn(source) {
    const notifyCall = call.beginTurn();
    const user = addBubble("user", typeof source === "string" ? source : "음성 인식 중…");
    const reply = addBubble("assistant", "답변 대기 중…");
    newChat.disabled = true;

    // 음성 인식은 즉시 시작하되, 채팅 요청은 발화와 입력이 들어온 순서대로 보낸다.
    const ready = Promise.resolve(source).then(text => {
        user.textContent = text;
        notifyCall?.("thinking", text);
        return text;
    }).catch(error => {
        user.remove();
        reply.textContent = error.message;
        notifyCall?.("error", error.message);
        return null;
    });

    const turn = queue.then(async () => {
        const text = await ready;
        if (!text) return;
        reply.replaceChildren(document.querySelector("#typing").content.cloneNode(true));
        try {
            const answer = await readAnswer(text, reply, notifyCall);
            if (answer === null) {
                if (reply.querySelector('[role="status"]')) reply.remove();
            } else {
                notifyCall?.("done", reply.textContent, answer);
            }
        } catch (error) {
            notifyCall?.("error", error.message);
            reply.textContent = error.message + " ";
            const retry = document.createElement("button");
            retry.className = "cursor-pointer font-medium text-indigo-900 underline";
            retry.textContent = "다시 보내기";
            retry.onclick = () => {
                user.remove();
                reply.remove();
                enqueueTurn(text);
            };
            reply.append(retry);
        }
    }).finally(() => {
        if (queue === turn) newChat.disabled = false;
    });
    queue = turn;
}

form.addEventListener("submit", event => {
    event.preventDefault();
    const content = input.value.trim();
    if (!content || input.disabled) return;
    input.value = "";
    enqueueTurn(content);
    input.focus();
});

const [mode] = await Promise.all([chooseMode(call.prepareAudio), openChat()]);
if (mode === "call" && !startCall.disabled) call.open();
else input.focus();
