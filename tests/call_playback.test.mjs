import assert from "node:assert/strict";
import test from "node:test";

globalThis.document = {querySelector: () => ({textContent: '{"chunkChars":100}'})};
const {createSpeech} = await import("../app/static/js/tts.js");

function setup() {
    const sources = [];
    let finished = 0;
    const context = {
        currentTime: 0,
        createBuffer: (_, count, rate) => ({
            duration: count / rate,
            getChannelData: () => new Float32Array(count),
        }),
        createBufferSource() {
            const node = {
                connect() {}, disconnect() {},
                start(time) { this.time = time; },
                stop() { this.stopped = true; },
            };
            sources.push(node);
            return node;
        },
    };
    const player = createSpeech(context, () => {}, () => finished++);
    player.streamFrame("ack");
    player.streamFrame(new ArrayBuffer(32000), {rate: 8000, wait: true});
    return {context, sources, player, finished: () => finished};
}

test("early answer follows the full two-second wait prompt without overlap", () => {
    const {context, sources, player, finished} = setup();
    context.currentTime = 0.25;
    player.streamFrame("caption");
    player.streamFrame(new ArrayBuffer(1600), {rate: 8000});
    player.streamFrame(new ArrayBuffer(1600), {rate: 8000});
    player.streamFrame("end");
    assert.equal(sources[0].stopped, undefined);
    assert.equal(sources[1].time, sources[0].time + 2);
    assert.equal(sources[2].time, sources[1].time + 0.1);
    sources[0].onended();
    assert.equal(finished(), 0);
    sources[1].onended();
    sources[2].onended();
    assert.equal(finished(), 1);
});

test("late answer gets a jitter buffer and interruption cancels queued audio", () => {
    const {context, sources, player, finished} = setup();
    context.currentTime = 3;
    sources[0].onended();
    assert.equal(finished(), 0);
    player.streamFrame("caption");
    player.streamFrame(new ArrayBuffer(1600), {rate: 8000});
    assert.equal(sources[1].time, 3.3);
    player.stop();
    player.streamFrame(new ArrayBuffer(1600), {rate: 8000});
    assert.equal(sources[1].stopped, true);
    assert.equal(sources.length, 2);
});

test("a late PCM frame stays contiguous, then a real underrun increases the buffer", () => {
    const {context, sources, player} = setup();
    context.currentTime = 3;
    sources[0].onended();
    player.streamFrame("caption");
    const frame = () => player.streamFrame(new ArrayBuffer(2560), {rate: 8000});
    frame();
    context.currentTime = 3.26;
    frame();
    assert.equal(sources[2].time, sources[1].time + 0.16);
    context.currentTime = 3.8;
    frame();
    assert.equal(sources[3].time, 4.2);
});

test("HTTP fallback requests and plays the entire sentence once", async t => {
    const sentence = "무릎 수술이시라면요, 최대 120만원 지원 받을 수 있어요";
    const requests = [];
    const {context, sources} = setup();
    context.state = "running";
    const player = createSpeech(context, () => {}, () => {});
    t.mock.method(globalThis, "fetch", async (_, options) => {
        requests.push(JSON.parse(options.body).text);
        return new Response(new Uint8Array(16000), {
            headers: {"Content-Type": "audio/x-pcm", "X-Sample-Rate": "8000"},
        });
    });
    for (let i = 1; i <= sentence.length; i++) player.push(sentence.slice(0, i), false);
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(requests, []);
    player.push(sentence + ".", false);
    player.push(sentence + ".", true);
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(requests, [sentence + "."]);
    assert.equal(sources.length, 2);
    assert.equal(sources[1].buffer.duration, 1);
});
