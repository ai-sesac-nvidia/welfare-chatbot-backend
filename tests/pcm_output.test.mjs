import assert from "node:assert/strict";
import test from "node:test";
import {prepareOutput, createResampler} from "../app/static/js/pcm-output.js";

globalThis.document = {querySelector: () => ({textContent: '{"chunkChars":100}'})};
const {createSpeech} = await import("../app/static/js/tts.js");
globalThis.sampleRate = 8000;
let Processor;
globalThis.registerProcessor = (name, type) => {
    assert.equal(name, "call-pcm");
    Processor = type;
};
globalThis.AudioWorkletProcessor = class {
    constructor() { this.port = {}; }
};
await import("../app/static/js/pcm-worklet.js");

let node;
globalThis.AudioWorkletNode = class {
    constructor() {
        node = this;
        this.processor = new Processor();
        this.port = {
            postMessage: (data, transfer) => this.processor.port.onmessage({
                data: structuredClone(data, {transfer}),
            }),
            close() {},
        };
        this.processor.port.postMessage = data => this.port.onmessage?.({data});
    }
    connect() {}
    disconnect() { this.disconnected = true; }
    render(count) {
        const audio = new Float32Array(count);
        this.active = this.processor.process([], [[audio]]);
        return audio;
    }
};

async function setup() {
    const context = {sampleRate, audioWorklet: {async addModule() {}}};
    await prepareOutput(context);
    const events = [];
    const player = createSpeech(context, () => events.push("start"), error => {
        assert.equal(error, undefined);
        events.push("end");
    });
    player.streamFrame("caption");
    function send(count, level, wait = false) {
        player.streamFrame(new Int16Array(count).fill(level).buffer, {rate: sampleRate, wait});
    }
    return {player, events, send};
}

test("prompt and answer share a render block and finish only after draining", async () => {
    const {send, events, player} = await setup();
    send(100, 4096, true);
    send(3200, 8192);
    const block = node.render(128);
    assert.ok(block.slice(0, 100).every(x => x === 0.25));
    assert.ok(block.slice(100).every(x => x === 0.5));
    player.streamFrame("end");
    assert.deepEqual(events, ["start"]);
    node.render(3172);
    assert.deepEqual(events, ["start", "end"]);
    assert.ok(node.disconnected);
});

test("ring wraps repeatedly without losing samples under backpressure", async () => {
    const {send, events, player} = await setup();
    for (let i = 1; i <= 100; i++) send(1031, i);
    player.streamFrame("end");
    for (let i = 1; i <= 100; i++) {
        const block = node.render(1031);
        assert.ok(block.every(x => x === i / 16384));
    }
    assert.deepEqual(events, ["start", "end"]);
});

test("underflow waits for 500ms, end drains a short final fragment", async () => {
    const {send, player, events} = await setup();
    send(2399, 4096);
    assert.ok(node.render(128).every(x => x === 0));
    send(1, 4096);
    assert.equal(node.render(2401)[2399], 0.25);
    send(3999, 4096);
    assert.ok(node.render(128).every(x => x === 0));
    send(1, 4096);
    assert.equal(node.render(4001)[0], 0.25);
    send(50, 4096);
    player.streamFrame("end");
    assert.equal(node.render(128)[49], 0.25);
    assert.deepEqual(events, ["start", "end"]);
});

test("stop silences a long queued answer immediately", async () => {
    const {send, player, events} = await setup();
    send(50000, 4096);
    node.render(128);
    player.stop();
    send(5000, 4096);
    assert.ok(node.disconnected);
    assert.ok(node.render(128).every(x => x === 0));
    assert.equal(node.active, false);
    assert.deepEqual(events, ["start"]);
});

test("resampling is independent of transport boundaries", () => {
    const input = Float32Array.from({length: 48000}, (_, i) => Math.sin(i / 40));
    for (const [from, to] of [[48000, 44100], [16000, 48000], [48000, 48000]]) {
        const expected = createResampler(to)(input, from);
        const convert = createResampler(to);
        const actual = new Float32Array(expected.length);
        let index = 0;
        for (let start = 0; start < input.length; start += 391) {
            const part = convert(input.slice(start, start + 391), from);
            actual.set(part, index);
            index += part.length;
        }
        assert.equal(index, expected.length);
        assert.deepEqual(actual, expected);
    }
});
