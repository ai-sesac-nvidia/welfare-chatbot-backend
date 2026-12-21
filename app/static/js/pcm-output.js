const modules = new WeakMap();

// Load once per call. Keep the existing Web Audio path for insecure origins
// and browsers where worklet registration is unavailable.
export function prepareOutput(context) {
    if (!context.audioWorklet || !globalThis.AudioWorkletNode) return;
    if (!modules.has(context)) {
        const state = {ready: false};
        modules.set(context, state);
        state.loading = context.audioWorklet.addModule(new URL("./pcm-worklet.js", import.meta.url))
            .then(() => { state.ready = true; })
            .catch(() => console.warn("AudioWorklet을 불러오지 못해 기본 재생을 사용합니다."));
    }
    return modules.get(context).loading;
}

// Carry fractional sample positions across WebSocket frames. Most devices
// already run at the worker's 48 kHz and can bypass interpolation entirely.
export function createResampler(outputRate) {
    let previous = 0;
    let rate = 0;
    let phase = 0;
    return (input, inputRate) => {
        if (rate !== inputRate) {
            rate = inputRate;
            phase = 0;
            previous = input[0];
        }
        if (rate === outputRate) return input;
        const result = new Float32Array(Math.ceil((input.length * outputRate - phase) / rate));
        for (let i = 0; i < result.length; i++, phase += rate) {
            const index = Math.floor(phase / outputRate);
            const left = index ? input[index - 1] : previous;
            result[i] = left + (input[index] - left) * (phase % outputRate / outputRate);
        }
        phase -= input.length * outputRate;
        previous = input[input.length - 1];
        return result;
    };
}

export function createOutput(context, onStart, onAnswer, onEnd, onError) {
    if (!modules.get(context)?.ready) return null;
    let node;
    try {
        node = new AudioWorkletNode(context, "call-pcm", {
            numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [1],
        });
        node.connect(context.destination);
    } catch {
        return null;
    }
    const resample = createResampler(context.sampleRate);
    const pending = [];
    let available = context.sampleRate * 4;
    let ended = false;
    let closed = false;

    // Keep excess samples off the audio thread. The processor reports freed
    // space periodically, so even a long cached prompt cannot overwrite audio.
    function pump() {
        while (pending.length && available) {
            const item = pending[0];
            const count = Math.min(available, item.samples.length);
            const samples = count === item.samples.length ? item.samples : item.samples.slice(0, count);
            if (count === item.samples.length) pending.shift();
            else item.samples = item.samples.slice(count);
            available -= count;
            node.port.postMessage({samples, prompt: item.prompt}, [samples.buffer]);
        }
        if (ended && !pending.length) {
            node.port.postMessage({end: true});
            ended = false;
        }
    }

    function stop() {
        if (closed) return;
        closed = true;
        pending.length = 0;
        node.port.onmessage = null;
        node.onprocessorerror = null;
        node.port.postMessage({stop: true});
        node.disconnect();
        node.port.close();
    }
    node.onprocessorerror = () => onError(new Error("AudioWorklet playback failed"));
    node.port.onmessage = ({data}) => {
        if (closed) return;
        if (data.free) {
            available += data.free;
            pump();
        }
        if (data.start) onStart();
        if (data.answer) onAnswer();
        if (data.done) {
            stop();
            onEnd(data.underruns);
        }
    };
    return {
        write(input, rate, prompt) {
            const samples = resample(input, rate);
            if (samples.length) pending.push({samples, prompt});
            pump();
        },
        end() { ended = true; pump(); },
        stop,
    };
}
