// 도착한 PCM을 지터 버퍼(초기 500ms / 재개 200ms)로 안정화한 뒤, 오디오 스레드에서 끊김·클릭음 없이 재생한다.
class SpeechPlayback extends AudioWorkletProcessor {
    constructor() {
        super();
        this.chunks = [];
        this.offset = 0;
        this.bufferedSamples = 0;
        this.initialPrebufferSamples = Math.round(sampleRate * 0.50);
        this.resumePrebufferSamples = Math.round(sampleRate * 0.20);
        this.fadeSamples = Math.max(1, Math.round(sampleRate * 0.005));
        this.playing = false;
        this.hasStarted = false;
        this.flushing = false;
        this.fadeInRemaining = 0;
        this.pendingIdle = false;

        this.port.onmessage = (event) => {
            const type = event.data?.type;
            if (type === "clear") {
                this.chunks = [];
                this.offset = 0;
                this.bufferedSamples = 0;
                this.playing = false;
                this.hasStarted = false;
                this.flushing = false;
                this.fadeInRemaining = 0;
                this.pendingIdle = false;
                return;
            }
            if (type === "flush") {
                this.flushing = true;
                if (this.bufferedSamples > 0 && !this.playing) {
                    this.playing = true;
                    this.hasStarted = true;
                    this.fadeInRemaining = this.fadeSamples;
                }
                return;
            }
            const samples = event.data?.samples;
            if (samples?.length) {
                this.chunks.push(samples);
                this.bufferedSamples += samples.length;
                this.flushing = false;
                this.pendingIdle = true;
                const needed = this.hasStarted ? this.resumePrebufferSamples : this.initialPrebufferSamples;
                if (!this.playing && this.bufferedSamples >= needed) {
                    this.playing = true;
                    this.hasStarted = true;
                    this.fadeInRemaining = this.fadeSamples;
                }
            }
        };
    }

    process(_inputs, outputs) {
        const channel = outputs[0][0];
        if (!channel) return true;

        if (!this.playing) {
            channel.fill(0);
            return true;
        }

        let index = 0;
        while (index < channel.length && this.chunks.length) {
            const chunk = this.chunks[0];
            const count = Math.min(channel.length - index, chunk.length - this.offset);
            for (let n = 0; n < count; n++) {
                let sample = chunk[this.offset++] / 32768;
                if (this.fadeInRemaining > 0) {
                    const ramp = 1 - (this.fadeInRemaining / this.fadeSamples);
                    sample *= ramp;
                    this.fadeInRemaining--;
                }
                channel[index++] = sample;
            }
            this.bufferedSamples -= count;
            if (this.offset >= chunk.length) {
                this.chunks.shift();
                this.offset = 0;
            }
        }

        if (index < channel.length) {
            // 버퍼 끝에서 0으로 급락할 때 생기는 클릭음을 방지하기 위해 끝 샘플을 짧게 감쇠한다.
            if (index > 0) {
                const last = channel[index - 1];
                const decay = Math.min(channel.length - index, 32);
                for (let k = 0; k < decay; k++) {
                    channel[index + k] = last * (1 - (k + 1) / (decay + 1));
                }
                if (index + decay < channel.length) channel.fill(0, index + decay);
            } else {
                channel.fill(0);
            }
            this.playing = false;
            if (this.flushing && this.pendingIdle) {
                this.flushing = false;
                this.hasStarted = false;
                this.pendingIdle = false;
                this.port.postMessage({ type: "idle" });
            }
        }
        return true;
    }
}

registerProcessor("speech-playback", SpeechPlayback);
