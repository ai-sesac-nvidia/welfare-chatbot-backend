// One mono stream for the full turn. Only the processor owns the ring.
class CallPCM extends AudioWorkletProcessor {
    constructor() {
        super();
        this.ring = new Float32Array(sampleRate * 4);
        this.read = this.size = this.prompt = this.freed = this.underruns = 0;
        this.port.onmessage = ({data}) => {
            if (data.stop) { this.stopped = true; return; }
            if (data.end) { this.ended = true; return; }
            const {samples, prompt} = data;
            const pos = (this.read + this.size) % this.ring.length;
            const count = Math.min(samples.length, this.ring.length - pos);
            this.ring.set(samples.subarray(0, count), pos);
            if (count < samples.length) this.ring.set(samples.subarray(count));
            this.size += samples.length;
            if (prompt) this.prompt += samples.length;
        };
    }

    process(inputs, outputs) {
        if (this.stopped) return false;
        const out = outputs[0][0];
        out.fill(0);
        for (let i = 0; i < out.length; i++) {
            if (!this.size) {
                if (this.playing && !this.ended) {
                    this.playing = false;
                    this.underruns++;
                }
                break;
            }
            if (!this.prompt && !this.playing) {
                const threshold = sampleRate * (this.underruns ? Math.min(0.6, 0.4 + 0.1 * this.underruns) : 0.3);
                if (!this.ended && this.size < Math.round(threshold)) break;
                this.playing = true;
                if (!this.answered) {
                    this.answered = true;
                    this.port.postMessage({answer: true});
                }
            }
            if (!this.started) {
                this.started = true;
                this.port.postMessage({start: true});
            }
            out[i] = this.ring[this.read++];
            if (this.read === this.ring.length) this.read = 0;
            if (this.prompt) this.prompt--;
            this.size--;
            this.freed++;
        }
        if (this.freed >= 2048 || (!this.size && this.freed)) {
            this.port.postMessage({free: this.freed});
            this.freed = 0;
        }
        if (this.ended && !this.size) {
            this.port.postMessage({done: true, underruns: this.underruns});
            return false;
        }
        return true;
    }
}

registerProcessor("call-pcm", CallPCM);
