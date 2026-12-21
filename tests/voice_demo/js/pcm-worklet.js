class VoiceCapture extends AudioWorkletProcessor {
    constructor() {
        super();
        this.frame = new DataView(new ArrayBuffer(1024));
        this.offset = 0;
    }

    process(inputs) {
        const channel = inputs[0][0];
        if (!channel) return true;
        for (const sample of channel) {
            const value = Math.max(-1, Math.min(1, sample));
            this.frame.setInt16(this.offset, Math.round(value * (value < 0 ? 32768 : 32767)), true);
            this.offset += 2;
            if (this.offset === this.frame.byteLength) {
                const buffer = this.frame.buffer;
                this.port.postMessage(buffer, [buffer]);
                this.frame = new DataView(new ArrayBuffer(1024));
                this.offset = 0;
            }
        }
        return true;
    }
}

registerProcessor("voice-capture", VoiceCapture);
