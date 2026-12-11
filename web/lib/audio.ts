"use client";

/** APHELION sound engine — pure WebAudio synthesis, no audio assets.

Everything is generated: engine rumble is filtered noise, thrusters are hisses,
UI is tiny oscillator ticks, the ambient drone is two detuned sines. The AudioContext
is created lazily on the first user gesture (browser autoplay policy) and the mute
state persists in localStorage.
*/

class SoundEngine {
  private ctx: AudioContext | null = null;
  private master: GainNode | null = null;
  private rumbleGain: GainNode | null = null;
  private hissGain: GainNode | null = null;
  private noiseBuf: AudioBuffer | null = null;
  private lastMain = false;
  private lastSide = 0;
  private unlocked = false;
  muted = false;

  constructor() {
    if (typeof window !== "undefined") {
      try {
        this.muted = localStorage.getItem("aph-sound-muted") === "1";
      } catch {
        /* private mode */
      }
    }
  }

  /** Create the audio graph on the first gesture. Safe to call repeatedly. */
  unlock(): boolean {
    if (typeof window === "undefined") return false;
    if (!this.ctx) {
      try {
        this.ctx = new AudioContext();
      } catch {
        return false;
      }
      const ctx = this.ctx;
      this.master = ctx.createGain();
      this.master.gain.value = this.muted ? 0 : 0.7;
      this.master.connect(ctx.destination);

      // shared pink-ish noise buffer
      const sr = ctx.sampleRate;
      const buf = ctx.createBuffer(1, sr * 2, sr);
      const d = buf.getChannelData(0);
      let last = 0;
      for (let i = 0; i < d.length; i++) {
        const w = Math.random() * 2 - 1;
        last = (last + 0.02 * w) / 1.02;
        d[i] = last * 3.2;
      }
      this.noiseBuf = buf;

      // main engine rumble: noise -> lowpass 130Hz -> gain
      const rSrc = ctx.createBufferSource();
      rSrc.buffer = buf;
      rSrc.loop = true;
      const rLp = ctx.createBiquadFilter();
      rLp.type = "lowpass";
      rLp.frequency.value = 130;
      rLp.Q.value = 0.7;
      this.rumbleGain = ctx.createGain();
      this.rumbleGain.gain.value = 0;
      rSrc.connect(rLp).connect(this.rumbleGain).connect(this.master);
      rSrc.start();

      // side thruster hiss: noise -> highpass 1600Hz -> gain
      const hSrc = ctx.createBufferSource();
      hSrc.buffer = buf;
      hSrc.loop = true;
      const hHp = ctx.createBiquadFilter();
      hHp.type = "highpass";
      hHp.frequency.value = 1600;
      this.hissGain = ctx.createGain();
      this.hissGain.gain.value = 0;
      hSrc.connect(hHp).connect(this.hissGain).connect(this.master);
      hSrc.start();

      // ambient space drone: two detuned sines, very quiet
      const drone = ctx.createGain();
      drone.gain.value = 0.045;
      drone.connect(this.master);
      for (const f of [52, 78.4]) {
        const o = ctx.createOscillator();
        o.type = "sine";
        o.frequency.value = f;
        const g = ctx.createGain();
        g.gain.value = 0.5;
        o.connect(g).connect(drone);
        o.start();
      }
      // slow LFO breathing on the drone
      const lfo = ctx.createOscillator();
      lfo.frequency.value = 0.08;
      const lfoGain = ctx.createGain();
      lfoGain.gain.value = 0.02;
      lfo.connect(lfoGain).connect(drone.gain);
      lfo.start();
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => undefined);
    }
    this.unlocked = true;
    return true;
  }

  /** Attach the one-time unlock listener (call once from a mounted component). */
  attachUnlock() {
    if (typeof window === "undefined" || this.unlocked) return;
    const onGesture = () => {
      this.unlock();
      window.removeEventListener("pointerdown", onGesture);
      window.removeEventListener("keydown", onGesture);
    };
    window.addEventListener("pointerdown", onGesture);
    window.addEventListener("keydown", onGesture);
  }

  // ---------------- continuous engine state ----------------
  setMain(on: boolean) {
    if (on === this.lastMain || !this.rumbleGain || !this.ctx) return;
    this.lastMain = on;
    const t = this.ctx.currentTime;
    this.rumbleGain.gain.setTargetAtTime(on ? 0.5 : 0, t, on ? 0.03 : 0.12);
  }

  setSide(dir: -1 | 0 | 1) {
    if (dir === this.lastSide || !this.hissGain || !this.ctx) return;
    this.lastSide = dir;
    const t = this.ctx.currentTime;
    this.hissGain.gain.setTargetAtTime(dir !== 0 ? 0.1 : 0, t, 0.02);
  }

  silenceEngines() {
    this.setMain(false);
    this.setSide(0);
  }

  // ---------------- one-shots ----------------
  private env(dur: number, vol: number, type: OscillatorType, f0: number, f1?: number) {
    if (!this.ctx || !this.master) return;
    const ctx = this.ctx;
    const t = ctx.currentTime;
    const o = ctx.createOscillator();
    o.type = type;
    o.frequency.setValueAtTime(f0, t);
    if (f1 !== undefined) o.frequency.exponentialRampToValueAtTime(Math.max(1, f1), t + dur);
    const g = ctx.createGain();
    g.gain.setValueAtTime(vol, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    o.connect(g).connect(this.master);
    o.start(t);
    o.stop(t + dur + 0.05);
  }

  private noiseBurst(dur: number, vol: number, type: BiquadFilterType, f0: number, f1?: number) {
    if (!this.ctx || !this.master || !this.noiseBuf) return;
    const ctx = this.ctx;
    const t = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuf;
    src.loop = true;
    const flt = ctx.createBiquadFilter();
    flt.type = type;
    flt.frequency.setValueAtTime(f0, t);
    if (f1 !== undefined) flt.frequency.exponentialRampToValueAtTime(Math.max(10, f1), t + dur);
    const g = ctx.createGain();
    g.gain.setValueAtTime(vol, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    src.connect(flt).connect(g).connect(this.master);
    src.start(t);
    src.stop(t + dur + 0.05);
  }

  tick() {
    this.env(0.03, 0.06, "square", 950, 700);
  }

  beep(freq = 880, dur = 0.07, vol = 0.12) {
    this.env(dur, vol, "triangle", freq);
  }

  thud() {
    this.env(0.28, 0.5, "sine", 66, 38);
    this.noiseBurst(0.14, 0.16, "lowpass", 260, 90);
  }

  chime() {
    this.env(0.12, 0.16, "triangle", 587);
    setTimeout(() => this.env(0.22, 0.16, "triangle", 880), 130);
    setTimeout(() => this.env(0.3, 0.12, "sine", 1174), 260);
  }

  crash() {
    this.noiseBurst(0.7, 0.55, "lowpass", 900, 60);
    this.env(0.55, 0.3, "sawtooth", 110, 24);
    setTimeout(() => this.env(0.4, 0.18, "sine", 55, 30), 60);
  }

  scrub() {
    this.env(0.018, 0.035, "square", 1400, 900);
  }

  // ---------------- mute ----------------
  toggleMute(): boolean {
    this.muted = !this.muted;
    if (this.master && this.ctx) {
      this.master.gain.setTargetAtTime(this.muted ? 0 : 0.7, this.ctx.currentTime, 0.05);
    }
    try {
      localStorage.setItem("aph-sound-muted", this.muted ? "1" : "0");
    } catch {
      /* ignore */
    }
    return this.muted;
  }
}

export const sound = new SoundEngine();
