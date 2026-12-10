"""Procedural sound effects for the SRT-ML intro.
Events are written in v2 timeline seconds; an optional warp (old -> new time) moves them
when the animation is re-timed on the voice-over."""
import numpy as np, json, sys
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 48000
rng = np.random.default_rng(3)

def env_ad(n, a=0.005, shape=4.0):
    t = np.arange(n) / SR
    att = np.clip(t / max(a, 1e-4), 0, 1)
    dec = np.exp(-shape * t / (n / SR))
    return att * dec

def bp(x, lo, hi):
    sos = butter(2, [lo, hi], btype="band", fs=SR, output="sos")
    return sosfilt(sos, x)

def lp(x, f):
    return sosfilt(butter(2, f, btype="low", fs=SR, output="sos"), x)

def hp(x, f):
    return sosfilt(butter(2, f, btype="high", fs=SR, output="sos"), x)

def whoosh(d=0.55, lo=250, hi=3200, up=True):
    n = int(d * SR); x = rng.standard_normal(n)
    # sweep by cross-fading 6 band-passed copies
    bands = np.geomspace(lo, hi, 7)
    out = np.zeros(n); pos = np.linspace(0, 1, n) if up else np.linspace(1, 0, n)
    for i in range(6):
        y = bp(x, bands[i], bands[i + 1])
        w = np.clip(1 - np.abs(pos * 5 - i), 0, 1)
        out += y * w
    t = np.linspace(0, 1, n); e = np.sin(np.pi * t ** 0.8) ** 2
    return out * e * 0.5

def pop(f=900, d=0.10, g=1.0):
    n = int(d * SR); t = np.arange(n) / SR
    fr = f * (0.62 + 0.38 * np.exp(-t * 40))
    ph = 2 * np.pi * np.cumsum(fr) / SR
    return np.sin(ph) * env_ad(n, 0.002, 6) * 0.55 * g

def tick(f=2600, d=0.014, g=1.0):
    n = int(d * SR); t = np.arange(n) / SR
    return np.sin(2 * np.pi * f * t) * np.exp(-t * 380) * 0.35 * g

def chime(f=880, d=1.1, g=1.0, second=1.5):
    n = int(d * SR); t = np.arange(n) / SR
    def note(ff):
        return (np.sin(2 * np.pi * ff * t) + 0.35 * np.sin(2 * np.pi * 2.003 * ff * t) + 0.12 * np.sin(2 * np.pi * 3.01 * ff * t)) * np.exp(-t * 4.5)
    y = note(f) * 0.6
    off = int(0.085 * SR); y2 = note(f * second) * 0.5
    y[off:] += y2[: n - off]
    return y * env_ad(n, 0.003, 1.0) * 0.32 * g

def thud(d=0.8, g=1.0):
    n = int(d * SR); t = np.arange(n) / SR
    fr = 70 * np.exp(-t * 1.8) + 32
    y = np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t * 4)
    nz = lp(rng.standard_normal(n), 400) * np.exp(-t * 14) * 0.6
    return (y + nz) * 0.9 * g

def sweep(f0, f1, d=0.7, g=1.0):
    n = int(d * SR); t = np.linspace(0, 1, n)
    fr = f0 * (f1 / f0) ** t
    y = np.sin(2 * np.pi * np.cumsum(fr) / SR) + 0.3 * np.sin(4 * np.pi * np.cumsum(fr) / SR)
    return y * np.sin(np.pi * t) ** 1.5 * 0.22 * g

def keyclick(g=1.0):
    n = int(0.03 * SR); x = hp(rng.standard_normal(n), 2500)
    return x * env_ad(n, 0.0005, 9) * 0.35 * g

def strike(d=0.3, g=1.0):
    n = int(d * SR); x = bp(rng.standard_normal(n), 1800, 7000)
    t = np.linspace(0, 1, n)
    return x * np.sin(np.pi * t) ** 0.6 * np.exp(-t * 2) * 0.28 * g

def swell(d=2.2, g=1.0):
    n = int(d * SR); t = np.arange(n) / SR
    y = sum(np.sin(2 * np.pi * f * t + i) for i, f in enumerate([110, 110.6, 164.8, 220.4, 329.2]))
    e = np.clip(t / (d * 0.55), 0, 1) ** 2 * np.clip((d - t) / (d * 0.45), 0, 1) ** 1.2
    return lp(y, 1500) * e * 0.08 * g

def blip(g=1.0):
    f = rng.uniform(1300, 2600)
    return tick(f, 0.03, g) * 0.8

def rumble(d=2.2, g=1.0):
    n = int(d * SR); t = np.linspace(0, 1, n)
    x = lp(rng.standard_normal(n), 220) * (t ** 2) * 0.9
    s = np.sin(2 * np.pi * np.cumsum(60 + 40 * t) / SR) * t ** 2 * 0.3
    return (x + s) * g

# ---------- event list (v2 timeline, seconds) : (time, sound, pan) ----------
E = []
def add(t, snd, pan=0.0): E.append((t, snd, pan))
def ticks(a, b, n, f=2600, g=0.7):
    for i in range(n): add(a + (b - a) * i / max(1, n - 1), tick(f, g=g))

add(0.15, swell(2.6, 1.2)); add(0.25, pop(520, 0.16, 0.5)); add(3.2, whoosh(0.8, 200, 2400, False) * 0.7)
# scene 1
add(4.3, sweep(180, 360, 1.2, 0.8), -0.4); ticks(4.35, 5.55, 14, 2400, 0.45)
add(8.0, whoosh(0.5) * 0.6, 0.1); ticks(8.45, 9.35, 10, 2500, 0.45)
add(12.0, whoosh(0.5) * 0.6, 0.4); ticks(12.45, 13.15, 7, 2700, 0.45); add(13.02, pop(300, 0.12, 0.9), 0.5)
# scene 2
add(16.0, whoosh(0.9, 200, 2600) * 0.7, 0.3); add(17.8, strike(0.5, 1.2), -0.4); add(18.35, pop(760, 0.12), -0.4)
ticks(18.85, 19.55, 6, 2300, 0.4); add(19.6, whoosh(0.6, 300, 2000, False) * 0.5, 0.1)
add(20.6, whoosh(1.1, 250, 3000) * 0.8, 0.0)
ticks(24.65, 25.95, 14, 2200, 0.4); add(25.0, pop(980, 0.1, 0.8), 0.6); ticks(25.45, 26.75, 10, 2500, 0.4)
add(26.55, pop(420, 0.1, 0.9), 0.6); add(26.9, chime(784, 1.2, 1.0), 0.5); add(28.6, chime(1046, 1.0, 0.5, 1.26), -0.1)
# W
add(31.5, whoosh(1.0, 220, 2500) * 0.6, -0.2)
add(32.6, sweep(220, 440, 0.9, 0.5), -0.5); add(36.6, sweep(260, 520, 0.8, 0.45), -0.2)
add(38.2, sweep(330, 150, 0.9, 0.5), 0.2); add(40.6, sweep(220, 330, 0.8, 0.5), 0.5); add(41.6, chime(880, 1.3, 0.7), 0.5)
# N
add(44.1, whoosh(0.7, 300, 2200, False) * 0.5); add(44.6, whoosh(1.0, 220, 2600) * 0.6)
add(46.0, pop(880, 0.12), 0.6); add(48.2, pop(620, 0.1, 0.7))
for k in range(3): add(49.0 + k * 0.2, keyclick(0.55))
add(50.6, strike(0.35, 1.3), -0.1); add(50.9, pop(260, 0.14, 1.0), 0.3)
for i, tt in enumerate([51.3, 51.6, 51.9]): add(tt, pop(700 + 120 * i, 0.09, 0.7), -0.3 + 0.3 * i)
for i, (tt, side) in enumerate([(53.0, -1), (53.9, 1), (54.8, -1), (55.7, 1)]):
    add(tt, whoosh(0.5, 600, 3500) * 0.35, side * 0.6); add(tt + 0.55, pop(640 if side < 0 else 820, 0.08, 0.6), side * 0.3)
add(59.2, whoosh(0.9, 200, 2600) * 0.6)
# B (question)
add(60.6, pop(520, 0.16, 0.9)); add(61.2, whoosh(0.7, 300, 2400) * 0.5)
add(62.2, rumble(2.2, 0.9), 0.5); add(63.2, chime(988, 0.9, 0.6, 1.33), -0.5); add(64.4, thud(0.9, 0.5), 0.5)
add(65.2, pop(440, 0.2, 0.5))
for i, tt in enumerate([67.8, 68.4, 69.0]): add(tt, pop(600 + 110 * i, 0.09, 0.7), -0.5 + 0.35 * i)
add(70.0, chime(784, 1.2, 0.9), 0.4); add(72.4, whoosh(0.9, 220, 2600) * 0.6, -0.3)
# chart & macro
add(73.5, sweep(300, 600, 3.7, 0.35), 0.0)
for tt in [73.77, 75.55, 76.62]: add(tt, pop(330, 0.2, 0.5))
add(77.8, whoosh(0.9, 300, 2400, False) * 0.5)
for i in range(51): add(78.2 + rng.uniform(0, 0.8), blip(0.35), rng.uniform(-0.8, 0.2))
ticks(79.2, 83.0, 41, 3000, 0.28)
add(83.9, whoosh(0.8, 400, 3500) * 0.5)
for i in range(90): add(85.2 + i * 0.014 + 0.75, blip(0.3), 0.1)
add(86.4, chime(659, 1.1, 0.8, 1.5))
for i in range(4): add(86.7 + i * 0.28, tick(2000 + 200 * i, 0.03, 0.8), 0.6)
# deciles
for i in range(10): add(88.6 + i * 0.05, pop(500 + 30 * i, 0.06, 0.35), -0.6 + 0.12 * i)
order = list(range(50))
for k in range(50): add(89.2 + k * 0.04 + 0.75, tick(1800 + rng.uniform(-200, 200), 0.02, 0.5), 0.5)
ticks(91.2, 92.4, 18, 2800, 0.45); add(91.25, pop(380, 0.2, 1.0), 0.6); add(92.4, chime(880, 1.2, 0.8, 1.5), 0.6)
# D pricer
add(94.0, whoosh(0.9, 250, 2500) * 0.6, -0.4); add(95.0, whoosh(0.4, 600, 3000) * 0.35, -0.2); add(95.1, pop(560, 0.1, 0.7))
add(95.4, whoosh(2.2, 300, 3800) * 0.4); ticks(95.2, 97.4, 22, 2900, 0.3)
add(98.0, whoosh(0.4, 600, 3000) * 0.35, 0.3)
for i in range(21): add(98.4 + i * 0.05, tick(900 + i * 60, 0.04, 0.5), 0.5)
add(99.4, thud(0.5, 0.35), 0.8)
for i, tt in enumerate([99.0, 99.4, 99.8]): add(tt, pop(620 + 100 * i, 0.09, 0.6), -0.2 + 0.3 * i)
k = 0; tt = 100.2
while tt < 102.0: add(tt, tick(1500 if k % 2 else 1100, 0.025, 0.6), 0.6); tt += 0.36; k += 1
add(102.0, chime(784, 1.2, 0.8), 0.6)
# E your turn
add(102.4, whoosh(0.7, 300, 2200, False) * 0.5); add(102.8, whoosh(1.0, 220, 2800) * 0.6, -0.5); add(102.9, whoosh(1.0, 220, 2800) * 0.6, 0.5)
add(104.5, pop(520, 0.2, 1.0)); add(104.6, chime(659, 1.4, 0.6, 1.5))
add(106.8, swell(3.2, 0.9)); add(106.8, chime(523, 1.6, 0.6, 1.5))

def render(total, warp=None, out="sfx.wav"):
    n = int(total * SR) + SR
    mix = np.zeros((n, 2))
    for t, s, pan in E:
        tn = warp(t) if warp else t
        i = int(tn * SR)
        if i < 0 or i >= n: continue
        m = min(len(s), n - i)
        l = np.sqrt((1 - pan) / 2); r = np.sqrt((1 + pan) / 2)
        mix[i:i + m, 0] += s[:m] * l; mix[i:i + m, 1] += s[:m] * r
    peak = np.abs(mix).max()
    mix *= 0.45 / peak  # SFX peak about -7 dBFS before voice
    wavfile.write(out, SR, (mix * 32767).astype(np.int16))
    return out

if __name__ == "__main__":
    render(float(sys.argv[1]) if len(sys.argv) > 1 else 110.2)
    print("ok", len(E), "events")
