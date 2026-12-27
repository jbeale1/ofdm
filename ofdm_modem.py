#!/usr/bin/env python3
"""Coded OFDM test modem for an audio path through FM radios.

  python ofdm_modem.py tx                         write ofdm_tx.wav and .json
  python ofdm_modem.py tx --mod qpsk --rate 1/2   slower, more robust
  python ofdm_modem.py tx --file data.bin         send a file
  python ofdm_modem.py rx recording.wav           decode (reads ofdm_tx.json)

Frame: silence, sync chirp, 4 training symbols, data symbols, silence.
FEC: K=7 convolutional code (soft Viterbi), interleaved over the whole
transmission, with a CRC-32 on every 256-byte block.
"""
import argparse
import base64
import json
import wave
import zlib
from pathlib import Path

import numpy as np

FS = 48000
NFFT = 512                        # 93.75 Hz subcarrier spacing
CP = 64                           # 1.33 ms cyclic prefix
SYM = NFFT + CP                   # 12 ms per symbol
BINS = np.arange(3, 44)           # 281 to 4031 Hz
PILOT = (BINS - 3) % 8 == 0
DATA = ~PILOT
NTRAIN = 4
BACKOFF = 24                      # FFT window starts this far into the CP
PEAK_DBFS = -9.0                  # same peak as the test tones
LEAD_SEC, TAIL_SEC = 1.0, 0.5
CHIRP_GAP = 480
BLOCK = 256                       # payload bytes per CRC block


BITS = {"qpsk": 2, "16qam": 4, "64qam": 6, "256qam": 8}
PUNCTURE = {"1/2": [[1], [1]], "2/3": [[1, 1], [1, 0]],
            "3/4": [[1, 1, 0], [1, 0, 1]],
            "5/6": [[1, 1, 0, 1, 0], [1, 0, 1, 0, 1]]}

rng = np.random.default_rng(2026)
TRAIN = (rng.choice([-1, 1], (NTRAIN, len(BINS))) +
         1j * rng.choice([-1, 1], (NTRAIN, len(BINS)))) / np.sqrt(2)
PILOTS = rng.choice([-1.0, 1.0], int(PILOT.sum()))


def chirp():
    t = np.arange(int(0.08 * FS)) / FS
    phase = 2 * np.pi * (300 * t + 0.5 * (3700 / t[-1]) * t ** 2)
    return np.sin(phase) * np.minimum(1, np.minimum(t, t[::-1]) / 0.005)


# ---------------------------------------------------------------- FEC

def parity(v):
    return bin(v).count("1") & 1


def conv_encode(bits):
    state, out = 0, np.empty((2, len(bits) + 6), np.uint8)
    for i, b in enumerate(list(bits) + [0] * 6):
        reg = (int(b) << 6) | state
        out[0, i], out[1, i] = parity(reg & 0o171), parity(reg & 0o133)
        state = reg >> 1
    return out


def puncture_mask(n, rate):
    p = np.array(PUNCTURE[rate], bool)
    return np.tile(p, (1, n // p.shape[1] + 1))[:, :n]


def coded_length(nbytes, rate):
    return int(puncture_mask((nbytes + 4) * 8 + 6, rate).sum())


def viterbi(llr):
    """llr has shape (2, steps). A positive value favors a 0 bit."""
    s = np.arange(64)
    bit = s >> 5                                  # input bit leading to state
    prev = np.stack([(s << 1) & 63, ((s << 1) & 63) | 1])
    reg = (bit << 6) | prev
    sign = [1 - 2 * np.vectorize(parity)(reg & g) for g in (0o171, 0o133)]
    metric = np.full(64, -1e18)
    metric[0] = 0
    steps = llr.shape[1]
    choice = np.empty((steps, 64), np.uint8)
    for i in range(steps):
        cand = metric[prev] + sign[0] * llr[0, i] + sign[1] * llr[1, i]
        choice[i] = cand[1] > cand[0]
        metric = np.maximum(cand[0], cand[1])
    state, out = 0, np.empty(steps, np.uint8)     # tail bits end in state 0
    for i in range(steps - 1, -1, -1):
        out[i] = state >> 5
        state = prev[choice[i, state], state]
    return out[:-6]


# ---------------------------------------------------------------- QAM

def axis_table(nbits):
    """Gray-coded levels for one axis: table[index of bit pattern] = level."""
    m = 1 << nbits
    levels = np.empty(m)
    for i in range(m):
        levels[i ^ (i >> 1)] = 2 * i - (m - 1)
    return levels / np.sqrt(2 * (m * m - 1) / 3)


def modulate(bits, mod):
    half = BITS[mod] // 2
    table = axis_table(half)
    groups = bits.reshape(-1, 2, half)
    index = groups @ (1 << np.arange(half - 1, -1, -1))
    return table[index[:, 0]] + 1j * table[index[:, 1]]


def nearest(points, mod):
    table = axis_table(BITS[mod] // 2)
    pick = lambda v: table[np.argmin(np.abs(v[..., None] - table), axis=-1)]
    return pick(points.real) + 1j * pick(points.imag)


def soft_bits(points, var, mod):
    half = BITS[mod] // 2
    table = axis_table(half)
    labels = (np.arange(len(table))[:, None] >> np.arange(half - 1, -1, -1)) & 1
    out = []
    for v in (points.real, points.imag):
        d = (v[..., None] - table) ** 2
        out.append(np.stack(
            [(d[..., labels[:, b] == 1].min(-1) -
              d[..., labels[:, b] == 0].min(-1)) / var for b in range(half)], -1))
    return np.concatenate(out, -1)


def layout(length, mod, rate):
    nblocks = -(-length // BLOCK)
    ncoded = nblocks * coded_length(BLOCK, rate)
    per_symbol = int(DATA.sum()) * BITS[mod]
    nsym = -(-ncoded // per_symbol)
    total = nsym * per_symbol
    r = np.random.default_rng(1234)
    return nblocks, ncoded, nsym, r.permutation(total), r.integers(0, 2, total)


# ---------------------------------------------------------------- transmit

def transmit(args):
    if args.file:
        payload = Path(args.file).read_bytes()
    else:
        payload = np.random.default_rng(7).bytes(args.blocks * BLOCK)
    nblocks, _, nsym, perm, scramble = layout(len(payload), args.mod, args.rate)
    padded = payload.ljust(nblocks * BLOCK, b"\0")

    coded = []
    for i in range(nblocks):
        block = padded[i * BLOCK:(i + 1) * BLOCK]
        block += zlib.crc32(block).to_bytes(4, "little")
        out = conv_encode(np.unpackbits(np.frombuffer(block, np.uint8)))
        coded.append(out.T[puncture_mask(out.shape[1], args.rate).T])
    stream = np.zeros(len(perm), np.uint8)
    coded = np.concatenate(coded)
    stream[:len(coded)] = coded
    stream = stream[perm] ^ scramble

    grid = np.empty((NTRAIN + nsym, len(BINS)), complex)
    grid[:NTRAIN] = TRAIN
    grid[NTRAIN:, PILOT] = PILOTS
    grid[NTRAIN:, DATA] = modulate(stream.astype(int), args.mod).reshape(nsym, -1)
    spec = np.zeros((len(grid), NFFT // 2 + 1), complex)
    spec[:, BINS] = grid
    body = np.fft.irfft(spec, NFFT)
    body = np.hstack([body[:, -CP:], body]).ravel()

    # Clip the peaks, then remove what clipping spread out of band
    limit = np.sqrt(np.mean(body ** 2)) * 10 ** (args.papr / 20)
    body = np.clip(body, -limit, limit)
    f = np.fft.rfft(body)
    hz = np.fft.rfftfreq(len(body), 1 / FS)
    f[(hz < 200) | (hz > 4150)] = 0
    body = np.fft.irfft(f, len(body))

    peak = 10 ** (PEAK_DBFS / 20)
    body *= peak / np.abs(body).max()
    sync = chirp() * np.sqrt(2 * np.mean(body ** 2))
    audio = np.concatenate([np.zeros(int(LEAD_SEC * FS)), sync,
                            np.zeros(CHIRP_GAP), body,
                            np.zeros(int(TAIL_SEC * FS))])
    with wave.open(args.output, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(FS)
        w.writeframes(np.round(audio * 32767).astype("<i2").tobytes())
    Path(args.ref).write_text(json.dumps({
        "mod": args.mod, "rate": args.rate,
        "payload": base64.b64encode(payload).decode()}))

    seconds = len(body) / FS
    num, den = map(int, args.rate.split("/"))
    raw = DATA.sum() * BITS[args.mod] * FS / SYM
    print(f"{args.mod} rate {args.rate}: {raw:.0f} bit/s raw, "
          f"{raw * num / den:.0f} bit/s after FEC, "
          f"{len(payload) * 8 / seconds:.0f} bit/s for the payload")
    print(f"{len(payload)} bytes in {nblocks} blocks, {len(audio) / FS:.1f} s")
    print(f"Wrote {args.output} and {args.ref}")


# ---------------------------------------------------------------- receive

def fit_line(z, k, weight):
    """Fit phase = a + b*k to the complex ratios z (phases must be small)."""
    A = np.stack([np.ones(len(k)), k], 1)
    w = np.sqrt(weight)
    return np.linalg.lstsq(A * w[:, None], np.angle(z) * w, rcond=None)[0]


def receive(args):
    ref = json.loads(Path(args.ref).read_text())
    mod, rate = ref["mod"], ref["rate"]
    payload = base64.b64decode(ref["payload"])
    nblocks, ncoded, nsym, perm, scramble = layout(len(payload), mod, rate)

    with wave.open(args.wav, "rb") as w:
        if w.getsampwidth() != 2 or w.getframerate() != FS:
            raise SystemExit("Expected a 16-bit, 48 kHz WAV file")
        audio = np.frombuffer(w.readframes(w.getnframes()), "<i2")
        audio = audio[::w.getnchannels()] / 32768.0

    # Find the chirp by normalized cross-correlation
    c = chirp()
    n = 1 << int(np.ceil(np.log2(len(audio) + len(c))))
    corr = np.fft.irfft(np.fft.rfft(audio, n) * np.conj(np.fft.rfft(c, n)), n)
    corr = np.abs(corr[:len(audio) - len(c) + 1])
    energy = np.concatenate([[0], np.cumsum(audio ** 2)])
    energy = energy[len(c):] - energy[:-len(c)]
    score = corr / np.sqrt(energy * np.sum(c ** 2) + 1e-9)
    start = int(np.argmax(score))
    print(f"Sync at {start / FS:.3f} s, correlation {score[start]:.2f}")

    first = start + len(c) + CHIRP_GAP + CP - (CP - BACKOFF)
    count = NTRAIN + nsym
    if first + (count - 1) * SYM + NFFT > len(audio):
        raise SystemExit("Recording ends before the frame does")
    Y = np.array([np.fft.rfft(audio[first + i * SYM:first + i * SYM + NFFT])[BINS]
                  for i in range(count)])
    H = np.mean(Y[:NTRAIN] / TRAIN, axis=0)

    # Equalize, tracking level and timing symbol by symbol
    k = BINS.astype(float)
    weight = np.abs(H) ** 2
    a = b = gain_sum = 0.0
    eq = np.empty((nsym, len(BINS)), complex)
    for i in range(nsym):
        z = Y[NTRAIN + i] / (H + 1e-12) * np.exp(-1j * (a + b * k))
        da, db = fit_line(z[PILOT] / PILOTS, k[PILOT], weight[PILOT])
        z *= np.exp(-1j * (da + db * k))
        gain = np.sum(weight[PILOT] * (z[PILOT] / PILOTS).real) / weight[PILOT].sum()
        z /= gain
        # Refine using decisions on the data carriers as extra pilots
        d = nearest(z[DATA], mod)
        da2, db2 = fit_line(z[DATA] * np.conj(d), k[DATA],
                            weight[DATA] * np.abs(d) ** 2)
        z *= np.exp(-1j * (da2 + db2 * k))
        a += da + da2
        b += db + db2
        eq[i] = z

    data = eq[:, DATA]
    err = np.abs(data - nearest(data, mod)) ** 2
    var = np.maximum(err.mean(axis=0), 1e-4)
    snr = 10 * np.log10(1 / var)
    hz = BINS[DATA] * FS / NFFT
    print("SNR estimate by frequency (optimistic when below about 15 dB):")
    for lo in range(0, 4000, 500):
        sel = (hz >= lo) & (hz < lo + 500)
        if sel.any():
            print(f"  {lo:4d}-{lo + 500:4d} Hz  {np.mean(snr[sel]):5.1f} dB")
    print(f"Timing drift over frame: {b * NFFT / (2 * np.pi * FS) * -1e6:.0f} us")

    llr = soft_bits(data, var[None, :], mod).ravel()
    llr = np.clip(llr * (1 - 2 * scramble), -50, 50)
    deint = np.empty_like(llr)
    deint[perm] = llr
    raw_hard = (llr < 0).astype(np.uint8)

    size = coded_length(BLOCK, rate)
    steps = (BLOCK + 4) * 8 + 6
    mask = puncture_mask(steps, rate)
    padded = payload.ljust(nblocks * BLOCK, b"\0")
    output, good, bit_errors, raw_errors = bytearray(), 0, 0, 0
    sent_stream = np.zeros(len(perm), np.uint8)
    for i in range(nblocks):
        full = np.zeros((steps, 2))
        full[mask.T] = deint[i * size:(i + 1) * size]
        block = np.packbits(viterbi(full.T)).tobytes()
        body, crc = block[:BLOCK], block[BLOCK:]
        good += zlib.crc32(body).to_bytes(4, "little") == crc
        output += body
        want = padded[i * BLOCK:(i + 1) * BLOCK]
        bit_errors += int(np.unpackbits(np.frombuffer(body, np.uint8) ^
                                        np.frombuffer(want, np.uint8)).sum())
        # Re-encode the known data to count errors before correction
        enc = conv_encode(np.unpackbits(np.frombuffer(
            want + zlib.crc32(want).to_bytes(4, "little"), np.uint8)))
        sent_stream[i * size:(i + 1) * size] = enc.T[mask.T]
    hard = (deint < 0).astype(np.uint8)
    raw_errors = int(np.sum(hard[:ncoded] != sent_stream[:ncoded]))

    print(f"Errors before FEC: {100 * raw_errors / ncoded:.2f} %")
    print(f"Errors after FEC:  {bit_errors} bits "
          f"({bit_errors / (nblocks * BLOCK * 8):.2e})")
    print(f"Blocks with good CRC: {good} of {nblocks}")
    out = Path(args.wav).with_name(Path(args.wav).stem + "_rx.bin")
    out.write_bytes(bytes(output[:len(payload)]))
    print(f"Wrote {out.name}")


def main():
    ap = argparse.ArgumentParser(description="Coded OFDM test modem")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tx = sub.add_parser("tx")
    tx.add_argument("--mod", choices=BITS, default="16qam")
    tx.add_argument("--rate", choices=PUNCTURE, default="3/4")
    tx.add_argument("--blocks", type=int, default=40, help="256-byte test blocks")
    tx.add_argument("--file", help="send this file instead of test data")
    tx.add_argument("--papr", type=float, default=9.0, help="clipping level, dB")
    tx.add_argument("-o", "--output", default="ofdm_tx.wav")
    tx.add_argument("--ref", default="ofdm_tx.json")
    rx = sub.add_parser("rx")
    rx.add_argument("wav")
    rx.add_argument("--ref", default="ofdm_tx.json")
    args = ap.parse_args()
    transmit(args) if args.cmd == "tx" else receive(args)


if __name__ == "__main__":
    main()
