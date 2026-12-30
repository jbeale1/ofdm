#!/usr/bin/env python3
"""OFDM test modem with LDPC coding and per-subcarrier bit loading.

  python ofdm_ldpc.py tx                            64-QAM on every carrier
  python ofdm_ldpc.py tx --mod 256qam --rate 3/4    uniform modulation
  python ofdm_ldpc.py tx --load ofdm_snr.json       choose QAM per carrier
  python ofdm_ldpc.py rx recording.wav              decode, save ofdm_snr.json
"""
import argparse
import base64
import json
import wave
import zlib
from functools import lru_cache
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
MODS = {"qpsk": 2, "16qam": 4, "64qam": 6, "256qam": 8}
N_CODE = 1944                     # LDPC codeword length
PARITY = {"1/2": 972, "2/3": 648, "3/4": 486, "5/6": 324}
# Approximate SNR in dB needed at rate 3/4, and the shift for other rates
NEEDED = {2: 6.0, 4: 12.5, 6: 18.5, 8: 24.5}
SHIFT = {"1/2": -3.5, "2/3": -1.5, "3/4": 0.0, "5/6": 1.5}

rng = np.random.default_rng(2026)
TRAIN = (rng.choice([-1, 1], (NTRAIN, len(BINS))) +
         1j * rng.choice([-1, 1], (NTRAIN, len(BINS)))) / np.sqrt(2)
PILOTS = rng.choice([-1.0, 1.0], int(PILOT.sum()))


def chirp():
    t = np.arange(int(0.08 * FS)) / FS
    phase = 2 * np.pi * (300 * t + 0.5 * (3700 / t[-1]) * t ** 2)
    return np.sin(phase) * np.minimum(1, np.minimum(t, t[::-1]) / 0.005)



# ---------------------------------------------------------------- LDPC

@lru_cache(maxsize=None)
def ldpc_code(rate):
    """Irregular repeat-accumulate code without length-4 cycles.

    Returns (info, checks): info[m, k] marks which information bits enter
    each parity check, and checks[m, d] lists the variables of each check,
    padded with the dummy index N_CODE.
    """
    m = PARITY[rate]
    k = N_CODE - m
    r = np.random.default_rng(99)
    used = np.zeros((m, m), bool)          # pairs of checks sharing a variable
    np.fill_diagonal(used, True)
    i = np.arange(m - 1)                   # pairs taken by the accumulator
    used[i, i + 1] = used[i + 1, i] = True
    load = np.zeros(m)
    info = np.zeros((m, k), np.uint8)
    for col in range(k):
        degree = 8 if col < k // 5 else 3
        rows = []
        for _ in range(degree):
            free = ~used[rows].any(axis=0) if rows else np.ones(m, bool)
            free[rows] = False
            if not free.any():
                break
            score = np.where(free, load + r.random(m), np.inf)
            rows.append(int(np.argmin(score)))
            load[rows[-1]] += 1
        used[np.ix_(rows, rows)] = True
        info[rows, col] = 1
    lists = []
    for j in range(m):
        parity_vars = [k + j] + ([k + j - 1] if j else [])
        lists.append(list(np.flatnonzero(info[j])) + parity_vars)
    width = max(map(len, lists))
    checks = np.array([v + [N_CODE] * (width - len(v)) for v in lists])
    return info, checks


def ldpc_encode(u, rate):
    """u has shape (codewords, k). Returns (codewords, N_CODE)."""
    info, _ = ldpc_code(rate)
    sums = (u.astype(np.int32) @ info.T.astype(np.int32)) & 1
    return np.hstack([u, np.cumsum(sums, axis=1) & 1]).astype(np.uint8)


def ldpc_decode(llr, rate, iterations=80):
    """Normalized min-sum. A positive LLR favors a 0 bit."""
    _, checks = ldpc_code(rate)
    words = len(llr)
    n = N_CODE + 1
    index = (checks[None] + n * np.arange(words)[:, None, None]).ravel()
    base = np.hstack([llr, np.full((words, 1), 1e3)])   # dummy is a sure 0
    msg = np.zeros((words,) + checks.shape)
    total = base.copy()
    for it in range(iterations):
        q = total[:, checks] - msg
        mag = np.abs(q)
        first = np.argmin(mag, axis=-1)[..., None]
        low = np.take_along_axis(mag, first, -1)
        np.put_along_axis(mag, first, np.inf, -1)
        second = mag.min(axis=-1, keepdims=True)
        out = np.repeat(low, checks.shape[1], axis=-1)
        np.put_along_axis(out, first, second, -1)
        sign = np.where(q < 0, -1.0, 1.0)
        msg = 0.8 * out * sign * np.prod(sign, axis=-1, keepdims=True)
        total = base + np.bincount(index, msg.ravel(),
                                   words * n).reshape(words, n)
        hard = total < 0
        if not (hard[:, checks].sum(axis=-1) & 1).any():
            break
    return hard[:, :N_CODE].astype(np.uint8), it + 1


# ---------------------------------------------------------------- QAM

def axis_table(nbits):
    """Gray-coded levels for one axis: table[index of bit pattern] = level."""
    m = 1 << nbits
    levels = np.empty(m)
    for i in range(m):
        levels[i ^ (i >> 1)] = 2 * i - (m - 1)
    return levels / np.sqrt(2 * (m * m - 1) / 3)


def nearest(points, carrier_bits):
    """Closest constellation point. The last axis of points is the carrier."""
    out = np.empty(points.shape, complex)
    for nb in np.unique(carrier_bits):
        sel = carrier_bits == nb
        table = axis_table(nb // 2)
        p = points[..., sel]
        pick = lambda v: table[np.argmin(np.abs(v[..., None] - table), axis=-1)]
        out[..., sel] = pick(p.real) + 1j * pick(p.imag)
    return out


def bit_columns(carrier_bits):
    """Where each carrier's bits sit within one symbol."""
    start = np.concatenate([[0], np.cumsum(carrier_bits)])
    return [slice(a, b) for a, b in zip(start[:-1], start[1:])]


def modulate(bits, carrier_bits):
    rows = bits.reshape(-1, int(carrier_bits.sum())).astype(int)
    out = np.empty((len(rows), len(carrier_bits)), complex)
    for c, cols in enumerate(bit_columns(carrier_bits)):
        half = carrier_bits[c] // 2
        table = axis_table(half)
        groups = rows[:, cols].reshape(len(rows), 2, half)
        index = groups @ (1 << np.arange(half - 1, -1, -1))
        out[:, c] = table[index[:, 0]] + 1j * table[index[:, 1]]
    return out


def soft_bits(data, var, carrier_bits):
    out = np.empty((len(data), int(carrier_bits.sum())))
    for c, cols in enumerate(bit_columns(carrier_bits)):
        half = carrier_bits[c] // 2
        table = axis_table(half)
        labels = (np.arange(len(table))[:, None] >>
                  np.arange(half - 1, -1, -1)) & 1
        llr = []
        for v in (data[:, c].real, data[:, c].imag):
            d = (v[:, None] - table) ** 2
            llr += [(d[:, labels[:, b] == 1].min(1) -
                     d[:, labels[:, b] == 0].min(1)) / var[c]
                    for b in range(half)]
        out[:, cols] = np.stack(llr, 1)
    return out


# ---------------------------------------------------------------- framing

def layout(length, rate, carrier_bits):
    k = N_CODE - PARITY[rate]
    nbytes = (k - 32) // 8                      # payload bytes per codeword
    words = -(-length // nbytes)
    per_symbol = int(carrier_bits.sum())
    nsym = -(-words * N_CODE // per_symbol)
    total = nsym * per_symbol
    r = np.random.default_rng(1234)
    return nbytes, words, nsym, r.permutation(total), r.integers(0, 2, total)


def encode_frame(payload, rate, carrier_bits):
    """Return the information bits, coded bits and transmitted bit stream."""
    nbytes, words, _, perm, scramble = layout(len(payload), rate, carrier_bits)
    k = N_CODE - PARITY[rate]
    padded = payload.ljust(words * nbytes, b"\0")
    u = np.zeros((words, k), np.uint8)
    for i in range(words):
        block = padded[i * nbytes:(i + 1) * nbytes]
        block += zlib.crc32(block).to_bytes(4, "little")
        bits = np.unpackbits(np.frombuffer(block, np.uint8))
        u[i, :len(bits)] = bits
    coded = ldpc_encode(u, rate).ravel()
    stream = np.zeros(len(perm), np.uint8)
    stream[:len(coded)] = coded
    return u, coded, stream[perm] ^ scramble


def load_bits(args):
    """Bits per data carrier: uniform, or chosen from measured SNR."""
    ndata = int(DATA.sum())
    if not args.load:
        return np.full(ndata, MODS[args.mod])
    snr = np.array(json.loads(Path(args.load).read_text())["snr_db"])
    need = {nb: v + SHIFT[args.rate] + args.margin for nb, v in NEEDED.items()}
    return np.array([max([nb for nb, v in need.items() if s >= v], default=2)
                     for s in snr])


# ---------------------------------------------------------------- transmit

def transmit(args):
    carrier_bits = load_bits(args)
    if args.file:
        payload = Path(args.file).read_bytes()
    else:
        payload = np.random.default_rng(7).bytes(args.bytes)
    nbytes, words, nsym, _, _ = layout(len(payload), args.rate, carrier_bits)
    _, _, stream = encode_frame(payload, args.rate, carrier_bits)

    grid = np.empty((NTRAIN + nsym, len(BINS)), complex)
    grid[:NTRAIN] = TRAIN
    grid[NTRAIN:, PILOT] = PILOTS
    grid[NTRAIN:, DATA] = modulate(stream, carrier_bits)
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
        "rate": args.rate, "bits": carrier_bits.tolist(),
        "payload": base64.b64encode(payload).decode()}))

    seconds = len(body) / FS
    num, den = map(int, args.rate.split("/"))
    raw = carrier_bits.sum() * FS / SYM
    counts = ", ".join(f"{(carrier_bits == nb).sum()} carriers of {1 << nb}-QAM"
                       for nb in np.unique(carrier_bits))
    print(f"{counts}, rate {args.rate}")
    print(f"{raw:.0f} bit/s raw, {raw * num / den:.0f} bit/s after FEC, "
          f"{len(payload) * 8 / seconds:.0f} bit/s for the payload")
    print(f"{len(payload)} bytes in {words} blocks, {len(audio) / FS:.1f} s")
    print(f"Wrote {args.output} and {args.ref}")


# ---------------------------------------------------------------- receive

def fit_line(z, k, weight):
    """Fit phase = a + b*k to the complex ratios z (phases must be small)."""
    A = np.stack([np.ones(len(k)), k], 1)
    w = np.sqrt(weight)
    return np.linalg.lstsq(A * w[:, None], np.angle(z) * w, rcond=None)[0]


def receive(args):
    ref = json.loads(Path(args.ref).read_text())
    rate, carrier_bits = ref["rate"], np.array(ref["bits"])
    payload = base64.b64decode(ref["payload"])
    nbytes, words, nsym, perm, scramble = layout(len(payload), rate,
                                                 carrier_bits)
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
        d = nearest(z[DATA], carrier_bits)
        da2, db2 = fit_line(z[DATA] * np.conj(d), k[DATA],
                            weight[DATA] * np.abs(d) ** 2)
        z *= np.exp(-1j * (da2 + db2 * k))
        a += da + da2
        b += db + db2
        eq[i] = z

    data = eq[:, DATA]
    err = np.abs(data - nearest(data, carrier_bits)) ** 2
    llr = soft_bits(data, np.maximum(err.mean(axis=0), 1e-5),
                    carrier_bits).ravel()
    llr = np.clip(llr * (1 - 2 * scramble), -30, 30)
    deint = np.empty_like(llr)
    deint[perm] = llr
    used = words * N_CODE

    u, coded, stream = encode_frame(payload, rate, carrier_bits)
    # True SNR per carrier, measured against what was actually sent
    sent = modulate(stream, carrier_bits)
    snr = -10 * np.log10(np.mean(np.abs(data - sent) ** 2, axis=0) + 1e-9)
    hz = BINS[DATA] * FS / NFFT
    print("SNR by frequency:")
    for lo in range(0, 4000, 500):
        sel = (hz >= lo) & (hz < lo + 500)
        if sel.any():
            print(f"  {lo:4d}-{lo + 500:4d} Hz  {np.mean(snr[sel]):5.1f} dB")
    print(f"Timing drift over frame: {b * NFFT / (2 * np.pi * FS) * -1e6:.0f} us")
    Path("ofdm_snr.json").write_text(json.dumps(
        {"snr_db": np.round(snr, 2).tolist()}))

    decoded, iterations = ldpc_decode(deint[:used].reshape(words, N_CODE), rate)
    output, good = bytearray(), 0
    k = N_CODE - PARITY[rate]
    for i in range(words):
        block = np.packbits(decoded[i, :(nbytes + 4) * 8]).tobytes()
        body, crc = block[:nbytes], block[nbytes:]
        good += zlib.crc32(body).to_bytes(4, "little") == crc
        output += body
    raw = np.mean((deint[:used] < 0) != coded)
    errors = int(np.sum(decoded[:, :k] != u))
    print(f"Errors before FEC: {100 * raw:.2f} %")
    print(f"Errors after FEC:  {errors} bits ({errors / (words * k):.2e})")
    print(f"LDPC iterations:   {iterations}")
    print(f"Blocks with good CRC: {good} of {words}")
    out = Path(args.wav).with_name(Path(args.wav).stem + "_rx.bin")
    out.write_bytes(bytes(output[:len(payload)]))
    print(f"Wrote {out.name} and ofdm_snr.json")


def main():
    ap = argparse.ArgumentParser(description="LDPC OFDM test modem")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tx = sub.add_parser("tx")
    tx.add_argument("--mod", choices=MODS, default="64qam")
    tx.add_argument("--rate", choices=PARITY, default="3/4")
    tx.add_argument("--load", help="SNR file from rx: choose QAM per carrier")
    tx.add_argument("--margin", type=float, default=1.0, help="SNR margin, dB")
    tx.add_argument("--bytes", type=int, default=10240, help="test data size")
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
