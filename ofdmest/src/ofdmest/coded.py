"""Coded link simulation with a channel estimate in place of the true channel.

The channel is static over a pilot symbol and the data symbol that follows it. The estimate
is formed from the pilots of the pilot symbol, and one codeword fills every active tone of
the data symbol, whose noise is independent of the pilot noise; this is the setting of the
link-level measure in :mod:`ofdmest.analysis`. Information bits are encoded with the
rate-1/2 convolutional code of constraint length 7 and generators 133 and 171 (octal),
terminated with six zero bits, interleaved by a fixed random permutation and mapped to
Gray-coded QPSK or 16-QAM. The receiver computes max-log bit log-likelihood ratios from the
received sample and the channel estimate, as if the estimate were the true channel, and
decodes with a soft-input Viterbi decoder. A codeword is in error when any of its
information bits is wrong. All estimators passed to one call see identical channel, noise
and data draws; the perfectly known channel can be added as a reference.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .channel import DelayProfile, OfdmGrid
from .estimators import Estimator, OperatingPoint, noise_variance_from_snr
from .pilots import PilotMap

GENERATORS = (0o133, 0o171)
MEMORY = 6
N_STATES = 1 << MEMORY


def _parity(x: np.ndarray) -> np.ndarray:
    x = x.copy()
    out = np.zeros_like(x)
    while np.any(x):
        out ^= x & 1
        x >>= 1
    return out


def _trellis() -> tuple[np.ndarray, np.ndarray]:
    """Output bits ``out[s, u, k]`` and next state ``nxt[s, u]`` for state ``s`` and input ``u``.

    The state holds the six previous inputs, the most recent in the highest bit. The shift
    register for input ``u`` is ``(u << 6) | s``, and output ``k`` is the parity of the register
    masked with generator ``k``.
    """
    states = np.arange(N_STATES)
    out = np.zeros((N_STATES, 2, 2), dtype=np.int8)
    nxt = np.zeros((N_STATES, 2), dtype=np.int64)
    for u in (0, 1):
        register = (u << MEMORY) | states
        for k, g in enumerate(GENERATORS):
            out[:, u, k] = _parity(register & g)
        nxt[:, u] = (u << (MEMORY - 1)) | (states >> 1)
    return out, nxt


_OUT, _NEXT = _trellis()


def conv_encode(bits: np.ndarray) -> np.ndarray:
    """Encode each row of ``bits`` and append the six tail bits; returns two coded bits per input bit."""
    bits = np.asarray(bits, dtype=np.int64)
    rows, n = bits.shape
    padded = np.concatenate([bits, np.zeros((rows, MEMORY), dtype=np.int64)], axis=1)
    state = np.zeros(rows, dtype=np.int64)
    coded = np.empty((rows, 2 * (n + MEMORY)), dtype=np.int8)
    for t in range(n + MEMORY):
        u = padded[:, t]
        coded[:, 2 * t] = _OUT[state, u, 0]
        coded[:, 2 * t + 1] = _OUT[state, u, 1]
        state = _NEXT[state, u]
    return coded


def _predecessors() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each next state: its two predecessor states, the input bit, and the output-sign table."""
    pred = np.zeros((N_STATES, 2), dtype=np.int64)
    for ns in range(N_STATES):
        low = (ns << 1) & (N_STATES - 1)
        pred[ns] = (low, low | 1)
    inp = np.arange(N_STATES) >> (MEMORY - 1)
    signs = np.zeros((N_STATES, 2, 2), dtype=np.float32)
    for ns in range(N_STATES):
        for b in (0, 1):
            s = pred[ns, b]
            for k in (0, 1):
                signs[ns, b, k] = 1.0 - 2.0 * _OUT[s, inp[ns], k]
    return pred, inp, signs


_PRED, _INPUT, _SIGNS = _predecessors()


def viterbi_decode(llr: np.ndarray) -> np.ndarray:
    """Soft-input Viterbi decoding of terminated codewords.

    ``llr`` holds ``log P(c = 0) / P(c = 1)`` for each coded bit, two per trellis step, one
    codeword per row. Returns the information bits, without the six tail bits.
    """
    llr = np.asarray(llr, dtype=np.float32)
    rows, n_coded = llr.shape
    steps = n_coded // 2
    metric = np.full((rows, N_STATES), -np.inf, dtype=np.float32)
    metric[:, 0] = 0.0
    decisions = np.empty((steps, rows, N_STATES), dtype=np.bool_)
    s0 = _SIGNS[:, :, 0][None]
    s1 = _SIGNS[:, :, 1][None]
    for t in range(steps):
        l0 = llr[:, 2 * t][:, None, None]
        l1 = llr[:, 2 * t + 1][:, None, None]
        cand = metric[:, _PRED] + l0 * s0 + l1 * s1
        choice = cand[:, :, 1] > cand[:, :, 0]
        decisions[t] = choice
        metric = np.where(choice, cand[:, :, 1], cand[:, :, 0])
    state = np.zeros(rows, dtype=np.int64)
    bits = np.empty((rows, steps), dtype=np.int8)
    index = np.arange(rows)
    for t in range(steps - 1, -1, -1):
        bits[:, t] = _INPUT[state]
        b = decisions[t, index, state]
        state = _PRED[state, b.astype(np.int64)]
    return bits[:, : steps - MEMORY]


_QAM16_LEVELS = np.array([3.0, 1.0, -3.0, -1.0]) / np.sqrt(10.0)


def _map(bits: np.ndarray, modulation: str) -> np.ndarray:
    if modulation == "qpsk":
        b = bits.reshape(bits.shape[0], -1, 2)
        return ((1 - 2 * b[..., 0]) + 1j * (1 - 2 * b[..., 1])) / np.sqrt(2.0)
    b = bits.reshape(bits.shape[0], -1, 4)
    i = _QAM16_LEVELS[2 * b[..., 0] + b[..., 1]]
    q = _QAM16_LEVELS[2 * b[..., 2] + b[..., 3]]
    return i + 1j * q


def _axis_llr(value: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Max-log LLRs of the two Gray bits on one 16-QAM axis, scaled by the channel gain."""
    dist = (value[..., None] - _QAM16_LEVELS) ** 2
    first = np.minimum(dist[..., 2], dist[..., 3]) - np.minimum(dist[..., 0], dist[..., 1])
    second = np.minimum(dist[..., 1], dist[..., 3]) - np.minimum(dist[..., 0], dist[..., 2])
    return np.stack([first, second], axis=-1) * gain[..., None]


def _demap(received: np.ndarray, estimate: np.ndarray, noise_variance: np.ndarray, modulation: str) -> np.ndarray:
    """Max-log bit LLRs, treating the estimate as the true channel."""
    if modulation == "qpsk":
        corr = np.conj(estimate) * received
        scale = 2.0 * np.sqrt(2.0) / noise_variance
        out = np.stack([corr.real * scale, corr.imag * scale], axis=-1)
        return out.reshape(received.shape[0], -1)
    safe = np.where(np.abs(estimate) > 0, estimate, 1e-30)
    z = received / safe
    gain = np.abs(estimate) ** 2 / noise_variance
    out = np.concatenate([_axis_llr(z.real, gain), _axis_llr(z.imag, gain)], axis=-1)
    return out.reshape(received.shape[0], -1)


@dataclass(frozen=True)
class CodedResult:
    estimator: str
    n_codewords: int
    block_errors: int
    bit_errors: int
    info_bits: int

    @property
    def bler(self) -> float:
        return self.block_errors / self.n_codewords

    @property
    def ber(self) -> float:
        return self.bit_errors / (self.n_codewords * self.info_bits)


def simulate_coded(
    estimators: list[Estimator],
    grid: OfdmGrid,
    pilots: PilotMap,
    profile: DelayProfile,
    snr_db: float,
    n_codewords: int = 2000,
    modulation: str = "qpsk",
    seed: int = 0,
    batch: int = 500,
    include_perfect: bool = True,
    interleaver_seed: int = 12345,
) -> list[CodedResult]:
    """Block and bit error rates of a coded link for several estimators at one operating point.

    ``modulation`` is ``"qpsk"`` or ``"16qam"``; the SNR is per subcarrier for unit symbol
    energy. With ``include_perfect`` the first result is for the perfectly known channel.
    """
    if modulation not in ("qpsk", "16qam"):
        raise ValueError("modulation must be 'qpsk' or '16qam'")
    bits_per_symbol = 2 if modulation == "qpsk" else 4
    point = OperatingPoint(profile, noise_variance_from_snr(snr_db, grid.n_subcarriers))
    pos = pilots.positions_in(grid)
    act = grid.active_indices
    n_coded = bits_per_symbol * act.size
    n_info = n_coded // 2 - MEMORY
    if n_info < 1:
        raise ValueError("too few active tones for one codeword")
    n_used = 2 * (n_info + MEMORY)
    perm = np.random.default_rng(interleaver_seed).permutation(n_coded)
    matrices = [est.matrix(grid, pilots, point) for est in estimators]
    names = (["perfect channel"] if include_perfect else []) + [est.name for est in estimators]
    basis = profile.frequency_response_basis(act, grid.spacing_hz)
    amp = np.sqrt(profile.powers / 2.0)
    var = point.noise_variance[act]
    std = np.sqrt(var / 2.0)
    rng = np.random.default_rng(seed)
    block_errors = np.zeros(len(names), dtype=np.int64)
    bit_errors = np.zeros(len(names), dtype=np.int64)
    done = 0
    while done < n_codewords:
        b = min(batch, n_codewords - done)
        taps = amp * (rng.standard_normal((b, profile.n_taps)) + 1j * rng.standard_normal((b, profile.n_taps)))
        H = taps @ basis.T
        pilot_noise = std[pos] * (rng.standard_normal((b, pos.size)) + 1j * rng.standard_normal((b, pos.size)))
        data_noise = std * (rng.standard_normal((b, act.size)) + 1j * rng.standard_normal((b, act.size)))
        info = rng.integers(0, 2, size=(b, n_info), dtype=np.int8)
        coded = np.zeros((b, n_coded), dtype=np.int8)
        coded[:, :n_used] = conv_encode(info)
        if n_used < n_coded:
            coded[:, n_used:] = rng.integers(0, 2, size=(b, n_coded - n_used), dtype=np.int8)
        sent = coded[:, perm]
        Y = H * _map(sent, modulation) + data_noise
        Yp = H[:, pos] + pilot_noise
        estimates = ([H] if include_perfect else []) + [Yp @ A.T for A in matrices]
        for i, Hhat in enumerate(estimates):
            llr_sent = _demap(Y, Hhat, var, modulation)
            llr = np.empty_like(llr_sent)
            llr[:, perm] = llr_sent
            decoded = viterbi_decode(llr[:, :n_used])
            wrong = decoded != info
            bit_errors[i] += int(wrong.sum())
            block_errors[i] += int(np.count_nonzero(wrong.any(axis=1)))
        done += b
    return [CodedResult(name, n_codewords, int(block_errors[i]), int(bit_errors[i]), n_info) for i, name in enumerate(names)]
