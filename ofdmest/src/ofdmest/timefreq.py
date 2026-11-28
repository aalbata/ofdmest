"""Exact error of time-frequency estimation over a slot with several pilot symbols.

A slot holds ``S`` OFDM symbols, of which ``M`` carry the same frequency pilot map. The
channel correlation is separable, ``E{H(m, t) H(m', t')^*} = r_f(m - m') r_t(t - t')``, with
the frequency correlation of a delay profile and the time correlation ``J0(2 pi nu dt)`` of
the Clarke-Jakes model for maximum Doppler frequency ``nu``.

A two-step estimator combines the ``M`` pilot observations of each pilot tone in time with
the weights ``A_t[t, :]`` for target symbol ``t`` and then interpolates in frequency with a
matrix ``A_f`` (which may depend on ``t``). Its error on tone ``m`` of symbol ``t`` is

    e(m, t) = a_f(m) a_t(t) - 2 Re{b_f(m) b_t(t)} + 1 + sigma^2 n_f(m) n_t(t),

with ``a`` the power of the filtered channel, ``b`` the cross-correlation of estimate and
channel and ``n`` the noise gain of each step. The time step leaves the noise variance
``sigma^2 n_t(t)`` on each pilot tone, so the frequency step sees the SNR ``gamma / n_t(t)``.

The best linear estimator from all pilots of the slot has, with the eigendecompositions
``R_f,pp = U diag(l) U^H`` and ``R_t,pp = V diag(g) V^H`` of the pilot correlations,

    e*(m, t) = 1 - sum_i sum_j |u_i(m)|^2 |v_j(t)|^2 / (l_i g_j + sigma^2),

where ``u_i(m)`` and ``v_j(t)`` are the coordinates of the cross-correlation vectors of tone
``m`` and symbol ``t`` in these eigenbases.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import j0

from .channel import DelayProfile, OfdmGrid
from .pilots import PilotMap

NR_DMRS_ADDITIONAL = {0: (), 1: (11,), 2: (7, 11), 3: (5, 8, 11)}


@dataclass(frozen=True)
class Slot:
    """Timing of a slot: symbol duration, number of symbols and the pilot-bearing symbols."""

    symbol_duration_s: float
    n_symbols: int
    pilot_symbols: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.symbol_duration_s > 0 or self.n_symbols < 1:
            raise ValueError("symbol_duration_s must be positive and n_symbols at least 1")
        symbols = tuple(sorted(int(s) for s in self.pilot_symbols))
        if not symbols or symbols[0] < 0 or symbols[-1] >= self.n_symbols or len(set(symbols)) != len(symbols):
            raise ValueError("pilot_symbols must be distinct symbol indices within the slot")
        object.__setattr__(self, "pilot_symbols", symbols)

    @property
    def times_s(self) -> np.ndarray:
        return np.arange(self.n_symbols) * self.symbol_duration_s

    @property
    def pilot_times_s(self) -> np.ndarray:
        return np.asarray(self.pilot_symbols) * self.symbol_duration_s


def nr_slot(subcarrier_spacing_hz: float = 30e3, additional_positions: int = 0, first_dmrs_symbol: int = 2) -> Slot:
    """NR slot of 14 symbols with single-symbol DM-RS of mapping type A.

    The DM-RS symbols are ``first_dmrs_symbol`` followed by the additional positions for a
    14-symbol allocation (TS 38.211, Table 7.4.1.1.2-3): none, symbol 11, symbols 7 and 11,
    or symbols 5, 8 and 11. The symbol duration is the slot duration divided by 14.
    """
    if additional_positions not in NR_DMRS_ADDITIONAL:
        raise ValueError("additional_positions must be 0, 1, 2 or 3")
    slot_s = 1e-3 * 15e3 / subcarrier_spacing_hz
    return Slot(slot_s / 14.0, 14, (first_dmrs_symbol,) + NR_DMRS_ADDITIONAL[additional_positions])


def jakes_correlation(lags_s: np.ndarray, doppler_hz: float) -> np.ndarray:
    """Time correlation ``J0(2 pi nu lag)`` of the Clarke-Jakes model."""
    if doppler_hz < 0:
        raise ValueError("doppler_hz must be non-negative")
    return j0(2.0 * np.pi * doppler_hz * np.asarray(lags_s, dtype=float))


def doppler_hz(speed_m_s: float, carrier_hz: float) -> float:
    """Maximum Doppler frequency for a terminal moving at ``speed_m_s``."""
    return float(speed_m_s * carrier_hz / 299_792_458.0)


def time_averaging(slot: Slot) -> np.ndarray:
    """Weights that give every symbol the mean of the pilot observations of the slot."""
    M = len(slot.pilot_symbols)
    return np.full((slot.n_symbols, M), 1.0 / M)


def time_wiener(slot: Slot, design_doppler_hz: float, design_noise_variance: float, unit_gain: bool = True) -> np.ndarray:
    """Wiener weights in time for the Jakes correlation of ``design_doppler_hz``.

    With ``unit_gain`` each row is scaled so that the channel passes with unit gain under the
    design correlation. A Wiener filter shrinks its output towards zero, and a frequency
    filter designed for unit channel power would shrink it a second time.
    """
    tp = slot.pilot_times_s
    Rpp = jakes_correlation(tp[:, None] - tp[None, :], design_doppler_hz) + design_noise_variance * np.eye(tp.size)
    Rtp = jakes_correlation(slot.times_s[:, None] - tp[None, :], design_doppler_hz)
    W = np.linalg.solve(Rpp, Rtp.T).T
    if unit_gain:
        W = W / np.sum(W * Rtp, axis=1, keepdims=True)
    return W


@dataclass(frozen=True)
class StepTerms:
    """Signal power ``a``, cross-correlation ``b`` and noise gain ``n`` of one estimation step."""

    a: np.ndarray
    b: np.ndarray
    n: np.ndarray


def frequency_terms(A: np.ndarray, grid: OfdmGrid, pilots: PilotMap, profile: DelayProfile) -> StepTerms:
    """Terms of a frequency interpolation matrix (one row per active tone) for unit channel power."""
    tones = pilots.indices
    act = grid.active_indices
    Rpp = profile.covariance_block(tones, tones, grid.spacing_hz)
    Rpa = profile.covariance_block(tones, act, grid.spacing_hz)
    a = np.einsum("ik,ik->i", A @ Rpp, A.conj()).real
    b = np.einsum("ik,ki->i", A, Rpa)
    n = np.sum(np.abs(A) ** 2, axis=1)
    return StepTerms(a, b, n)


def time_terms(At: np.ndarray, slot: Slot, doppler: float) -> StepTerms:
    """Terms of time weights (one row per symbol of the slot) for the Jakes correlation."""
    tp = slot.pilot_times_s
    Rpp = jakes_correlation(tp[:, None] - tp[None, :], doppler)
    Rpt = jakes_correlation(tp[:, None] - slot.times_s[None, :], doppler)
    a = np.einsum("tj,tj->t", At @ Rpp, At.conj()).real
    b = np.einsum("tj,jt->t", At, Rpt)
    n = np.sum(np.abs(At) ** 2, axis=1)
    return StepTerms(a, b, n)


def two_step_error(freq: StepTerms, time: StepTerms, noise_variance: float) -> np.ndarray:
    """Error ``e(m, t)`` of a two-step estimator, tones in rows and symbols in columns."""
    signal = np.outer(freq.a, time.a)
    cross = np.real(np.outer(freq.b, time.b))
    noise = noise_variance * np.outer(freq.n, time.n)
    return np.maximum(signal - 2.0 * cross + 1.0 + noise, 0.0)


def optimal_error(grid: OfdmGrid, pilots: PilotMap, profile: DelayProfile, slot: Slot, doppler: float, noise_variance: float) -> np.ndarray:
    """Error of the best linear estimator that uses all pilots of the slot, tones by symbols."""
    tones = pilots.indices
    act = grid.active_indices
    Rf = profile.covariance_block(tones, tones, grid.spacing_hz)
    lam, U = np.linalg.eigh(Rf)
    lam = np.maximum(lam, 0.0)
    Uf = np.abs(U.conj().T @ profile.covariance_block(tones, act, grid.spacing_hz)) ** 2
    tp = slot.pilot_times_s
    Rt = jakes_correlation(tp[:, None] - tp[None, :], doppler)
    gam, V = np.linalg.eigh(Rt)
    gam = np.maximum(gam, 0.0)
    Vt = np.abs(V.T @ jakes_correlation(tp[:, None] - slot.times_s[None, :], doppler)) ** 2
    weights = 1.0 / (np.outer(lam, gam) + noise_variance)
    return np.maximum(1.0 - Uf.T @ weights @ Vt, 0.0)
