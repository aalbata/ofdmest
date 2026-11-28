"""Configuration of pilot-aided channel estimators from the received pilots.

A receiver seldom knows the delay profile of its channel. The functions here estimate what
the designs of this package need from the least-squares pilot observations of earlier OFDM
symbols, so that an estimator can be configured without a site survey.

Delay spread and SNR from the frequency correlation. For an exponential profile with RMS
delay spread ``d`` and power ``P`` the correlation of the frequency response at the tone
separation ``f`` satisfies ``|r(f)|^2 = P^2 / (1 + (2 pi f d)^2)``. With
``rho = |r(f)|^2 / |r(2 f)|^2`` it follows that ``(2 pi f d)^2 = (rho - 1) / (4 - rho)``. For any
profile ``|r(f)|^2 = P^2 (1 - (2 pi f s)^2) + O(f^4)``, with ``s`` its RMS delay spread, so the
estimate agrees with ``s`` to first order in ``f``. Noise that is independent between pilots
does not enter ``r(f)`` for ``f > 0``, and a timing offset changes only the phase of ``r(f)``.
The channel power is the magnitude of the correlation at the smallest pilot separation,
extrapolated to zero separation with the same model, and the noise variance is the mean
power of the same pilots less the channel power.

Delay profile from the delay domain. On a uniform comb of ``K`` pilots the ``K``-point
inverse DFT of the pilot observations gives taps one resolution cell ``1 / (K F)`` apart,
with ``F`` the pilot spacing in hertz. Averaged over symbols, each tap within the cyclic
prefix carries the channel power of its cell plus the noise ``sigma^2 / K``. Paths seldom
fall on the cell centres, so a Wiener filter built on taps at the centres alone cannot
follow the channel between them; the estimated power of each cell is therefore spread
evenly over the cell.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .channel import DelayProfile, OfdmGrid
from .design import exponential_design, rule_span
from .estimators import DftInterpolation, WienerFilter
from .pilots import PilotMap


def _observations(observations: np.ndarray, pilots: PilotMap) -> np.ndarray:
    Y = np.atleast_2d(np.asarray(observations, dtype=complex))
    if Y.ndim != 2 or Y.shape[1] != pilots.count:
        raise ValueError("observations must have one column per pilot (one row per OFDM symbol)")
    return Y


def _pairs(pilots: PilotMap, lag_tones: int) -> tuple[np.ndarray, np.ndarray]:
    """Column indices (i, j) of all pilot pairs whose tones differ by ``lag_tones``."""
    tones = pilots.indices
    where = {int(t): k for k, t in enumerate(tones)}
    first = np.array([k for k, t in enumerate(tones) if int(t) + lag_tones in where], dtype=int)
    second = np.array([where[int(tones[k]) + lag_tones] for k in first], dtype=int)
    return first, second


def pilot_correlation(observations: np.ndarray, pilots: PilotMap, lag_tones: int) -> complex:
    """Mean of ``y[j] conj(y[i])`` over all symbols and pilot pairs with ``tone_j - tone_i = lag_tones``.

    For ``lag_tones = 0`` this is the mean power of the pilot observations.
    """
    Y = _observations(observations, pilots)
    if lag_tones < 0:
        raise ValueError("lag_tones must be non-negative")
    if lag_tones == 0:
        return complex(np.mean(np.abs(Y) ** 2))
    first, second = _pairs(pilots, lag_tones)
    if first.size == 0:
        raise ValueError(f"no pilot pair is {lag_tones} tones apart")
    return complex(np.mean(Y[:, second] * np.conj(Y[:, first])))


def correlation_lags(pilots: PilotMap, spacing_hz: float, target_hz: float = 1e6) -> tuple[int, int]:
    """Smallest pilot separation, and the separation nearest ``target_hz`` whose double also occurs.

    Both are returned in tones. The second is the lag ``l`` of the delay-spread estimator,
    which also uses ``2 l``.
    """
    tones = pilots.indices
    diffs = np.unique((tones[None, :] - tones[:, None])[np.triu_indices(tones.size, 1)])
    present = set(int(d) for d in diffs)
    smallest = int(diffs.min())
    candidates = [d for d in sorted(present) if 2 * d in present]
    if not candidates:
        raise ValueError("the pilot map has no separation whose double also occurs")
    lag = min(candidates, key=lambda d: (abs(d * spacing_hz - target_hz), d))
    return smallest, int(lag)


@dataclass(frozen=True)
class SpreadEstimate:
    """RMS delay spread and SNR estimated from pilot observations."""

    rms_delay_spread_s: float
    snr_db: float
    channel_power: float
    noise_variance: float
    lag_tones: int
    n_symbols: int


def estimate_spread_and_snr(
    observations: np.ndarray,
    grid: OfdmGrid,
    pilots: PilotMap,
    lag_hz: float = 1e6,
    max_snr_db: float = 50.0,
) -> SpreadEstimate:
    """Estimate the RMS delay spread and the SNR from the correlation of the pilot observations.

    ``observations`` holds the least-squares pilot observations, one row per OFDM symbol.
    The delay spread comes from the correlations at the separation ``l`` nearest ``lag_hz``
    and at ``2 l`` (see the module description). The channel power comes from the
    correlation at the smallest pilot separation and the noise from the mean power of the
    same pilot pairs; the SNR is capped at ``max_snr_db``.
    """
    pilots.validate(grid)
    Y = _observations(observations, pilots)
    smallest, lag = correlation_lags(pilots, grid.spacing_hz, lag_hz)
    r1 = abs(pilot_correlation(Y, pilots, lag))
    r2 = abs(pilot_correlation(Y, pilots, 2 * lag))
    rho = (r1 / r2) ** 2 if r2 > 0 else np.inf
    rho = float(np.clip(rho, 1.0, 4.0 - 1e-9))
    a2 = (rho - 1.0) / (4.0 - rho)
    spread = max(np.sqrt(a2) / (2.0 * np.pi * lag * grid.spacing_hz), 1e-12)
    first, second = _pairs(pilots, smallest)
    near = abs(complex(np.mean(Y[:, second] * np.conj(Y[:, first]))))
    mean_power = float(np.mean(0.5 * (np.abs(Y[:, first]) ** 2 + np.abs(Y[:, second]) ** 2)))
    power = near * np.sqrt(1.0 + (2.0 * np.pi * smallest * grid.spacing_hz * spread) ** 2)
    noise = max(mean_power - power, power * 10.0 ** (-max_snr_db / 10.0))
    return SpreadEstimate(float(spread), float(10.0 * np.log10(power / noise)), float(power), float(noise), lag, Y.shape[0])


def self_configured_rule_wiener(
    grid: OfdmGrid,
    pilots: PilotMap,
    estimate: SpreadEstimate,
    snr_step_db: float = 1.0,
    max_delay_s: float | None = None,
    name: str | None = None,
) -> WienerFilter:
    """Span-rule Wiener filter built from estimated statistics.

    The estimated SNR is rounded to a multiple of ``snr_step_db`` (0 leaves it unrounded),
    so that a receiver can hold one stored matrix per width step and SNR step; the width
    follows :func:`ofdmest.design.rule_span` and the filter assumes the rounded SNR.
    """
    snr = _rounded_snr(estimate, snr_step_db)
    span = rule_span(grid, pilots, estimate.rms_delay_spread_s, snr, max_delay_s)
    profile = DelayProfile.uniform(span, grid.sample_period_s)
    return WienerFilter(profile, 10.0 ** (-snr / 10.0), name=name or "Wiener (uniform, span rule, estimated statistics)")


def _rounded_snr(estimate: SpreadEstimate, snr_step_db: float) -> float:
    return estimate.snr_db if snr_step_db <= 0 else snr_step_db * float(np.round(estimate.snr_db / snr_step_db))


def self_configured_exponential_wiener(
    grid: OfdmGrid,
    pilots: PilotMap,
    estimate: SpreadEstimate,
    snr_step_db: float = 1.0,
    max_delay_s: float | None = None,
    name: str | None = None,
) -> WienerFilter:
    """Wiener filter on an exponential profile with the estimated delay spread and rounded SNR.

    The profile follows :func:`ofdmest.design.exponential_design`; the SNR is rounded as in
    :func:`self_configured_rule_wiener`.
    """
    snr = _rounded_snr(estimate, snr_step_db)
    return exponential_design(grid, estimate.rms_delay_spread_s, snr, max_delay_s, name=name or "Wiener (exponential, estimated statistics)")


@dataclass(frozen=True)
class DelayDomainEstimate:
    """Mean powers of the resolution cells of a pilot comb within the cyclic prefix."""

    cell_width_s: float
    cell_powers: np.ndarray
    mean_tap_power: np.ndarray
    noise_variance: float
    n_symbols: int

    @property
    def n_cells(self) -> int:
        return int(self.cell_powers.size)


def estimate_delay_profile(observations: np.ndarray, grid: OfdmGrid, pilots: PilotMap, noise_variance: float) -> DelayDomainEstimate:
    """Estimate the power of each resolution cell of a uniform pilot comb within the cyclic prefix.

    The ``K``-point inverse DFT of each row of ``observations`` is averaged in power over
    the symbols. The power of a cell is the mean power of its tap less the noise per tap,
    ``noise_variance / K``, clipped at zero. The noise variance is given, for example from
    :func:`estimate_spread_and_snr`.
    """
    pilots.validate(grid)
    steps = np.diff(pilots.indices)
    if np.any(steps != steps[0]):
        raise ValueError("the delay-domain estimate needs a uniform pilot comb")
    if not noise_variance >= 0:
        raise ValueError("noise_variance must be non-negative")
    Y = _observations(observations, pilots)
    K = pilots.count
    D = int(steps[0])
    mean_power = np.mean(np.abs(np.fft.ifft(Y, axis=1)) ** 2, axis=0)
    window = DftInterpolation().window_taps(grid, pilots)
    powers = np.maximum(mean_power[:window] - noise_variance / K, 0.0)
    return DelayDomainEstimate(1.0 / (K * D * grid.spacing_hz), powers, mean_power, float(noise_variance), Y.shape[0])


def estimated_profile(estimate: DelayDomainEstimate, points_per_cell: int = 4, significant_only: bool = False) -> DelayProfile:
    """Delay profile that spreads the estimated power of each cell evenly over the cell.

    Cell ``l`` covers the delays from ``(l - 1/2)`` to ``(l + 1/2)`` cell widths, cut at zero,
    and its power is shared by ``points_per_cell`` equally spaced taps inside it. With
    ``significant_only`` only the cells whose estimated power exceeds the noise per tap,
    ``sigma^2 / K``, are kept, which drops most of the power that leaks into distant cells.
    """
    if points_per_cell < 1:
        raise ValueError("points_per_cell must be at least 1")
    powers = estimate.cell_powers
    if significant_only:
        powers = np.where(powers > estimate.noise_variance / estimate.mean_tap_power.size, powers, 0.0)
    if not np.any(powers > 0):
        strongest = int(np.argmax(estimate.mean_tap_power[: estimate.n_cells]))
        powers = np.zeros_like(powers)
        powers[strongest] = estimate.mean_tap_power[strongest]
    cells = np.flatnonzero(powers > 0)
    width = estimate.cell_width_s
    lo = np.maximum((cells - 0.5) * width, 0.0)
    hi = (cells + 0.5) * width
    frac = (np.arange(points_per_cell) + 0.5) / points_per_cell
    delays = (lo[:, None] + frac[None, :] * (hi - lo)[:, None]).reshape(-1)
    taps = np.repeat(powers[cells] / points_per_cell, points_per_cell)
    return DelayProfile(delays, taps, name="estimated profile")


def estimated_profile_wiener(estimate: DelayDomainEstimate, points_per_cell: int = 4, significant_only: bool = False, name: str | None = None) -> WienerFilter:
    """Wiener filter designed on :func:`estimated_profile` at the estimated noise level.

    The design noise is the estimated noise variance divided by the total estimated power of
    the cells kept, since the design profile is normalized to unit power.
    """
    profile = estimated_profile(estimate, points_per_cell, significant_only)
    powers = estimate.cell_powers
    if significant_only:
        powers = np.where(powers > estimate.noise_variance / estimate.mean_tap_power.size, powers, 0.0)
    total = float(np.sum(powers)) or float(np.max(estimate.mean_tap_power[: estimate.n_cells]))
    label = "Wiener (estimated profile, significant cells)" if significant_only else "Wiener (estimated profile)"
    return WienerFilter(profile, estimate.noise_variance / total, name=name or label)


def significant_tap_estimator(estimate: DelayDomainEstimate, name: str | None = None) -> DftInterpolation:
    """Transform-domain estimator that keeps the taps whose estimated mean power exceeds the noise per tap.

    This is the average-optimal tap selection of the transform-domain estimator: a tap is
    worth keeping when its mean channel power exceeds the noise power it brings, ``sigma^2 / K``.
    """
    K = estimate.mean_tap_power.size
    keep = np.flatnonzero(estimate.cell_powers > estimate.noise_variance / K)
    if keep.size == 0:
        keep = np.array([int(np.argmax(estimate.mean_tap_power[: estimate.n_cells]))])
    return DftInterpolation(taps=keep, name=name or "DFT interpolation (significant taps)")
