"""Figures of the study.

The data plots are produced from the result files only. The two method figures, the flow
of the study and the trade-off behind the span rule, are drawn from fixed parameters and
the closed forms of the package.

Every figure is a vector PDF 85 mm or 170 mm wide, with serif fonts of 6 to 7 pt, thin
lines and a colour per estimator that is the same in every figure. A PNG copy of each figure
is written for inspection.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ofdmest import comb_error_matched, comb_error_uniform_design

matplotlib.use("Agg")
HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
FIGURES = HERE.parent / "figures"
FIGURES.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"], "font.size": 7,
    "axes.labelsize": 7, "axes.titlesize": 7, "legend.fontsize": 6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "lines.linewidth": 0.9, "lines.markersize": 3, "axes.linewidth": 0.5, "grid.linewidth": 0.4, "grid.linestyle": ":",
    "legend.frameon": False, "pdf.fonttype": 42, "figure.dpi": 150, "mathtext.fontset": "stix",
})
COLUMN = 85.0 / 25.4  # single-column figures, 85 mm
DOUBLE = 372.0 / 72.27  # full-width figures, the 372 pt text width of the journal template

STYLE = {
    "nearest pilot": ("#7f7f7f", "o", ":"),
    "linear (constant edges)": ("#1f77b4", "s", "-"),
    "cubic spline (constant edges)": ("#17becf", "^", "-"),
    "DFT interpolation": ("#2ca02c", "v", "--"),
    "DFT least squares (ridge)": ("#2ca02c", "v", "--"),
    "Wiener (uniform to 2344 ns)": ("#ff7f0e", "D", "-."),
    "Wiener (uniform to 4688 ns)": ("#ff7f0e", "D", "-."),
    "Wiener (uniform to 112000 ns)": ("#ff7f0e", "D", "-."),
    "Wiener (matched)": ("#d62728", "x", "-"),
    "Wiener (uniform, span rule)": ("#9467bd", "P", "-"),
}
LABEL = {
    "nearest pilot": "nearest pilot", "linear (constant edges)": "linear", "cubic spline (constant edges)": "cubic spline",
    "DFT interpolation": "transform domain", "DFT least squares (ridge)": "tap fit, ridge", "Wiener (matched)": "Wiener, matched",
    "Wiener (uniform, span rule)": "Wiener, span rule",
}


def label_of(name: str) -> str:
    if name.startswith("Wiener (uniform to"):
        return "Wiener, prefix-wide"
    return LABEL.get(name, name)


def style_of(name: str):
    return STYLE.get(name, ("#000000", ".", "-"))


def save(fig, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.pdf", dpi=600, metadata={"CreationDate": None})
    fig.savefig(FIGURES / f"{name}.png", dpi=220, metadata={"Software": None})
    plt.close(fig)


def fig_regime(df: pd.DataFrame) -> None:
    """Error versus delay spread at 15 dB for four grids (two by two panels)."""
    panels = ["NR 20 MHz, DM-RS type 1", "NR 20 MHz, DM-RS type 2", "LTE 20 MHz, CRS", "DVB-T2 8K, PP3 (spacing 6)"]
    titles = ["NR DM-RS type 1 (spacing 2)", "NR DM-RS type 2 (pairs)", "LTE CRS (spacing 6)", "DVB-T2 PP3 (spacing 6)"]
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 3.6), sharey=False)
    for ax, grid, title in zip(axes.ravel(), panels, titles):
        sub = df[(df.grid == grid) & (df.profile_kind == "sweep") & (df.snr_db == 15.0)]
        for est in sub.estimator.unique():
            s = sub[sub.estimator == est].sort_values("rms_delay_spread_ns")
            c, m, ls = style_of(est)
            ax.semilogx(s.rms_delay_spread_ns, s.error_db, color=c, marker=m, linestyle=ls, label=label_of(est), markevery=2)
        ax.set_title(title, pad=2)
        ax.grid(True, which="both")
        ax.set_xlabel("RMS delay spread (ns)")
        ax.set_ylabel("Error (dB)")
    for ax in axes[:, 1]:
        ax.set_ylabel("")
    for ax in axes[0, :]:
        ax.set_xlabel("")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, columnspacing=1.2, handlelength=2.0, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=1.0, h_pad=0.6)
    save(fig, "regime_delay_spread")


def fig_span(curves: pd.DataFrame, span: pd.DataFrame) -> None:
    """Error against the width of the uniform design, and loss of three ways of choosing it."""
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.0))
    ax = axes[0]
    sub = curves[(curves.grid == "LTE 20 MHz, CRS") & (curves.profile == "NIST automotive plant (132 ns)")]
    cells = span[(span.grid == "LTE 20 MHz, CRS") & (span.profile == "NIST automotive plant (132 ns)")].set_index("snr_db")
    for snr, c, m in zip((5.0, 15.0, 25.0), ("#1f77b4", "#2ca02c", "#d62728"), ("o", "s", "^")):
        g = sub[sub.snr_db == snr].sort_values("taps")
        x = g.width_ns / g.rms_delay_spread_ns
        ax.plot(x, g.error_db, color=c, marker=m, linestyle="none", markevery=2, label=f"exact, {snr:.0f} dB")
        ax.plot(x, g.model_band_db, color=c, linestyle="-", linewidth=0.8)
        ax.plot(x, g.model_unbounded_db, color=c, linestyle=":", linewidth=0.8)
        row = cells.loc[snr]
        ax.axvline(row.rule_taps * row.sample_period_ns / row.rms_delay_spread_ns, color=c, linestyle="--", linewidth=0.5)
    ax.plot([], [], color="k", linestyle="-", linewidth=0.8, label="Equation (8) at $W + 1/B$")
    ax.plot([], [], color="k", linestyle=":", linewidth=0.8, label="Equation (8) at $W$")
    ax.plot([], [], color="k", linestyle="--", linewidth=0.5, label="width by the span rule")
    ax.set_xlim(0, 16)
    ax.set_ylim(-36, 7)
    ax.set_xlabel("Width $W$ of the uniform design / RMS delay spread")
    ax.set_ylabel("Error (dB)")
    ax.set_title("LTE CRS, automotive plant (132 ns)", pad=2)
    ax.grid(True)
    ax.legend(ncol=2, loc="upper right", handlelength=1.6, columnspacing=0.8, labelspacing=0.25, frameon=True, framealpha=1.0, facecolor="white", edgecolor="none")
    ax = axes[1]
    meas = span[span.grid.isin(["NR 20 MHz, DM-RS type 1", "NR 20 MHz, DM-RS type 2", "LTE 20 MHz, CRS"]) & span.measured]
    series = (("prefix_loss_db", "prefix-wide", "#ff7f0e", "D", "-"),
              ("rule_loss_db", "span rule", "#9467bd", "P", "-"),
              ("capped_loss_db", "span rule, truncated", "#9467bd", "P", "--"),
              ("exponential_loss_db", "exponential", "#8c564b", "s", "-"),
              ("exponential_capped_loss_db", "exponential, truncated", "#8c564b", "s", "--"),
              ("best_loss_db", "best uniform width", "#7f7f7f", "o", ":"))
    for column, label, c, m, ls in series:
        g = meas.groupby("snr_db")[column].max()
        ax.plot(g.index, g.values, color=c, marker=m, linestyle=ls, markerfacecolor="none" if ls == "--" else c, label=label)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 200)
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10])
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10"])
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Largest loss relative to the\nmatched design (dB)")
    ax.set_title("NR and LTE maps, three measured profiles", pad=2)
    ax.grid(True, which="both")
    ax.legend(ncol=2, loc="upper center", handlelength=1.6, columnspacing=0.9, labelspacing=0.25, borderaxespad=0.5)
    fig.tight_layout(w_pad=1.2)
    save(fig, "design_span")


def fig_rate(df: pd.DataFrame) -> None:
    """SNR that the estimation error costs, LTE grid, automotive-plant profile."""
    sub = df[(df.grid == "LTE 20 MHz, CRS") & (df.profile == "NIST automotive plant (132 ns)")]
    fig, ax = plt.subplots(figsize=(COLUMN, 1.9))
    for est in sub.estimator.unique():
        s = sub[sub.estimator == est].sort_values("snr_db")
        c, m, ls = style_of(est)
        ax.plot(s.snr_db, s.snr_loss_db, color=c, marker=m, linestyle=ls, label=label_of(est))
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("SNR loss (dB)")
    ax.set_ylim(0, 10.5)
    ax.grid(True)
    ax.legend(ncol=2, loc="upper left", handlelength=1.8, columnspacing=0.8, labelspacing=0.25)
    fig.tight_layout()
    save(fig, "snr_loss_lte_automotive")


def fig_mismatch(df: pd.DataFrame) -> None:
    """Loss of a mismatched Wiener design relative to the matched design, LTE grid, 15 dB."""
    sub = df[(df.grid == "LTE 20 MHz, CRS") & (df.snr_db == 15.0) & df.profile.str.startswith("exponential")]
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 2.2), sharey=True)
    spread_designs = [("exponential x0.5", "#8c564b", "s", "-"), ("exponential x2", "#8c564b", "^", "--"), ("span rule x0.5", "#9467bd", "s", "-"), ("span rule x2", "#9467bd", "^", "--")]
    uni_designs = [("uniform x2", "#1f77b4", "o", "-"), ("uniform x4", "#2ca02c", "s", "-"), ("uniform x8", "#d62728", "^", "-"), ("uniform x16", "#17becf", "v", "-"), ("uniform to CP", "#ff7f0e", "D", "-")]
    labels = {"exponential x0.5": "exp. \u00d70.5", "exponential x2": "exp. \u00d72", "span rule x0.5": "rule \u00d70.5", "span rule x2": "rule \u00d72",
              "uniform x2": "unif. \u00d72", "uniform x4": "unif. \u00d74", "uniform x8": "unif. \u00d78", "uniform x16": "unif. \u00d716", "uniform to CP": "prefix-wide"}
    for ax, designs, title in zip(axes, (spread_designs, uni_designs), ("Scaled delay spread", "Uniform, fixed width")):
        for d, colour, mk, ls in designs:
            s = sub[sub.design == d].sort_values("rms_delay_spread_ns")
            ax.semilogx(s.rms_delay_spread_ns, s.loss_db, color=colour, marker=mk, linestyle=ls, markersize=3, label=labels[d])
        ax.set_title(title, pad=2)
        ax.set_xlabel("Actual RMS delay spread (ns)")
        ax.grid(True, which="both")
    axes[0].set_ylabel("Loss relative to the\nmatched design (dB)")
    handles = [h for ax in axes for h in ax.get_legend_handles_labels()[0]]
    names = [l for ax in axes for l in ax.get_legend_handles_labels()[1]]
    fig.legend(handles, names, loc="lower center", ncol=5, handlelength=1.2, columnspacing=0.8, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=0.6)
    save(fig, "wiener_mismatch")


def fig_per_tone(df: pd.DataFrame) -> None:
    """Per-subcarrier error along the LTE band, automotive-plant profile, 15 dB."""
    fig, ax = plt.subplots(figsize=(COLUMN, 2.35))
    for est in df.estimator.unique():
        s = df[df.estimator == est].sort_values("subcarrier")
        c, m, ls = style_of(est)
        ax.plot(s.subcarrier, 10 * np.log10(s.error), color=c, linestyle=ls, label=label_of(est), linewidth=0.8)
    ax.set_xlabel("Subcarrier index")
    ax.set_ylabel("Error (dB)")
    ax.set_xlim(0, 1199)
    ax.grid(True)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.97, bottom=0.44)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.30), columnspacing=1.0, handlelength=1.8, labelspacing=0.25)
    save(fig, "per_tone_lte_automotive")


def fig_profiles() -> None:
    """Measured average power-delay profiles of the three NIST runs."""
    folder = RESULTS / "nist_profiles"
    files = [("steam_plant", "steam plant"), ("machine_shop", "machine shop"), ("automotive_plant", "automotive plant")]
    if not all((folder / f"nist_profile_{k}.csv").exists() for k, _ in files):
        return
    fig, ax = plt.subplots(figsize=(COLUMN, 1.8))
    for (key, label), c, m in zip(files, ["#1f77b4", "#2ca02c", "#d62728"], ["o", "s", "^"]):
        t = pd.read_csv(folder / f"nist_profile_{key}.csv")
        ax.plot(t.delay_s * 1e9, 10 * np.log10(t.power / t.power.max()), color=c, marker=m, markersize=2, linewidth=0.8, label=label)
    ax.set_xlabel("Delay (ns)")
    ax.set_ylabel("Power relative to peak (dB)")
    ax.set_ylim(-32, 2)
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    save(fig, "measured_profiles")


def fig_concept() -> None:
    """Profile, noise level and design window (a); the two terms of the error and their sum (b).

    Drawn from the closed forms for the pilot spacing of the LTE map (90 kHz), a delay spread
    of 132 ns and an SNR of 15 dB. Delays and widths are in units of the delay spread.
    """
    spacing, decay, snr_db = 90e3, 132e-9, 15.0
    beta = spacing * decay / 10.0 ** (snr_db / 10.0)
    best = float(np.log(1.0 / beta))
    w = np.linspace(0.0, 14.0, 561)
    violet = "#9467bd"
    fig, (a, b) = plt.subplots(1, 2, figsize=(COLUMN, 1.8))
    a.axvspan(0.0, best, color=violet, alpha=0.16, linewidth=0)
    a.semilogy(w, np.exp(-w), color="#1f77b4")
    a.axhline(beta, color="#7f7f7f", linestyle="--")
    a.axvline(best, color=violet, linewidth=0.7)
    a.text(0.5 * best, 3e-6, "design\nwindow", ha="center", va="center", fontsize=6)
    a.text(3.4, 0.22, "channel\nprofile", ha="left", va="center", fontsize=6)
    a.text(13.8, beta * 1.9, "noise level", ha="right", va="bottom", fontsize=6)
    a.text(best + 0.35, 0.25, r"$W^{\star}$", ha="left", va="center")
    a.set_xlim(0, 14)
    a.set_ylim(1e-6, 2)
    a.set_xlabel("Delay / delay spread")
    a.set_ylabel("Normalized power density")
    a.text(0.96, 0.95, "(a)", transform=a.transAxes, ha="right", va="top")

    total = np.array([comb_error_uniform_design(v * decay, decay, spacing, snr_db) for v in w])
    db = lambda v: 10.0 * np.log10(np.maximum(v, 1e-12))
    b.plot(w, db(w * beta), color="#7f7f7f", linestyle="--", label="noise admitted")
    b.plot(w, db(np.exp(-w)), color="#1f77b4", linestyle="-.", label="channel left out")
    b.plot(w, db(total), color=violet, label="uniform design")
    b.axhline(db(comb_error_matched(decay, spacing, snr_db)), color="#d62728", linestyle=":", label="matched design")
    b.axvline(best, color=violet, linewidth=0.7)
    b.text(best + 0.35, -3.0, r"$W^{\star}$", ha="left", va="center")
    b.set_xlim(0, 14)
    b.set_ylim(-36, 0)
    b.set_xlabel("Width / delay spread")
    b.set_ylabel("Error (dB)")
    b.grid(True)
    b.text(0.96, 0.95, "(b)", transform=b.transAxes, ha="right", va="top")
    handles, labels = b.get_legend_handles_labels()
    fig.subplots_adjust(left=0.135, right=0.985, top=0.97, bottom=0.36, wspace=0.50)
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0), columnspacing=0.9, handlelength=1.6, handletextpad=0.5)
    save(fig, "design_concept")


SHAPE_COLOURS = {
    "process": ("#B8E3DA", "#5FB3A3", "#3F8F80"),
    "alternative": ("#D6D3F2", "#8F89DD", "#6C66B8"),
    "secondary": ("#C6E0FF", "#66AAFF", "#4A86D6"),
    "data": ("#FFF2B3", "#FFD54F", "#D6B03A"),
    "document": ("#E6D5EE", "#A780BF", "#8A63A3"),
}


def _shape_vertices(kind: str, x: float, y: float, w: float, h: float) -> np.ndarray:
    """Outline of a flowchart shape with lower left corner (x, y), width w and height h."""
    if kind == "data":
        s = 0.10
        return np.array([(x + s, y + h), (x + w, y + h), (x + w - s, y), (x, y)])
    if kind == "alternative":
        s = 0.11
        return np.array([(x + s, y + h), (x + w - s, y + h), (x + w, y + h / 2), (x + w - s, y), (x + s, y), (x, y + h / 2)])
    if kind == "secondary":
        r = h / 2
        t = np.linspace(-np.pi / 2, np.pi / 2, 25)
        right = np.column_stack([x + w - r + r * np.cos(t), y + r + r * np.sin(t)])
        left = np.column_stack([x + r - r * np.cos(t), y + r - r * np.sin(t)])
        return np.vstack([right, left])
    if kind == "document":
        t = np.linspace(0.0, 1.0, 41)
        wave = np.column_stack([x + w * (1 - t), y + 0.035 * np.sin(2 * np.pi * t)])
        return np.vstack([[(x, y + h), (x + w, y + h)], wave])
    return np.array([(x, y + h), (x + w, y + h), (x + w, y), (x, y)])


def _shape(ax, kind: str, cx: float, cy: float, w: float, h: float, text: str) -> None:
    """Draw one flowchart shape centred on (cx, cy) with a vertical gradient and its label."""
    top, bottom, edge = SHAPE_COLOURS[kind]
    x, y = cx - w / 2, cy - h / 2
    outline = plt.Polygon(_shape_vertices(kind, x, y, w, h), closed=True, facecolor="none", edgecolor=edge, linewidth=0.6, zorder=3)
    ramp = np.linspace(0.0, 1.0, 64)[:, None, None]
    colours = (1 - ramp) * np.array(matplotlib.colors.to_rgb(top)) + ramp * np.array(matplotlib.colors.to_rgb(bottom))
    image = ax.imshow(colours, extent=(x - 0.01, x + w + 0.01, y - 0.05, y + h + 0.01), origin="upper", aspect="auto", interpolation="bicubic", zorder=2)
    ax.add_patch(outline)
    image.set_clip_path(outline)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=6.0, color="black", linespacing=1.12, zorder=4)


def _arrow(ax, start: tuple[float, float], end: tuple[float, float], head: bool = True) -> None:
    style = "-|>,head_length=0.45,head_width=0.2" if head else "-"
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle=style, color="#222222", linewidth=0.6, shrinkA=0, shrinkB=0), zorder=1)


def fig_overview() -> None:
    """Flow of the study from the inputs through the estimators to the exact error and the link-level checks.

    Parallelograms are inputs, wavy-bottom shapes are files, rectangles are the steps of this
    study (the delay spread and SNR, the designs from the delay spread and the analysis),
    hexagons are the estimators they are compared with, and the rounded shape is the check by
    simulation. Dots mark the junctions of the connecting lines.
    """
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.95))
    ax.set_axis_off()
    rows = [2.62, 2.05, 1.48, 0.91, 0.34]
    h = 0.44
    c1, w1 = 0.54, 1.00
    c2, w2 = 1.77, 1.04
    c3, w3 = 3.04, 1.24
    c4, w4 = 4.55, 1.08
    _shape(ax, "data", c1, rows[0], w1, h, "Pilot map\nNR, LTE, DVB-T2,\n64 subcarriers")
    _shape(ax, "data", c1, rows[1], w1, h, "SNR\n0 to 30 dB")
    _shape(ax, "data", c1, rows[2], w1, h, "Delay profile,\nexponential\nor measured")
    _shape(ax, "document", c1, rows[3] - 0.12, w1 - 0.1, h - 0.06, "NIST factory\nmeasurements")
    _arrow(ax, (c1, rows[3] - 0.12 + (h - 0.06) / 2), (c1, rows[2] - h / 2))

    _shape(ax, "process", c2, rows[2], w2, 0.56, "Delay spread\nand SNR, surveyed\nor from the pilot\ncorrelation")
    _shape(ax, "data", c2, rows[3] - 0.12, w2, h, "Pilots of $M$\nearlier symbols")
    _arrow(ax, (c2, rows[3] - 0.12 + h / 2), (c2, rows[2] - 0.28))

    designs = [
        ("alternative", "Interpolators and\ntransform-domain\nestimator"),
        ("alternative", "Wiener filter,\nprefix-wide profile"),
        ("process", "Wiener filter on an\nexponential profile, or\nuniform with the\nspan-rule width"),
        ("alternative", "Wiener filter on the\nestimated profile,\nsignificant taps"),
        ("alternative", "Wiener filter,\nmatched to the\nactual profile"),
    ]
    left_bus = c1 + w1 / 2 + 0.08
    for cy in rows[:3]:
        _arrow(ax, (c1 + w1 / 2 - 0.05, cy), (left_bus, cy), head=False)
    _arrow(ax, (left_bus, rows[0]), (left_bus, rows[4]), head=False)
    ax.plot([left_bus] * 3, rows[:3], "o", color="#222222", markersize=2.0, zorder=5)
    for cy, (kind, text) in zip(rows, designs):
        _shape(ax, kind, c3, cy, w3, h, text)
    for cy in (rows[0], rows[1], rows[4]):
        _arrow(ax, (left_bus, cy), (c3 - w3 / 2, cy))
    _arrow(ax, (left_bus, rows[2]), (c2 - w2 / 2, rows[2]))
    _arrow(ax, (c2 + w2 / 2, rows[2]), (c3 - w3 / 2, rows[2]))
    knee = c2 + w2 / 2 + 0.05
    _arrow(ax, (c2 + w2 / 2 - 0.05, rows[3] - 0.12), (knee, rows[3] - 0.12), head=False)
    _arrow(ax, (knee, rows[3] - 0.12), (knee, rows[3]), head=False)
    _arrow(ax, (knee, rows[3]), (c3 - w3 / 2, rows[3]))

    right_bus = c3 + w3 / 2 + 0.09
    for cy in rows:
        _arrow(ax, (c3 + w3 / 2, cy), (right_bus, cy), head=False)
    _arrow(ax, (right_bus, rows[0]), (right_bus, rows[4]), head=False)
    ax.plot([right_bus] * 4, rows[:4], "o", color="#222222", markersize=2.0, zorder=5)
    _shape(ax, "process", c4, rows[0], w4, h, "Exact error per\nsubcarrier and slot")
    _shape(ax, "process", c4, rows[1], w4, h, "Link-level measure,\nSNR loss")
    _shape(ax, "secondary", c4, rows[2], w4, h, "Monte Carlo check,\ncoded link")
    _shape(ax, "document", c4, rows[4], w4 - 0.1, h - 0.06, "Result files,\ntables and figures")
    _arrow(ax, (right_bus, rows[0]), (c4 - w4 / 2, rows[0]))
    _arrow(ax, (right_bus, rows[2]), (c4 - w4 / 2, rows[2]))
    _arrow(ax, (c4, rows[0] - h / 2), (c4, rows[1] + h / 2))
    _arrow(ax, (c4, rows[1] - h / 2), (c4, rows[2] + h / 2))
    _arrow(ax, (c4, rows[2] - h / 2), (c4, rows[4] + (h - 0.06) / 2))
    ax.set_xlim(0.0, DOUBLE)
    ax.set_ylim(0.06, 2.90)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    save(fig, "study_overview")


TIMEFREQ_LINES = [
    ("average, span rule at the pilot SNR", "averaging, span rule at the pilot SNR", "#9467bd", ":", "P"),
    ("average, span rule at the combined SNR", "averaging, span rule at the combined SNR", "#9467bd", "-", "P"),
    ("average, exponential at the combined SNR", "averaging, exponential", "#8c564b", "-", "s"),
    ("average, matched at the combined SNR", "averaging, matched", "#d62728", "-", "x"),
    ("time Wiener, span rule at the combined SNR", "time Wiener, span rule at the combined SNR", "#9467bd", "--", "o"),
    ("time Wiener, exponential at the combined SNR", "time Wiener, exponential", "#8c564b", "--", "^"),
]


def fig_timefreq(df: pd.DataFrame) -> None:
    """Loss relative to the best linear estimator over the slot, four DM-RS symbols, two speeds."""
    profile = "NIST automotive plant (132 ns)"
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.2), sharey=True)
    for ax, speed in zip(axes, (3.0, 30.0)):
        sub = df[(df.profile == profile) & (df.dmrs_symbols == 4) & (df.speed_kmh == speed)]
        for design, label, colour, style, marker in TIMEFREQ_LINES:
            s = sub[sub.design == design].sort_values("snr_db")
            ax.plot(s.snr_db, 10 * np.log10(s.error / s.optimal_error), color=colour, linestyle=style, marker=marker, label=label, markersize=2.6)
        nu = float(sub.doppler_hz.iloc[0])
        ax.set_title(f"{speed:.0f} km/h, maximum Doppler {nu:.0f} Hz", pad=2)
        ax.set_xlabel("SNR (dB)")
        ax.grid(True)
    axes[0].set_ylabel("Loss relative to the\nbest estimator (dB)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, columnspacing=1.2, handlelength=2.2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=1.0)
    save(fig, "timefreq_loss")


def fig_adaptive(a: pd.DataFrame, ref: pd.DataFrame) -> None:
    """Loss of the designs configured from earlier pilots against the number of symbols, three SNRs."""
    m = a.groupby(["grid", "profile", "snr_db", "n_symbols"])[["rule_estimated", "exponential_estimated", "profile_significant"]].mean().reset_index()
    m = m.merge(ref, on=["grid", "profile", "snr_db"])
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.15), sharey=True)
    for ax, snr in zip(axes, (5.0, 15.0, 25.0)):
        s = m[m.snr_db == snr]
        for col, label, colour, marker in (("rule_estimated", "span rule, estimated statistics", "#9467bd", "P"), ("exponential_estimated", "exponential, estimated statistics", "#8c564b", "s"), ("profile_significant", "Wiener, significant estimated cells", "#17becf", "o")):
            loss = 10 * np.log10(s[col] / s.matched)
            g = loss.groupby(s.n_symbols)
            ax.fill_between(g.median().index, g.min(), g.max(), color=colour, alpha=0.15, linewidth=0)
            ax.plot(g.median().index, g.median(), color=colour, marker=marker, label=label + " (median, range)")
        once = s.drop_duplicates(["grid", "profile"])
        ax.axhline(float(np.median(10 * np.log10(once.rule_true_statistics / once.matched))), color="#9467bd", linestyle=":", label="span rule, true statistics (median)")
        ax.axhline(float(np.median(10 * np.log10(once.prefix_wide / once.matched))), color="#ff7f0e", linestyle="-.", label="Wiener, prefix-wide (median)")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16, 64, 256])
        ax.set_xticklabels(["1", "4", "16", "64", "256"])
        ax.set_xlabel("Earlier symbols $M$")
        ax.set_title(f"SNR {snr:.0f} dB", pad=2)
        ax.set_ylim(0, 12)
        ax.grid(True)
    axes[0].set_ylabel("Loss relative to the\nmatched design (dB)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, columnspacing=1.5, handlelength=2.2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=0.8)
    save(fig, "adaptive_loss")


CODED_LINES = [
    ("perfect channel", "perfectly known channel", "#000000", "-", None),
    ("linear (constant edges)", "linear", "#1f77b4", "-", "s"),
    ("Wiener (uniform, prefix-wide)", "Wiener, prefix-wide", "#ff7f0e", "-.", "D"),
    ("Wiener (uniform, span rule)", "Wiener, span rule", "#9467bd", "-", "P"),
    ("Wiener (exponential profile)", "Wiener, exponential", "#8c564b", ":", "s"),
    ("Wiener (matched)", "Wiener, matched", "#d62728", "--", "x"),
]


def fig_coded(df: pd.DataFrame) -> None:
    """Block error rate of the coded link on the LTE map for the automotive-plant profile."""
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.2), sharey=True)
    for ax, modulation, title in zip(axes, ("qpsk", "16qam"), ("QPSK", "16-QAM")):
        sub = df[(df.grid == "LTE 20 MHz, CRS") & (df.profile == "NIST automotive plant (132 ns)") & (df.modulation == modulation)]
        for name, label, colour, style, marker in CODED_LINES:
            s = sub[sub.estimator == name].sort_values("snr_db")
            s = s[s.block_errors > 0]
            ax.semilogy(s.snr_db, s.bler, color=colour, linestyle=style, marker=marker, label=label, markersize=2.6)
        ax.axhline(0.1, color="#555555", linewidth=0.5, linestyle=":")
        ax.set_title(f"LTE CRS, automotive plant, {title}", pad=2)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylim(1e-3, 1.05)
        ax.grid(True, which="both")
    axes[0].set_ylabel("Block error rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, columnspacing=1.5, handlelength=2.2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=1.0)
    save(fig, "coded_bler")


def main() -> None:
    fig_overview()
    fig_concept()
    regime = pd.read_csv(RESULTS / "regime.csv")
    fig_regime(regime)
    if (RESULTS / "span.csv").exists():
        fig_span(pd.read_csv(RESULTS / "span_curves.csv"), pd.read_csv(RESULTS / "span.csv"))
    if (RESULTS / "rate.csv").exists():
        fig_rate(pd.read_csv(RESULTS / "rate.csv"))
    if (RESULTS / "per_tone.csv").exists():
        fig_per_tone(pd.read_csv(RESULTS / "per_tone.csv"))
    fig_profiles()
    if (RESULTS / "mismatch.csv").exists():
        fig_mismatch(pd.read_csv(RESULTS / "mismatch.csv"))
    if (RESULTS / "timefreq.csv").exists():
        fig_timefreq(pd.read_csv(RESULTS / "timefreq.csv"))
    if (RESULTS / "adaptive.csv").exists():
        fig_adaptive(pd.read_csv(RESULTS / "adaptive.csv"), pd.read_csv(RESULTS / "adaptive_reference.csv"))
    if (RESULTS / "coded.csv").exists():
        fig_coded(pd.read_csv(RESULTS / "coded.csv"))
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
