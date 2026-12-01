"""The plot builder: turns model state into matplotlib figures (SDD 5.1)."""

import matplotlib

matplotlib.use("Agg")   # draw off-screen; Streamlit displays the finished figure

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

FIX_NOW = "#d62728"
DEFER = "#1f77b4"


def loss_curve(losses, x_max):
    """Loss against iteration (R16). The x-axis is fixed to x_max (the full run, or a zoomed-in
    window while stepping) so the curve grows across the plot instead of rescaling every frame."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(range(1, len(losses) + 1), losses, color="#1f77b4", linewidth=2,
            marker="o" if len(losses) <= 60 else None, markersize=4)   # dots show single steps
    ax.set_xlim(0, x_max)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # no "iteration 2.5" when zoomed in
    ax.set_ylim(0, max(0.75, max(losses, default=0) * 1.05))
    ax.set_xlabel("iteration")
    ax.set_ylabel("log loss (mistake score)")
    ax.grid(alpha=0.3)
    if losses:
        ax.annotate(f"{losses[-1]:.4f}", (len(losses), losses[-1]),
                    textcoords="offset points", xytext=(6, 6), fontsize=9)
    fig.tight_layout()
    return fig


def weights_chart(weights, labels, before=None):
    """One bar per feature: right pushes toward FIX NOW, left toward DEFER. The axis only ever
    widens in whole steps, so the bars visibly grow as the model learns. If before is given,
    the old weights are drawn as outlines behind the new ones."""
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.barh(labels, weights, color=[FIX_NOW if w > 0 else DEFER for w in weights])
    if before is not None:
        ax.barh(labels, before, fill=False, edgecolor="black", linestyle="--", linewidth=1,
                label="before this step")
        ax.legend(loc="lower right", fontsize=8)
    ax.invert_yaxis()                                  # first feature at the top
    lim = max(1.0, float(np.ceil(np.abs(weights).max())))
    ax.set_xlim(-lim, lim)
    ax.axvline(0, color="#888", linewidth=1)
    ax.set_xlabel("← pushes toward DEFER        pushes toward FIX NOW →", fontsize=9)
    ax.tick_params(axis="y", labelsize=9)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def one_weight_curve(values, losses, now, slope, step_to, tried, label):
    """Loss against one weight, with every other weight frozen. The slope at the current dot is
    that weight's gradient, and the arrow is where the next Adjust moves it: downhill."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(values, losses, color="#666", linewidth=2, label="mistake score for each value")
    loss_at = lambda w: float(np.interp(w, values, losses))
    best = values[int(np.argmin(losses))]
    ax.axvline(best, linestyle=":", color="#2ca02c", linewidth=1.5, label="lowest point")
    span = (values[-1] - values[0]) / 12               # draw the slope as a short line
    xs = np.array([now - span, now + span])
    ax.plot(xs, loss_at(now) + slope * (xs - now), color="#ff7f0e", linewidth=2.5,
            label=f"slope = gradient ({slope:+.3f})")
    if abs(step_to - now) > 1e-9:
        ax.annotate("", xy=(step_to, loss_at(step_to)), xytext=(now, loss_at(now)),
                    arrowprops=dict(arrowstyle="->", color=FIX_NOW, linewidth=2))
    ax.scatter([step_to], [loss_at(step_to)], s=60, color=FIX_NOW, zorder=5,
               label="after the next Adjust")   # still visible when the step is tiny
    ax.scatter([now], [loss_at(now)], s=80, color="black", zorder=4, label="the model now")
    ax.scatter([tried], [loss_at(tried)], s=90, marker="D", facecolor="none", zorder=4,
               edgecolor="#9467bd", linewidth=2, label="your value")
    ax.set_xlim(values[0], values[-1])
    ax.set_xlabel(f"weight for: {label}", fontsize=9)
    ax.set_ylabel("mistake score (loss)", fontsize=9)
    ax.legend(fontsize=8, loc="upper center", ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def threshold_curve(thresholds, precision, recall, t):
    """Precision and recall for every threshold, with the one the learner picked marked. Lower
    the threshold and more rows are called FIX NOW: recall goes up and precision goes down."""
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(thresholds, recall, color=FIX_NOW, linewidth=2,
            label="recall: real FIX NOW rows it caught")
    ax.plot(thresholds, precision, color=DEFER, linewidth=2,
            label="precision: FIX NOW calls that were right")
    ax.axvline(t, color="black", linestyle="--", linewidth=1.5, label=f"your threshold ({t:.2f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("threshold (FIX NOW when the chance is at least this)", fontsize=9)
    ax.set_ylabel("share", fontsize=9)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def sigmoid_curve(z, p, label):
    """The S-curve that turns a score into a probability, with one vulnerability on it. The
    dot is colored by the real answer, so a dot on the wrong side of the line is a mistake."""
    zs = np.linspace(-6, 6, 200)
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(zs, 1 / (1 + np.exp(-zs)), color="#666", linewidth=2)
    ax.axhline(0.5, linestyle="--", color="#999", linewidth=1)
    ax.text(-5.8, 0.55, "above the line: says FIX NOW", fontsize=8, color="#555")
    ax.text(-5.8, 0.40, "below the line: says DEFER", fontsize=8, color="#555")
    ax.scatter([np.clip(z, -6, 6)], [p], s=90, zorder=3, edgecolor="black",
               color=FIX_NOW if label else DEFER,
               label=f"real answer: {'FIX NOW' if label else 'DEFER'}")
    ax.set_xlim(-6, 6)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("score = Xw + b", fontsize=9)
    ax.set_ylabel("chance of FIX NOW", fontsize=9)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
