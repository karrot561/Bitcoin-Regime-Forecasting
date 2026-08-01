from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import reliability_table


def create_core_figures(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    output_dir: str | Path,
    regime_probabilities: pd.DataFrame | None = None,
    max_reliability_models: int = 5,
) -> list[Path]:
    """Generate deterministic publication-source figures from immutable outputs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    if metrics.empty:
        return paths

    for period in metrics["period"].unique():
        subset = metrics[metrics["period"] == period].sort_values("log_loss")
        fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(subset))))
        ax.barh(subset["model"], subset["log_loss"])
        ax.invert_yaxis()
        ax.set_xlabel("Log loss (lower is better)")
        ax.set_title(f"Probabilistic forecast performance — {period}")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        path = output_dir / f"log_loss_{period}.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

        top_models = subset.head(max_reliability_models)["model"].tolist()
        period_pred = predictions[
            np.where(predictions["is_holdout"], "holdout", "development") == period
        ]
        fig, ax = plt.subplots(figsize=(7.5, 6.0))
        ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0, label="Perfect calibration")
        for model in top_models:
            frame = period_pred[period_pred["model"] == model].sort_values("bar_close")
            if len(frame) < 20:
                continue
            table = reliability_table(frame["target"].to_numpy(), frame["probability"].to_numpy(), 10)
            ax.plot(table["mean_probability"], table["observed_rate"], marker="o", label=model)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed positive-return frequency")
        ax.set_title(f"Reliability diagram — {period}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        path = output_dir / f"reliability_{period}.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    if regime_probabilities is not None and not regime_probabilities.empty:
        outer = regime_probabilities[regime_probabilities["split"] == "outer_test"].copy()
        for kind in sorted(outer["regime_kind"].dropna().unique()):
            kind_frame = outer[outer["regime_kind"] == kind]
            latest_fold = sorted(kind_frame["fold"].unique())[-1]
            frame = kind_frame[kind_frame["fold"] == latest_fold].sort_values("bar_close")
            q_cols = sorted(
                [c for c in frame if c.startswith("regime_q")],
                key=lambda c: int(c.replace("regime_q", "")),
            )
            fig, ax = plt.subplots(figsize=(11, 4.5))
            ax.stackplot(frame["bar_close"], *[frame[c] for c in q_cols], labels=q_cols)
            ax.set_ylim(0, 1)
            ax.set_ylabel("Filtered state probability")
            ax.set_title(f"{kind.upper()} filtered probabilities — {latest_fold}")
            ax.legend(loc="upper left", ncols=min(4, len(q_cols)), fontsize=8)
            fig.tight_layout()
            path = output_dir / f"regime_probabilities_{kind}_{latest_fold}.png"
            fig.savefig(path, dpi=200, bbox_inches="tight")
            plt.close(fig)
            paths.append(path)
    return paths
