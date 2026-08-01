from __future__ import annotations

import numpy as np
import pandas as pd


def positions_from_probabilities(p: np.ndarray, tau: float | np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    tau_array = np.asarray(tau, dtype=float)
    return np.where(p > 0.5 + tau_array, 1.0, np.where(p < 0.5 - tau_array, -1.0, 0.0))


def strategy_returns(
    p: np.ndarray,
    open_to_open_return: np.ndarray,
    tau: float | np.ndarray,
    cost_bps: float,
    initial_position: float = 0.0,
) -> pd.DataFrame:
    pos = positions_from_probabilities(p, tau)
    prev = np.r_[float(initial_position), pos[:-1]]
    turnover = np.abs(pos - prev)
    gross = pos * np.asarray(open_to_open_return, dtype=float)
    net = gross - (cost_bps / 10000.0) * turnover
    return pd.DataFrame({"position": pos, "turnover": turnover, "gross_return": gross, "net_return": net})


def select_probability_band(
    validation_probability: np.ndarray,
    validation_return: np.ndarray,
    cost_bps: float,
    tau_grid: list[float] | np.ndarray,
) -> tuple[float, pd.DataFrame]:
    """Select the no-trade probability band using validation net log return only."""
    rows = []
    for tau in np.asarray(tau_grid, dtype=float):
        result = strategy_returns(validation_probability, validation_return, tau, cost_bps)
        rows.append({
            "tau": float(tau),
            "cost_bps": float(cost_bps),
            "validation_net_log_return": float(result["net_return"].sum()),
            "validation_turnover": float(result["turnover"].sum()),
        })
    table = pd.DataFrame(rows).sort_values(
        ["validation_net_log_return", "validation_turnover", "tau"],
        ascending=[False, True, False],
    ).reset_index(drop=True)
    return float(table.loc[0, "tau"]), table


def economic_metrics(
    returns: np.ndarray,
    turnover: np.ndarray,
    positions: np.ndarray | None = None,
    periods_per_year: int = 6 * 365,
) -> dict[str, float]:
    r = np.asarray(returns, dtype=float)
    turnover = np.asarray(turnover, dtype=float)
    valid = np.isfinite(r)
    r = r[valid]
    turnover = turnover[valid]
    positions_array = None if positions is None else np.asarray(positions, dtype=float)[valid]
    if len(r) == 0:
        return {key: np.nan for key in [
            "annualized_log_return", "annualized_volatility", "sharpe_zero_rf",
            "max_drawdown", "mean_turnover", "total_turnover", "active_fraction",
            "position_changes",
        ]}
    equity = np.exp(np.cumsum(r))
    peak = np.maximum.accumulate(equity)
    drawdown = equity / peak - 1.0
    ann_return = float(np.mean(r) * periods_per_year)
    ann_vol = float(np.std(r, ddof=1) * np.sqrt(periods_per_year)) if len(r) > 1 else np.nan
    active = np.mean(np.abs(positions_array) > 0) if positions_array is not None else np.nan
    return {
        "annualized_log_return": ann_return,
        "annualized_volatility": ann_vol,
        "sharpe_zero_rf": ann_return / ann_vol if ann_vol and ann_vol > 0 else np.nan,
        "max_drawdown": float(np.min(drawdown)),
        "mean_turnover": float(np.mean(turnover)),
        "total_turnover": float(np.sum(turnover)),
        "active_fraction": float(active),
        "position_changes": int(np.sum(turnover > 0)),
    }


def summarize_economic_predictions(
    predictions: pd.DataFrame,
    costs_bps: list[float],
    periods_per_year: int = 6 * 365,
) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    working = predictions.assign(
        period=np.where(predictions["is_holdout"], "holdout", "development")
    )
    for (period, model), group in working.groupby(["period", "model"]):
        group = group.sort_values("bar_close")
        for cost in costs_bps:
            tau_col = f"economic_tau_{int(cost)}bps"
            tau = group[tau_col].to_numpy(float) if tau_col in group else np.zeros(len(group))
            strategy = strategy_returns(
                group["probability"].to_numpy(), group["open_to_open_forward"].to_numpy(),
                tau, float(cost),
            )
            metrics = economic_metrics(
                strategy["net_return"].to_numpy(), strategy["turnover"].to_numpy(),
                strategy["position"].to_numpy(), periods_per_year,
            )
            rows.append({
                "period": period, "model": model, "cost_bps": float(cost),
                "n": len(group), "mean_tau": float(np.mean(tau)), **metrics,
            })
    return pd.DataFrame(rows)
