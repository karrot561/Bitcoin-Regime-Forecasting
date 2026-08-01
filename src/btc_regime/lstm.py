from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from .preprocessing import RobustFoldPreprocessor
from .utils import clip_prob, set_global_seed


def make_sequences(X: np.ndarray, y: np.ndarray | None, sequence_length: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    X = np.asarray(X, dtype=np.float32)
    if len(X) < sequence_length:
        raise ValueError("Not enough rows for requested sequence length")
    seq = np.stack([X[i - sequence_length + 1 : i + 1] for i in range(sequence_length - 1, len(X))])
    indices = np.arange(sequence_length - 1, len(X))
    target = None if y is None else np.asarray(y)[indices]
    return seq, target, indices


@dataclass
class LSTMEnsemble:
    models: list[Any]
    preprocessor: RobustFoldPreprocessor
    feature_cols: list[str]
    sequence_length: int
    device: str
    params: dict[str, Any]

    def predict_proba(self, history_and_test: pd.DataFrame, test_start_index: int) -> np.ndarray:
        import torch

        X = self.preprocessor.transform(history_and_test[self.feature_cols]).to_numpy(dtype=np.float32)
        seq, _, indices = make_sequences(X, None, self.sequence_length)
        keep = indices >= test_start_index
        tensor = torch.from_numpy(seq[keep]).to(self.device)
        all_prob = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                all_prob.append(torch.sigmoid(model(tensor)).cpu().numpy().ravel())
        return clip_prob(np.mean(all_prob, axis=0))


def _build_network(n_features: int, hidden_size: int = 32, dropout: float = 0.1):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden_size, num_layers=1, batch_first=True)
            self.dropout = nn.Dropout(dropout)
            self.hidden = nn.Linear(hidden_size, 16)
            self.output = nn.Linear(16, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            h = self.dropout(out[:, -1, :])
            h = torch.relu(self.hidden(h))
            return self.output(h).squeeze(-1)

    return Net()


def fit_lstm_ensemble(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    feature_cols: list[str],
    learning_rate: float,
    seeds: list[int],
    sequence_length: int = 42,
    hidden_size: int = 32,
    dropout: float = 0.1,
    batch_size: int = 128,
    max_epochs: int = 50,
    patience: int = 7,
) -> tuple[LSTMEnsemble, pd.DataFrame]:
    try:
        import os
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
        # PyTorch can default to dozens of CPU threads, which is dramatically slower
        # for this small recurrent network on laptops and shared notebook kernels.
        torch.set_num_threads(max(1, min(4, int(os.getenv("BTC_REGIME_TORCH_THREADS", "4")))))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # Inter-op threads can only be set before parallel work begins.
            pass
    except ImportError as exc:
        raise ImportError("Install torch from requirements.txt to run LSTM robustness models") from exc

    prep = RobustFoldPreprocessor().fit(train[feature_cols])
    Xtr = prep.transform(train[feature_cols]).to_numpy(dtype=np.float32)
    ytr = train["target"].astype(int).to_numpy(dtype=np.float32)
    combined = pd.concat([train.tail(sequence_length - 1), validation], ignore_index=True)
    Xva_full = prep.transform(combined[feature_cols]).to_numpy(dtype=np.float32)
    yva_full = combined["target"].astype(int).to_numpy(dtype=np.float32)
    Xtr_seq, ytr_seq, _ = make_sequences(Xtr, ytr, sequence_length)
    Xva_seq, yva_seq, va_indices = make_sequences(Xva_full, yva_full, sequence_length)
    keep = va_indices >= sequence_length - 1
    Xva_seq, yva_seq = Xva_seq[keep], yva_seq[keep]

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    models, history_rows = [], []
    best_epochs: dict[int, int] = {}
    for seed in seeds:
        set_global_seed(seed)
        model = _build_network(len(feature_cols), hidden_size, dropout).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.BCEWithLogitsLoss()
        loader = DataLoader(
            TensorDataset(torch.from_numpy(Xtr_seq), torch.from_numpy(ytr_seq)),
            batch_size=batch_size, shuffle=False, drop_last=False,
        )
        Xv = torch.from_numpy(Xva_seq).to(device)
        best_state, best_loss, best_epoch, stale = None, np.inf, 0, 0
        for epoch in range(max_epochs):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            model.eval()
            with torch.no_grad():
                pv = torch.sigmoid(model(Xv)).cpu().numpy()
            val_loss = log_loss(yva_seq.astype(int), clip_prob(pv), labels=[0, 1])
            history_rows.append({"seed": seed, "epoch": epoch + 1, "validation_logloss": val_loss})
            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch + 1
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_state is None:
            raise RuntimeError("LSTM failed to create a valid checkpoint")
        model.load_state_dict(best_state)
        model.to(device)
        models.append(model)
        best_epochs[int(seed)] = int(best_epoch)
    ensemble = LSTMEnsemble(
        models, prep, feature_cols, sequence_length, device,
        {"learning_rate": learning_rate, "seeds": seeds, "best_epochs": best_epochs},
    )
    return ensemble, pd.DataFrame(history_rows)


def fit_lstm_fixed_epochs(
    train: pd.DataFrame,
    feature_cols: list[str],
    learning_rate: float,
    seeds: list[int],
    epochs_by_seed: dict[int, int],
    sequence_length: int = 42,
    hidden_size: int = 32,
    dropout: float = 0.1,
    batch_size: int = 128,
) -> LSTMEnsemble:
    """Refit the selected architecture on all available training observations."""
    import os
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.set_num_threads(max(1, min(4, int(os.getenv("BTC_REGIME_TORCH_THREADS", "4")))))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    prep = RobustFoldPreprocessor().fit(train[feature_cols])
    X = prep.transform(train[feature_cols]).to_numpy(dtype=np.float32)
    y = train["target"].astype(int).to_numpy(dtype=np.float32)
    Xseq, yseq, _ = make_sequences(X, y, sequence_length)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    models = []
    for seed in seeds:
        set_global_seed(int(seed))
        model = _build_network(len(feature_cols), hidden_size, dropout).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.BCEWithLogitsLoss()
        loader = DataLoader(
            TensorDataset(torch.from_numpy(Xseq), torch.from_numpy(yseq)),
            batch_size=batch_size, shuffle=False, drop_last=False,
        )
        epochs = max(1, int(epochs_by_seed.get(int(seed), np.median(list(epochs_by_seed.values())))))
        for _ in range(epochs):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        models.append(model)
    return LSTMEnsemble(
        models, prep, feature_cols, sequence_length, device,
        {"learning_rate": learning_rate, "seeds": seeds, "fixed_epochs": epochs_by_seed},
    )


def tune_lstm_robustness(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    inner_folds: list[Any],
    learning_rates: list[float],
    seeds: list[int],
    sequence_length: int = 42,
    hidden_size: int = 32,
    dropout: float = 0.1,
    batch_size: int = 128,
    max_epochs: int = 50,
    patience: int = 7,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Tune and evaluate the small LSTM robustness model chronologically.

    The latest valid inner fold is used as an early-stopping/calibration period.  The
    LSTM is deliberately a robustness model rather than a large architecture search:
    only the learning rate is tuned, then the selected architecture is refit across
    the prespecified seed ensemble.  This keeps the computation practical on Apple
    Silicon while retaining a genuine sequential benchmark.
    """
    valid = []
    for fold in inner_folds:
        tr = train[(train["bar_close"] >= fold.train_start) & (train["bar_close"] < fold.train_end)].copy()
        va = train[(train["bar_close"] >= fold.test_start) & (train["bar_close"] < fold.test_end)].copy()
        if "label_end_time" in tr:
            tr = tr[tr["label_end_time"] <= fold.train_end]
        if len(tr) >= max(500, sequence_length * 5) and len(va) >= 50:
            valid.append((fold, tr.reset_index(drop=True), va.reset_index(drop=True)))
    if not valid:
        raise RuntimeError("No valid chronological fold is available for LSTM robustness tuning")

    # Use the penultimate valid quarter for architecture/epoch selection and the
    # latest quarter for calibration.  This avoids calibrating on the same labels
    # that determined early stopping whenever at least two folds are available.
    tuning_fold, tuning_train, tuning_validation = valid[-2] if len(valid) >= 2 else valid[-1]
    calibration_fold, calibration_train, calibration_validation = valid[-1]

    tuning_rows: list[dict[str, float | str]] = []
    tuning_seed = [int(seeds[0])]
    best: tuple[float, float] | None = None
    for lr in learning_rates:
        ensemble, history = fit_lstm_ensemble(
            tuning_train, tuning_validation, feature_cols, float(lr), tuning_seed,
            sequence_length, hidden_size, dropout, batch_size, max_epochs, patience,
        )
        combined = pd.concat([tuning_train.tail(sequence_length - 1), tuning_validation], ignore_index=True)
        probability = ensemble.predict_proba(combined, sequence_length - 1)
        score = float(log_loss(tuning_validation["target"].astype(int), probability, labels=[0, 1]))
        tuning_rows.append({
            "learning_rate": float(lr), "validation_logloss": score,
            "validation_fold": tuning_fold.name, "epochs": int(history["epoch"].max()),
        })
        if best is None or score < best[0]:
            best = (score, float(lr))
    if best is None:
        raise RuntimeError("LSTM learning-rate tuning failed")

    selected_lr = best[1]
    # Determine seed-specific stopping epochs using only the tuning fold.
    tuning_ensemble, _ = fit_lstm_ensemble(
        tuning_train, tuning_validation, feature_cols, selected_lr, [int(s) for s in seeds],
        sequence_length, hidden_size, dropout, batch_size, max_epochs, patience,
    )
    best_epochs = {int(k): int(v) for k, v in tuning_ensemble.params["best_epochs"].items()}

    # Generate a distinct chronological calibration set with fixed epochs.
    calibration_ensemble = fit_lstm_fixed_epochs(
        calibration_train, feature_cols, selected_lr, [int(s) for s in seeds], best_epochs,
        sequence_length, hidden_size, dropout, batch_size,
    )
    combined_calibration = pd.concat(
        [calibration_train.tail(sequence_length - 1), calibration_validation], ignore_index=True
    )
    validation_probability = calibration_ensemble.predict_proba(
        combined_calibration, sequence_length - 1
    )
    validation_predictions = pd.DataFrame({
        "bar_close": calibration_validation["bar_close"].to_numpy(),
        "target": calibration_validation["target"].astype(int).to_numpy(),
        "prob": validation_probability,
        "open_to_open_forward": calibration_validation["open_to_open_forward"].to_numpy(),
    })

    # Refit on the complete outer training sample for the fixed selected epochs.
    final_ensemble = fit_lstm_fixed_epochs(
        train.reset_index(drop=True), feature_cols, selected_lr, [int(s) for s in seeds],
        best_epochs, sequence_length, hidden_size, dropout, batch_size,
    )
    combined_test = pd.concat([train.tail(sequence_length - 1), test], ignore_index=True)
    test_probability = final_ensemble.predict_proba(combined_test, sequence_length - 1)
    tuning = pd.DataFrame(tuning_rows).sort_values("validation_logloss").reset_index(drop=True)
    tuning["selected"] = tuning["learning_rate"].eq(selected_lr)
    tuning["ensemble_seeds"] = ",".join(map(str, seeds))
    tuning["selected_epochs_by_seed"] = str(best_epochs)
    tuning["calibration_fold"] = calibration_fold.name
    tuning["training_rows"] = len(train)
    tuning["calibration_rows"] = len(calibration_validation)
    return test_probability, validation_predictions, tuning
