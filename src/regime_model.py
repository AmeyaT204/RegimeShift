"""
regime_model.py
HMM-based regime detection (Bull / Bear / Crisis) via hmmlearn.
"""

import pandas as pd
from hmmlearn.hmm import GaussianHMM


def fit_hmm(feature_matrix: pd.DataFrame, n_states: int = 3, random_state: int = 42):
    """
    Fit a GaussianHMM on an already-scaled feature matrix.
    Returns the fitted model. Caller is responsible for making sure
    feature_matrix only contains in-window (train) data.
    """
    model = GaussianHMM(
        n_components=n_states,
        covariance_type="diag",
        n_iter=1000,
        random_state=random_state,
    )
    model.fit(feature_matrix.values)
    return model


def predict_states(model, feature_matrix: pd.DataFrame) -> pd.Series:
    """Viterbi-decode the most likely state sequence for the given features."""
    states = model.predict(feature_matrix.values)
    return pd.Series(states, index=feature_matrix.index, name="state")


def label_states(model, feature_matrix: pd.DataFrame, vol_col: str = "vol_1m") -> dict:
    """
    Map raw HMM state indices (0, 1, 2, ...) to human labels based on average
    volatility per state: highest avg vol -> Crisis, lowest -> Bull, middle ->
    Bear. Clean for n_states == 3; falls back to generic ranked names otherwise.
    """
    states = predict_states(model, feature_matrix)
    df = feature_matrix.copy()
    df["state"] = states
    avg_vol = df.groupby("state")[vol_col].mean().sort_values()

    ordered = avg_vol.index.tolist()  # low -> high vol
    mapping = {}
    if len(ordered) == 3:
        mapping = {ordered[0]: "Bull", ordered[1]: "Bear", ordered[2]: "Crisis"}
    else:
        for i, state_id in enumerate(ordered):
            mapping[state_id] = f"Regime_{i}"
    return mapping


def get_regime_series(model, feature_matrix: pd.DataFrame, vol_col: str = "vol_1m") -> pd.Series:
    """Full pipeline: predict raw states, map to names, return labeled Series."""
    states = predict_states(model, feature_matrix)
    mapping = label_states(model, feature_matrix, vol_col=vol_col)
    return states.map(mapping).rename("regime")


def transition_matrix(model) -> pd.DataFrame:
    """Return the model's transition matrix as a labeled DataFrame."""
    n = model.transmat_.shape[0]
    labels = [f"state_{i}" for i in range(n)]
    return pd.DataFrame(model.transmat_, index=labels, columns=labels)
