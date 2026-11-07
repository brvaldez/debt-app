import numpy as np
import pandas as pd
import pytest

from debtapp.clustering import (
    CLUSTER_FEATURES,
    cluster_states,
    k_diagnostics,
    state_features,
)


@pytest.fixture
def three_groups():
    """18 fake states in 3 well-separated groups; group 'H' is most delinquent."""
    rng = np.random.default_rng(1)
    rows, index = [], []
    for g, center in {"L": 0.0, "M": 10.0, "H": 20.0}.items():
        for i in range(6):
            rows.append(center + rng.normal(0, 0.3, len(CLUSTER_FEATURES)))
            index.append(f"{g}{i}")
    return pd.DataFrame(rows, index=index, columns=CLUSTER_FEATURES)


def test_cluster_states_finds_groups(three_groups):
    labels, profiles = cluster_states(three_groups, k=3)
    for g in "LMH":
        assert labels[labels.index.str.startswith(g)].nunique() == 1
    assert profiles["n_states"].sum() == 18


def test_labels_ordered_by_delinquency(three_groups):
    labels, profiles = cluster_states(three_groups, k=3)
    assert labels["H0"] == 0
    assert profiles["creditcard_delinq"].idxmax() == 0


def test_k_diagnostics_columns(three_groups):
    diag = k_diagnostics(three_groups)
    assert list(diag.columns) == ["k", "inertia", "silhouette"]
    assert len(diag) == 7
    assert diag.loc[diag["silhouette"].idxmax(), "k"] == 3


def test_deterministic(three_groups):
    a, _ = cluster_states(three_groups, k=4)
    b, _ = cluster_states(three_groups, k=4)
    assert a.equals(b)


def test_state_features_drops_incomplete():
    idx = pd.MultiIndex.from_tuples(
        [("AK", 2025), ("PR", 2025), ("AK", 2024)], names=["state", "year"]
    )
    panel = pd.DataFrame(1.0, index=idx, columns=CLUSTER_FEATURES + ["population"])
    panel.loc[("PR", 2025), "auto"] = np.nan
    X = state_features(panel, 2025)
    assert list(X.index) == ["AK"]
    assert list(X.columns) == CLUSTER_FEATURES
    assert X.attrs["dropped"] == ["PR"]
