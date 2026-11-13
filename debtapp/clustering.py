"""Q4: group states by debt profile with K-Means."""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# Per-capita balances and % 90+ days delinquent, by debt type.
CLUSTER_FEATURES = [
    "auto", "creditcard", "mortgage", "studentloan",
    "auto_delinq", "creditcard_delinq", "mortgage_delinq", "studentloan_delinq",
]
SEED = 42


def state_features(panel: pd.DataFrame, year: int) -> pd.DataFrame:
    """One row per state for `year`. States with any blank are dropped and
    listed in X.attrs["dropped"] so the page can say which."""
    X = panel.xs(year, level="year")[CLUSTER_FEATURES]
    dropped = sorted(X.index[X.isna().any(axis=1)])
    X = X.dropna()
    X.attrs["dropped"] = dropped
    return X


def _kmeans(k: int) -> KMeans:
    return KMeans(n_clusters=k, n_init=10, random_state=SEED)


def k_diagnostics(X: pd.DataFrame, k_range: range = range(2, 9)) -> pd.DataFrame:
    """Inertia (elbow) and silhouette score for each k, on standardized data."""
    Z = StandardScaler().fit_transform(X)
    rows = []
    for k in k_range:
        km = _kmeans(k).fit(Z)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Z, km.labels_)})
    return pd.DataFrame(rows)


def cluster_states(X: pd.DataFrame, k: int = 4) -> tuple[pd.Series, pd.DataFrame]:
    """Cluster labels per state and a profile table of cluster means.

    Labels are renumbered so cluster 0 has the highest mean credit card
    delinquency, which keeps colors stable as k changes.
    """
    Z = StandardScaler().fit_transform(X)
    raw = pd.Series(_kmeans(k).fit_predict(Z), index=X.index)

    order = X.groupby(raw)["creditcard_delinq"].mean().sort_values(ascending=False).index
    labels = raw.map({old: new for new, old in enumerate(order)}).rename("cluster")

    profiles = X.groupby(labels).mean()
    profiles["n_states"] = labels.value_counts().sort_index()
    return labels, profiles


def cluster_history(panel: pd.DataFrame, k: int) -> pd.DataFrame:
    """Group label of every state in every year (states x years).

    Because group 0 is always the highest card delinquency group, a column
    means the same thing in every year. Blank where a state lacks data.
    """
    years = sorted(panel.index.get_level_values("year").unique())
    states = sorted(panel.index.get_level_values("state").unique())
    out = pd.DataFrame(index=states, columns=years, dtype=float)
    for year in years:
        labels, _ = cluster_states(state_features(panel, year), k)
        out.loc[labels.index, year] = labels
    return out
