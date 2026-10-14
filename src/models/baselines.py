"""
Naive baselines that any model has to beat to be worth using.

Each baseline follows a small fit(df, y) / predict(df) interface on the full
stage-2 DataFrame, since they need columns (municipality, plot lag) that are
not model features.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


class Persistence:
    """This year's change for a plot equals its change last year."""

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "Persistence":
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return df["prev_year_pct_change"].to_numpy()


class GroupMean:
    """
    Mean training change for rows sharing the same `keys` (for example
    municipality and year). Unseen groups fall back to the overall training
    mean.
    """

    def __init__(self, keys: list[str]):
        self.keys = keys

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "GroupMean":
        self.means_ = pd.Series(y.to_numpy(), index=pd.MultiIndex.from_frame(df[self.keys])).groupby(level=self.keys).mean()
        self.fallback_ = float(y.mean())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        idx = pd.MultiIndex.from_frame(df[self.keys])
        return self.means_.reindex(idx).fillna(self.fallback_).to_numpy()


class DampedPersistence:
    """
    Last year's change shrunk toward the mean: y = a + b * lag, with a and b
    fitted on the training rows (an AR(1) in annual changes). Plain
    persistence is the special case a = 0, b = 1.
    """

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "DampedPersistence":
        self.b_, self.a_ = np.polyfit(df["prev_year_pct_change"].to_numpy(), y.to_numpy(), 1)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.a_ + self.b_ * df["prev_year_pct_change"].to_numpy()


class SameYearNeighbours:
    """
    Mean change of the k nearest training plots in the same valuation year.
    The models see other plots' same-year outcomes in the cross-sectional
    splits; this baseline gets the same information, so the comparison is
    fair. Undefined (NaN) when the training data has no rows for that year,
    as in forecasting.
    """

    def __init__(self, k: int = 5):
        self.k = k

    @staticmethod
    def _xy(df: pd.DataFrame) -> np.ndarray:
        # Equirectangular km; accurate enough to rank neighbours within Kyushu.
        lat = df["latitude"].to_numpy()
        return np.column_stack([df["longitude"].to_numpy() * 111.32 * np.cos(np.radians(32.8)), lat * 110.57])

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "SameYearNeighbours":
        self.train_ = {year: (self._xy(g), y.loc[g.index].to_numpy()) for year, g in df.groupby("valuation_year")}
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        out = np.full(len(df), np.nan)
        for year, g in df.groupby("valuation_year"):
            if year not in self.train_:
                continue
            xy, values = self.train_[year]
            nn = NearestNeighbors(n_neighbors=min(self.k, len(values))).fit(xy)
            idx = nn.kneighbors(self._xy(g), return_distance=False)
            out[df.index.get_indexer(g.index)] = values[idx].mean(axis=1)
        return out


class TrainingMean:
    """Every plot gets the mean change of the training rows."""

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "TrainingMean":
        self.mean_ = float(y.mean())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.mean_)


def build_baselines() -> dict:
    """Name -> unfitted baseline. Names are what appears in model_comparison.csv."""
    return {
        "Persistence (last year's change)": Persistence(),
        "Damped persistence (fitted AR(1))": DampedPersistence(),
        "Nearest plots' same-year change": SameYearNeighbours(),
        "Municipality-year mean": GroupMean(["municipality", "valuation_year"]),
        "Training mean": TrainingMean(),
    }
