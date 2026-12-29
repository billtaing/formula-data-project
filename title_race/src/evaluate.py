"""
Scores title predictions with walk-forward testing, and holds the two baselines
that every other model has to beat.

Run from anywhere:
    python title_race/src/evaluate.py

A model is any object with two methods:
    fit(train)      learns from the title situations of earlier seasons
    predict(state)  gives each row a title probability, adding up to 1 per round

Both receive the table made by title_situations().
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

FIRST_TEST_SEASON = 2015
LAST_TEST_SEASON = 2025       # 2026 is held out until every choice is locked
FLOOR = 0.001                 # lowest probability a driver can be given when scored
WIN_POINTS = 25               # gaps are measured in race wins, to keep numbers small

ROUND = ["season", "round"]   # one prediction is made per season and round


def title_situations(last_season: int = LAST_TEST_SEASON) -> pd.DataFrame:
    """
    The title race after each round, one row per driver who has raced so far.

    gap: points behind the leader | races_left: rounds still to come
    champion: whether the driver won the title that season

    The final round is left out, because the title is already decided by then.
    """
    results = pd.concat([pd.read_parquet(DATA_DIR / f"{name}.parquet") for name in ("races", "sprints")])
    results = results[results["season"] <= last_season]

    seasons = []
    for season, df in results.groupby("season"):
        # one row per round, one column per driver; empty until a driver's first race
        earned = df.pivot_table(index="round", columns="driverId", values="points", aggfunc="sum")
        raced = earned.notna().cummax()
        points = earned.fillna(0).cumsum()
        champion = points.iloc[-1].idxmax()

        table = points.where(raced).stack().dropna().rename("points").reset_index()
        table.insert(0, "season", season)
        table["gap"] = table.groupby("round")["points"].transform("max") - table["points"]
        table["races_left"] = points.index.max() - table["round"]
        table["champion"] = table["driverId"] == champion
        seasons.append(table[table["races_left"] > 0])
    return pd.concat(seasons, ignore_index=True)


def score(state: pd.DataFrame, prob: np.ndarray) -> pd.DataFrame:
    """Log loss and Brier score for each round (lower is better)."""
    df = state[ROUND + ["champion"]].assign(p=np.asarray(prob))
    if not np.allclose(df.groupby(ROUND)["p"].sum(), 1):
        raise ValueError("Title probabilities must add up to 1 in every round")

    # raise tiny probabilities to the floor, then make each round add up to 1 again
    df["p"] = df["p"].clip(lower=FLOOR)
    df["p"] /= df.groupby(ROUND)["p"].transform("sum")

    df["log_loss"] = -np.log(df["p"]) * df["champion"]       # only the champion's row counts
    df["brier"] = (df["p"] - df["champion"]) ** 2
    return df.groupby(ROUND)[["log_loss", "brier"]].sum()


def walk_forward(model, situations: pd.DataFrame) -> pd.DataFrame:
    """Trains on all earlier seasons, tests on the next one, then moves forward a season."""
    scores = []
    for season in range(FIRST_TEST_SEASON, LAST_TEST_SEASON + 1):
        train = situations[situations["season"] < season]
        test = situations[situations["season"] == season]
        model.fit(train)
        # the model never sees who won the test season
        scores.append(score(test, model.predict(test.drop(columns="champion"))))
    return pd.concat(scores)


class EqualChances:
    """Baseline 1: every driver gets the same probability."""

    def fit(self, train):
        return self

    def predict(self, state):
        return 1 / state.groupby(ROUND)["gap"].transform("size").to_numpy()


class PointsGap:
    """
    Baseline 2: a softmax over the drivers (conditional logit).

    value = -(a * gap + b * gap / races_left)
    probability = exp(value) / sum of exp(value) over all drivers that round

    b lets a gap hurt more when few races are left. In every training set so far
    the best b is 0, so in practice only the size of the gap matters.
    fit() picks the a and b with the lowest log loss, each season counting equally.
    """

    def features(self, state):
        gap = state["gap"].to_numpy() / WIN_POINTS
        return np.column_stack([gap, gap / state["races_left"].to_numpy()])

    def log_prob(self, weights, X, group):
        value = -X @ weights
        # the leader's value is always 0, so the sum below is never 0
        total = np.bincount(group, np.exp(value))
        return value - np.log(total)[group]

    def fit(self, train):
        X = self.features(train)
        group = train.groupby(ROUND).ngroup().to_numpy()
        won = train["champion"].to_numpy()
        rounds = train.groupby("season")["round"].transform("nunique").to_numpy()

        def loss(weights):
            return -np.sum((self.log_prob(weights, X, group) / rounds)[won])

        # weights can't be negative: being further behind never helps
        result = minimize(loss, x0=[0.1, 0.1], bounds=[(0, None), (0, None)])
        if not result.success:
            raise RuntimeError(f"Fit failed: {result.message}")
        self.weights = result.x
        return self

    def predict(self, state):
        group = state.groupby(ROUND).ngroup().to_numpy()
        return np.exp(self.log_prob(self.weights, self.features(state), group))


def main():
    situations = title_situations()
    results = {}
    for name, model in {"Equal chances": EqualChances(), "Points gap": PointsGap()}.items():
        scores = walk_forward(model, situations)
        results[name] = scores.groupby("season").mean()      # average over rounds first

    by_season = pd.concat(results, axis=1)
    by_season.loc["average"] = by_season.mean()              # then every season counts equally
    print(by_season.round(3).to_string())


if __name__ == "__main__":
    main()
