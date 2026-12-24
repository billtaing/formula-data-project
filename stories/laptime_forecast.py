from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

import fastf1 as ff1
import fastf1.plotting as ff1_plot
ff1_plot.setup_mpl(color_scheme='fastf1')

# repo root, so paths work no matter where the code is run from
ROOT = Path(__file__).resolve().parent.parent
ff1.Cache.enable_cache(str(ROOT / 'cache_dir'))

from matplotlib import font_manager
from matplotlib.patches import Patch

font_manager.fontManager.addfont(str(ROOT / 'fonts' / 'Formula1-Regular.ttf'))
font_manager.fontManager.addfont(str(ROOT / 'fonts' / 'Formula1-Bold.ttf'))
font_manager.fontManager.addfont(str(ROOT / 'fonts' / 'Formula1-Black.ttf'))
font_manager.fontManager.addfont(str(ROOT / 'fonts' / 'Formula1-Wide.ttf'))
plt.rcParams['font.family'] = 'Formula1'

def load_session(year: int, gp: str, session_type: str = "R"):
    """
    session_type:
        'R' race,
        'Q' quali,
        'FP1'/'FP2'/'FP3' practice
    """
    session = ff1.get_session(year, gp, session_type)
    session.load(telemetry=False, weather=True, messages=False)
    return session

def build_lap_df(session, driver: str) -> pd.DataFrame:
    """
    Prepares dataframe containing the specified driver's laps in the session
    before running the chosen model
    """
    laps = session.laps.pick_drivers(driver).pick_quicklaps(threshold=1.2).copy()
    laps = laps.reset_index(drop=True)

    df = pd.DataFrame({
        "lap_number": laps["LapNumber"],
        "lap_time_s": laps["LapTime"].dt.total_seconds(),
        "compound": laps["Compound"],
        "tyre_life": laps["TyreLife"],       # laps on current tyre set
        "stint": laps["Stint"],
        "track_status": laps["TrackStatus"], # flag under which lap ran
        "lap_time_ts": laps["Time"],         # session-elapsed timedelta, for weather join
    })

    # weather, merged on nearest actual timestamp
    if session.weather_data is not None and not session.weather_data.empty:
        weather = session.weather_data[["Time", "AirTemp", "TrackTemp", "Humidity"]]
        df = pd.merge_asof(
            df.sort_values("lap_time_ts"),
            weather.sort_values("Time"),
            left_on="lap_time_ts", right_on="Time",
            direction="nearest",
        ).drop(columns=["Time", "lap_time_ts"])
    else:
        df = df.drop(columns=["lap_time_ts"])

    df["driver"] = driver
    df["clean_air"] = df["track_status"].astype(str).eq("1")  # no yellow/SC/VSC
    return df.dropna(subset=["lap_time_s"]).reset_index(drop=True)

def add_features(df: pd.DataFrame, target_col: str = "lap_time_s") -> pd.DataFrame:
    """
    Adds features to the dataframe to prepare for modeling
    - lag_1, lag_2, lag_3: the last 1/2/3 lap times within the current stint
    - roll_mean_3, roll_std_3: smoothed pace and consistency
    - roll_slope_3: degradation signal, what direction pace is moving
    - tyre_life_sq: laps squared since last tire change (degradation is usually
                    nonlinear)
    - compound: soft/medium/hard encoded as integers

    Lags are grouped by stint instead of lap number to ensure lags don't leak
    across a pit stop. Tyre change (pit) resets tire degradation.
    """
    df = df.sort_values(["stint", "lap_number"]).copy()

    # per-stint lag features
    grp = df.groupby("stint")[target_col]
    df["lag_1"] = grp.shift(1)
    df["lag_2"] = grp.shift(2)
    df["lag_3"] = grp.shift(3)

    # rolling mean and std of the past 3 laps
    # mean smooths out lap-to-lap noise
    # std measures consistency. tire degradation -> more variance
    df["roll_mean_3"] = grp.transform(lambda s: s.shift(1).rolling(3).mean())
    df["roll_std_3"]  = grp.transform(lambda s: s.shift(1).rolling(3).std())

    # degradation trend: slope of last 3 laps within stint
    def local_slope(s):
        s = s.shift(1)
        return s.rolling(3).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0]
                                   if x.notna().all() else np.nan,
                                   raw=False)
    df["roll_slope_3"] = grp.transform(local_slope)

    df["tyre_life_sq"] = df["tyre_life"] ** 2  # degradation is often nonlinear
    df["compound"] = df["compound"].astype("category").cat.codes

    df = df.dropna(subset=["lag_1", "lag_2", "lag_3", "roll_mean_3"])
    return df.reset_index(drop=True)


FEATURE_COLS = [
    "tyre_life", "tyre_life_sq", "compound", "clean_air",
    "lag_1", "lag_2", "lag_3", "roll_mean_3", "roll_std_3", "roll_slope_3",
]
if_available_extra = ["AirTemp", "TrackTemp", "Humidity"]  # add if columns exist


def naive_baseline(df: pd.DataFrame, target_col: str = "lap_time_s") -> np.ndarray:
    """
    Predict this lap = previous lap (seasonal-naive equivalent for laps).
    Useful for sanity check.
    """
    return df["lag_1"].values


def train_xgb(X_train, y_train) -> XGBRegressor:
    model = XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def walk_forward_eval(df: pd.DataFrame, feature_cols, target_col="lap_time_s",
                       min_train_laps=8):
    """
    Expanding window: train on laps [0:k], predict lap k+1, slide forward.
    """
    results = []
    df = df.reset_index(drop=True)

    for k in range(min_train_laps, len(df) - 1):
        train = df.iloc[:k]
        test = df.iloc[k:k + 1]

        X_train, y_train = train[feature_cols], train[target_col]
        X_test, y_test = test[feature_cols], test[target_col]

        model = train_xgb(X_train, y_train)
        pred = model.predict(X_test)[0]
        naive_pred = test["lag_1"].values[0]

        results.append({
            "lap_number": test["lap_number"].values[0],
            "actual": y_test.values[0],
            "xgb_pred": pred,
            "naive_pred": naive_pred,
        })

    return pd.DataFrame(results)


def summarize(results: pd.DataFrame):
    for col in ["xgb_pred", "naive_pred"]:
        mae = mean_absolute_error(results["actual"], results[col])
        rmse = np.sqrt(mean_squared_error(results["actual"], results[col]))
        print(f"{col:12s}  MAE={mae:.3f}s  RMSE={rmse:.3f}s")


def plot_results(results: pd.DataFrame, driver: str, out_path: str):
    plt.figure(figsize=(10, 5))
    plt.plot(results["lap_number"], results["actual"], label="Actual", marker="o")
    plt.plot(results["lap_number"], results["xgb_pred"], label="XGBoost", marker="x")
    plt.plot(results["lap_number"], results["naive_pred"], label="Naive (last lap)",
              linestyle="--", alpha=0.6)
    plt.xlabel("Lap Number")
    plt.ylabel("Lap Time (s)")
    plt.title(f"Walk-Forward Lap Time Forecast — {driver}")
    plt.legend()
    plt.tight_layout()
    #plt.savefig(out_path, dpi=150)
    #print(f"Saved plot to {out_path}")
