"""
Downloads race, sprint and qualifying results and saves them as Parquet files
in the shared data/ folder.

Run from anywhere:
    python title_race/src/collect.py

A full download needs about 200 requests, which is also FastF1's hourly limit.
If the script stops because of that, wait an hour and run it again. Responses
are cached for 12 hours, so it picks up where it left off.
"""
from pathlib import Path
import time

import fastf1
import pandas as pd
from fastf1.ergast import Ergast
from fastf1.exceptions import ErgastError, RateLimitExceededError

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "cache_dir"
DATA_DIR = ROOT / "data"

SEASONS = range(2010, 2027)   # 2010 is the first season of 25-18-15 points
FIRST_SPRINT_SEASON = 2021
PAGE_SIZE = 100               # most rows the API returns per request
PAUSE = 1.0                   # seconds between requests
CACHED = 0.05                 # responses faster than this came from the cache
RETRIES = 5

RACE_INFO = ["season", "round", "raceName", "raceDate", "circuitId", "country"]
DRIVER_INFO = ["driverId", "driverCode", "constructorId", "constructorName"]
RESULT_COLS = ["grid", "position", "positionText", "points", "laps", "status"]
QUALI_COLS = ["position", "Q1", "Q2", "Q3"]


def request(fetch, **kwargs):
    """Calls the API, waiting longer after each failure (e.g. rate limits)."""
    for attempt in range(RETRIES):
        try:
            start = time.perf_counter()
            response = fetch(**kwargs)
            if time.perf_counter() - start > CACHED:
                time.sleep(PAUSE)
            return response
        except RateLimitExceededError:
            raise SystemExit("Hourly request limit reached. Nothing was saved: "
                             "wait an hour and run this again to continue.")
        except ErgastError as error:
            if attempt == RETRIES - 1:
                raise
            wait = 5 * 2 ** attempt
            print(f"  request failed ({type(error).__name__}), retrying in {wait}s")
            time.sleep(wait)


def fetch_season(fetch, season: int, columns: list) -> pd.DataFrame:
    """
    Downloads one season of results, one row per driver per event.

    The API splits results by row count, so one race can be spread over two
    pages. Each piece is labelled with its race, then all pieces are stacked.
    """
    pieces = []
    offset, total = 0, 1
    while offset < total:
        page = request(fetch, season=season, limit=PAGE_SIZE, offset=offset)
        total = page.total_results
        for (_, race), results in zip(page.description.iterrows(), page.content):
            # sprint and qualifying pages can lack a column if nobody has a value
            piece = results.reindex(columns=DRIVER_INFO + columns)
            # keep empty lap time columns as times, so every piece stacks cleanly
            piece = piece.astype({c: "timedelta64[ns]" for c in ("Q1", "Q2", "Q3") if c in columns})
            for i, col in enumerate(RACE_INFO):
                piece.insert(i, col, race[col])
            pieces.append(piece)
        offset += PAGE_SIZE

    df = pd.concat(pieces, ignore_index=True)
    if len(df) != total:
        raise ValueError(f"{season}: expected {total} rows, got {len(df)}")
    return df


def fetch_all(fetch, seasons, columns: list, name: str) -> pd.DataFrame:
    seasons_data = []
    for season in seasons:
        df = fetch_season(fetch, season, columns)
        print(f"{name} {season}: {df['round'].nunique()} events, {len(df)} rows")
        seasons_data.append(df)
    df = pd.concat(seasons_data, ignore_index=True)
    return df.sort_values(["season", "round", "position"]).reset_index(drop=True)


def check_points(ergast, races: pd.DataFrame, sprints: pd.DataFrame):
    """
    Adds up race and sprint points and compares them with the official final
    standings. Raises an error listing any driver whose totals differ.
    """
    earned = pd.concat([races, sprints]).groupby(["season", "driverId"])["points"].sum()

    official = []
    for season in SEASONS:
        page = request(ergast.get_driver_standings, season=season, limit=PAGE_SIZE)
        official.append(page.content[0].assign(season=season))
    official = pd.concat(official).set_index(["season", "driverId"])["points"]

    compare = pd.DataFrame({"earned": earned, "official": official}).fillna(0)
    wrong = compare[(compare["earned"] - compare["official"]).abs() > 0.01]
    if not wrong.empty:
        raise ValueError(f"Points don't match the official standings:\n{wrong}")
    print(f"Points match the official standings for all {len(compare)} driver-seasons")


def main():
    fastf1.set_log_level("WARNING")
    fastf1.Cache.configure(cache_dir=str(CACHE_DIR))
    ergast = Ergast()

    sprint_seasons = [s for s in SEASONS if s >= FIRST_SPRINT_SEASON]
    tables = {
        "races": fetch_all(ergast.get_race_results, SEASONS, RESULT_COLS, "races"),
        "sprints": fetch_all(ergast.get_sprint_results, sprint_seasons, RESULT_COLS, "sprints"),
        "qualifying": fetch_all(ergast.get_qualifying_results, SEASONS, QUALI_COLS, "qualifying"),
    }

    for name, df in tables.items():
        if df.duplicated(["season", "round", "driverId"]).any():
            raise ValueError(f"{name}: a driver appears twice in the same event")
    check_points(ergast, tables["races"], tables["sprints"])

    # save only once every check has passed
    DATA_DIR.mkdir(exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(DATA_DIR / f"{name}.parquet", index=False)
        print(f"Saved data/{name}.parquet ({len(df)} rows)")


if __name__ == "__main__":
    main()
