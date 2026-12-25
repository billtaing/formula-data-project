# Shared data

Clean F1 tables used by the projects in this repo. They are saved as Parquet files; read them with `pd.read_parquet(...)`.

| File | One row per | Events | Rows |
|---|---|---|---|
| `races.parquet` | driver per race | 352 | 7,417 |
| `sprints.parquet` | driver per sprint | 30 | 612 |
| `qualifying.parquet` | driver per qualifying session | 352 | 7,392 |

They cover the 2010–2026 seasons (sprints began in 2021). Don't edit them by hand: `title_race/src/collect.py` generates them, and only saves if every driver's points add up to the official final standings.

**Things to know**

- `position` is filled in even for drivers who retired. Use `positionText` to spot them: `R` = retired, `D` = disqualified, `W` = withdrew.
- `status` gives detailed retirement reasons (engine, gearbox, ...) up to 2022. From 2023 it mostly just says "Retired".
- `grid` can be 0 when a driver has no normal grid slot, such as a pit lane start. This only appears up to 2023.
- `Q2` and `Q3` are empty for drivers knocked out earlier in qualifying.

Source: [Jolpica F1 API](https://github.com/jolpica/jolpica-f1), accessed through [FastF1](https://docs.fastf1.dev/).

FastF1's own downloads go in `cache_dir/`, which is not in git. Tables used by only one project belong in that project's folder.
