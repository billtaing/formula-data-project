# When was the 2026 F1 title decided?

Kimi Antonelli won the 2026 Drivers' Championship. This project asks **at what point in the season we could have been statistically confident that he would.**

Status: in progress. No results yet.

## Questions

**Main question:** after each round, what was each driver's probability of winning the title, and when did Antonelli's pass 90%, 95% and 99%?

**Supporting questions**

1. How well can a race result be predicted from what is known before the race?
2. What drives those predictions: qualifying, recent form, team strength, reliability?
3. Which races moved the title odds the most?

## Approach

1. Collect race, sprint and qualifying results for 2014–2026.
2. Build features using only information available before each race.
3. Train models to predict race results, and compare them with simple baselines.
4. Simulate the remaining races many times to turn race predictions into title odds.
5. Check the probabilities on past seasons. Events given an 80% chance should happen about 80% of the time.

Data is split by season, never randomly. Models are tuned on earlier seasons only, and 2026 is held out as the final test.

## Layout

| Folder | Contents |
|---|---|
| `notebooks/` | Exploration, modeling and results |
| `src/` | Reusable code for collecting data, features, models, simulation and evaluation |

The results tables live in the shared [`data/`](../data/) folder at the repo root.

## Data

Results come from the [Jolpica F1 API](https://github.com/jolpica/jolpica-f1), accessed through [FastF1](https://docs.fastf1.dev/).
