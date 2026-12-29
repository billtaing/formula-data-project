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

1. Collect race, sprint and qualifying results for 2010–2026.
2. Build features using only information available before each race.
3. Train models to predict race results, and compare them with simple baselines.
4. Simulate the remaining races many times to turn race predictions into title odds.
5. Check the probabilities on past seasons. Events given an 80% chance should happen about 80% of the time.

### Testing

Data is split by season, never randomly. We use walk-forward testing:

- **Test seasons:** 2015 to 2025, one at a time. The model for season *t* is trained on all seasons from 2010 to *t* − 1.
- **Within a season:** a prediction made after round *k* only uses results up to round *k*.
- **Every fitted number is refit for each test season**, including the slopes found in the EDA.
- **2026 is held out** as the final test. It is run once, after every choice is locked.

Starting in 2015 leaves at least 5 seasons to train on and 11 to test on.

### Scoring

After each round, the model gives every driver a probability of winning the title. We score those probabilities against who actually won.

- **Main score: log loss**, −log(probability given to the eventual champion). It punishes confident mistakes hard, which matters because the main question is about probabilities of 95% and 99%.
- **Floor:** every probability is raised to at least 0.001, then rescaled so they add up to 1. This stops a single 0% from making the average infinite.
- **Also reported: Brier score**, as a check that one surprise does not drive the result.

### Baselines

The full model has to beat two simpler ones, scored the same way:

- **Equal chances:** every driver gets the same probability. This is the minimum, and a check that nothing is broken.
- **Points gap:** a logistic regression on each driver's points gap to the leader and the number of races left. If the full model cannot beat this, its extra complexity is not worth it.

## Layout

| Folder | Contents |
|---|---|
| `notebooks/` | Exploration, modeling and results |
| `src/` | Reusable code for collecting data, features, models, simulation and evaluation |

The results tables live in the shared [`data/`](../data/) folder at the repo root.

## Data

Results come from the [Jolpica F1 API](https://github.com/jolpica/jolpica-f1), accessed through [FastF1](https://docs.fastf1.dev/).
