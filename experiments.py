## helper for hyperparameter tuning: grid search scored on validation networks only

import itertools
import pandas as pd
from evaluation import evaluate, summarize

def tune(trainer, grid, train_set, val_set, episodes, n_seeds=2):
    rows = []
    for vals in itertools.product(*grid.values()):
        cfg = dict(zip(grid.keys(), vals)); res = []
        for s in range(n_seeds):
            agent, _ = trainer(train_set, episodes, 100 + s, **cfg)
            res.append(summarize(evaluate(agent.policy(), val_set)))     # validation networks only
        rows.append({**cfg, **pd.DataFrame(res).mean().to_dict()})
    return pd.DataFrame(rows).sort_values(["success_rate", "avg_reward"], ascending=False).reset_index(drop=True)
