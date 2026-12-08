# define episode runner, metrics, and baseline policies

import numpy as np
import pandas as pd
from scipy import stats
from config import SEED
from env import get_env
from planners import PlannerPolicy

## episode runner and metrics

def run_episode(env, policy):
    obs = env.reset(); mask = env.valid_mask(); done = trunc = False
    ep = dict(reward=0.0, cost=0.0, gain=0.0, order=[], kinds=[0, 0, 0], noise=0)
    while not (done or trunc):
        a = policy(env, obs, mask)
        obs, r, done, trunc, info = env.step(a); mask = env.valid_mask()
        ep["reward"] += r; ep["cost"] += info["cost"]; ep["gain"] += info["gain"]; ep["noise"] += info["noise"]
        ep["kinds"][info["kind"]] += 1
        if info["gain"] > 0: ep["order"].append((env.t, info["host"]))          # compromise events
    ep.update(success=done, steps=env.t); return ep

def evaluate(policy, scenarios, keep=False):
    rows = []
    for sc in scenarios:
        ep = run_episode(get_env(sc), policy)
        rows.append(dict(seed=sc["seed"], success=ep["success"], steps=ep["steps"], reward=ep["reward"],
                         gap=(ep["steps"] - sc["opt_steps"]) / sc["opt_steps"] if ep["success"] else np.nan,
                         subnet_scans=ep["kinds"][0], service_scans=ep["kinds"][1], exploits=ep["kinds"][2],
                         cost=ep["cost"], gain=ep["gain"], order=ep["order"]))
    return pd.DataFrame(rows)

def summarize(df):
    return dict(success_rate=df.success.mean(), avg_steps=df.steps[df.success].mean() if df.success.any() else np.nan,
                avg_reward=df.reward.mean(), opt_gap=df.gap.mean())

## policies: f(env, obs, mask) -> action

def make_random(seed):
    rng = np.random.default_rng(seed)
    return lambda env, obs, mask: int(rng.choice(np.flatnonzero(mask)))          # uniform over *valid* actions

def greedy_policy(env, obs, mask):
    
    ### rule-based: exploit anything exploitable > service-scan discovered hosts > subnet-scan from owned hosts
    acts = np.flatnonzero(mask); kinds = acts % env.nk
    for group in (kinds >= 2, kinds == 1, kinds == 0):
        if group.any(): return int(acts[group][0])

BASELINES = {"Random": lambda: make_random(SEED), "Greedy": lambda: greedy_policy,
             "BFS": lambda: PlannerPolicy("bfs"), "DFS": lambda: PlannerPolicy("dfs"), "A*": lambda: PlannerPolicy("astar")}


def ci95(x):
    x = np.asarray(x, float); return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
def fmt(x):
    if len(x) == 0: return "never reached"
    return f"{np.mean(x):.2f} ± {np.std(x, ddof=1) if len(x) > 1 else 0:.2f}"
