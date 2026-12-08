## define scenario splitting, stratified by difficulty, and network descriptive summary

import numpy as np
from config import SEED
from env import PenTestEnv, generate_scenario, subnet_depth
from planners import solve

N_CANDIDATES = 40

def signature(sc):                                                      # identify near/exact duplicate networks
    return (tuple(sc["subnet_of"]), tuple(sorted(map(tuple, sc["edges"]))), tuple(map(tuple, sc["services"])), tuple(sc["vuln"]), sc["goal"])

def build_splits(tier, master_seed=SEED):
    rng = np.random.default_rng(master_seed)
    seeds = rng.choice(100_000, N_CANDIDATES, replace=False)            # spread seeds
    scs, seen = [], set()
    for s in seeds:
        sc = generate_scenario(tier, int(s))
        if signature(sc) in seen: continue                              # drop duplicates
        seen.add(signature(sc))
        plan, _ = solve(sc, "bfs")                                      # oracle: fewest actions
        aplan, _ = solve(sc, "astar")                                   # oracle: cheapest plan
        env = PenTestEnv(sc); env.reset(); cost = 0
        for a in aplan: cost += env.step(a)[4]["cost"]
        sc["opt_steps"], sc["opt_cost"] = len(plan), cost
        scs.append(sc)
    scs.sort(key=lambda s: (s["opt_steps"], s["opt_cost"]))             # difficulty order
    out = {"train": [], "val": [], "test": []}
    for i in range(0, len(scs), 5):                                     # stratified
        grp = list(rng.permutation(scs[i:i+5]))
        for sc, name in zip(grp, ["train", "train", "train", "val", "test"]): out[name].append(sc)
    return out


def describe(sc):
    env = PenTestEnv(sc); env.reset(); k = sc["n_subnets"]
    adj = env.adj; d = subnet_depth(adj)
    host_depth = [int(d[s]) for s in sc["subnet_of"]]                          # 1 = reachable straight from the internet
    summary = {
        "hosts": sc["n_hosts"], "subnets": k, "hosts per subnet": np.bincount(sc["subnet_of"])[1:].tolist(),
        "goal host / subnet": f"h{sc['goal']} / subnet {sc['subnet_of'][sc['goal']]}",
        "goal depth (hops from internet)": host_depth[sc["goal"]],
        "hosts reachable at start": int((np.array(host_depth) == 1).sum()),
        "hosts needing a pivot": int((np.array(host_depth) > 1).sum()),
        "avg services per host": round(float(np.mean(np.sum(sc["services"], 1))), 2),
        "action-space size": env.n_actions, "valid actions at start": int(env.valid_mask().sum()),
        "observation length": env.obs_dim,
        "oracle path length (BFS, actions)": sc["opt_steps"], "oracle path cost (A*)": sc["opt_cost"]}
    return summary, host_depth
