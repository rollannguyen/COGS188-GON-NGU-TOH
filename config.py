## define shared constants: seeds, tier sizes, action costs, rewards and plot colours.


SEED = 42
PARTIAL_OBS = True

TIERS = {
    "tiny":   dict(n_hosts=4,  n_subnets=2, n_services=2, step_limit=30),
    "small":  dict(n_hosts=6,  n_subnets=3, n_services=3, step_limit=14),
    "medium": dict(n_hosts=10, n_subnets=4, n_services=3, step_limit=20),
}

COST = dict(subnet_scan=1, service_scan=1, exploit=3)
NOISE = dict(subnet_scan=2, service_scan=1, exploit=3)
VALUE_NORMAL, VALUE_GOAL = 1, 100

C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600",
         magenta="#ee7fac", green="#008a17", violet="#6a4ce2", red="#ec4647")
METHODS = ["Random", "Greedy", "BFS", "DFS", "A*", "Tabular Q", "DQN", "PPO"]
MCOLOR = dict(zip(METHODS, C.values()))
