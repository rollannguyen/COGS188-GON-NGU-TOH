## define NASim-style penetration-testing environment

import numpy as np
from config import TIERS, COST, NOISE, VALUE_NORMAL, VALUE_GOAL, PARTIAL_OBS

def generate_scenario(tier, seed):
    
    cfg = TIERS[tier]; rng = np.random.default_rng(seed)
    n, k, S = cfg["n_hosts"], cfg["n_subnets"], cfg["n_services"]
    sizes = np.ones(k, int)                                                      # every subnet gets >= 1 host
    for _ in range(n - k):
        sizes[rng.integers(k)] += 1
    subnet_of = np.repeat(np.arange(1, k + 1), sizes)
    edges = [(0, 1)] + [(int(rng.integers(1, j)), j) for j in range(2, k + 1)]   # tree: subnet 1 is public
    if k >= 3 and rng.random() < 0.3:                                            # occasional extra link
        a, b = sorted(rng.choice(np.arange(1, k + 1), 2, replace=False))
        if (int(a), int(b)) not in edges: edges.append((int(a), int(b)))
    services = (rng.random((n, S)) < 0.5)
    for h in range(n):
        if not services[h].any(): services[h, rng.integers(S)] = True
    vuln = [int(rng.choice(np.flatnonzero(services[h]))) for h in range(n)]      # one vulnerable service per host
    # goal = a host in the deepest subnet
    adj = np.zeros((k + 1, k + 1), bool)
    for a, b in edges: adj[a, b] = adj[b, a] = True
    depth = subnet_depth(adj)
    deepest = [h for h in range(n) if depth[subnet_of[h]] == max(depth[1:])]
    return dict(tier=tier, seed=int(seed), n_hosts=n, n_subnets=k, n_services=S,
                subnet_of=subnet_of.tolist(), edges=edges, services=services.astype(int).tolist(),
                vuln=vuln, goal=int(rng.choice(deepest)), step_limit=cfg["step_limit"])

def subnet_dist(adj):

    d = np.where(adj, 1, 99); np.fill_diagonal(d, 0)
    for m in range(len(d)): d = np.minimum(d, d[:, m:m+1] + d[m:m+1, :])
    return d

def subnet_depth(adj): return subnet_dist(adj)[0]


class PenTestEnv:
    
    def __init__(self, sc, partial=PARTIAL_OBS):
        self.sc, self.partial = sc, partial
        self.n, self.S, self.k = sc["n_hosts"], sc["n_services"], sc["n_subnets"]
        self.subnet_of = np.array(sc["subnet_of"]); self.svc = np.array(sc["services"], bool)
        self.vuln = np.array(sc["vuln"]); self.goal = sc["goal"]; self.step_limit = sc["step_limit"]
        self.adj = np.zeros((self.k + 1, self.k + 1), bool)
        for a, b in sc["edges"]: self.adj[a, b] = self.adj[b, a] = True
        self.sdist = subnet_dist(self.adj)
        self.nk = 2 + self.S                                  # action kinds per host
        self.n_actions = self.n * self.nk
        self.obs_dim = self.n * (4 + self.k + 2 * self.S)
        self.reset()

    def reset(self):
        n, S = self.n, self.S
        self.disc = self.subnet_of == 1                       # public hosts are known at the start
        self.scanned = np.zeros(n, bool); self.comp = np.zeros(n, bool)
        self.subscanned = np.zeros(n, bool); self.tried = np.zeros((n, S), bool); self.t = 0
        return self.obs()

    def obs(self):
        d = np.ones(self.n, bool) if not self.partial else self.disc
        known = self.svc if not self.partial else self.svc & self.scanned[:, None]
        sub = np.eye(self.k + 1)[self.subnet_of][:, 1:] * d[:, None]
        f = np.concatenate([d[:, None], self.scanned[:, None], self.comp[:, None], self.subscanned[:, None],
                            sub, known, self.tried], axis=1)
        return f.astype(np.float32).ravel()

    def valid_mask(self):

        m = np.zeros((self.n, self.nk), bool)
        m[:, 0] = self.comp & ~self.subscanned
        m[:, 1] = self.disc & ~self.scanned & ~self.comp
        ok = self.disc & self.scanned & ~self.comp
        m[:, 2:] = ok[:, None] & self.svc & ~self.tried
        return m.ravel()

    def step(self, a):
        h, kind = divmod(int(a), self.nk)
        info = dict(host=h, kind=min(kind, 2), gain=0.0, goal=False, invalid=False)  # kind: 0 subnet, 1 service, 2 exploit
        if not self.valid_mask()[a]:                          # unmasked agents get a small penalty
            info.update(invalid=True, cost=1.0, noise=0); cost = 1.0
        elif kind == 0:
            near = self.adj[self.subnet_of[h]] | (np.arange(self.k + 1) == self.subnet_of[h])
            self.disc |= near[self.subnet_of]; self.subscanned[h] = True
            cost = COST["subnet_scan"]; info.update(cost=cost, noise=NOISE["subnet_scan"])
        elif kind == 1:
            self.scanned[h] = True; cost = COST["service_scan"]; info.update(cost=cost, noise=NOISE["service_scan"])
        else:
            s = kind - 2; self.tried[h, s] = True; cost = COST["exploit"]; info.update(cost=cost, noise=NOISE["exploit"])
            if self.vuln[h] == s:                             # exploit works only on the vulnerable service
                self.comp[h] = True
                info["gain"] = VALUE_GOAL if h == self.goal else VALUE_NORMAL
        self.t += 1
        done = bool(self.comp[self.goal]); info["goal"] = done
        return self.obs(), info["gain"] - cost, done, self.t >= self.step_limit, info

    def state_key(self):
        return tuple(x.tobytes() for x in (self.disc, self.scanned, self.comp, self.subscanned, self.tried))
    def set_state(self, key):
        self.disc, self.scanned, self.comp, self.subscanned = [np.frombuffer(b, bool).copy() for b in key[:4]]
        self.tried = np.frombuffer(key[4], bool).copy().reshape(self.n, self.S); self.t = 0


ENV_CACHE = {}
def get_env(sc):
    key = (sc["tier"], sc["seed"])
    if key not in ENV_CACHE: ENV_CACHE[key] = PenTestEnv(sc)
    return ENV_CACHE[key]