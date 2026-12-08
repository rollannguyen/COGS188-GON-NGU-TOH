## define the reinforcement learning agents (tabular Q-learning, DQN, PPO) in numpy

## including with action masking and training loops

import numpy as np
from env import get_env
from evaluation import evaluate

class MLP:
    
    ## fully connected net (ReLU) with manual backprop + Adam
    def __init__(self, sizes, rng, lr=1e-3, out_scale=1.0):
        self.W = [rng.normal(0, np.sqrt(2 / i), (i, o)) for i, o in zip(sizes[:-1], sizes[1:])]
        self.W[-1] *= out_scale; self.b = [np.zeros(o) for o in sizes[1:]]
        self.lr, self.t = lr, 0
        self.m = [np.zeros_like(p) for p in self.W + self.b]; self.v = [np.zeros_like(p) for p in self.W + self.b]
    def forward(self, x):
        self.xs = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1: x = np.maximum(x, 0)
            self.xs.append(x)
        return x
    def backward(self, dout):
        gW, gb = [], []; d = dout
        for i in reversed(range(len(self.W))):
            gW.insert(0, self.xs[i].T @ d); gb.insert(0, d.sum(0))
            if i > 0: d = (d @ self.W[i].T) * (self.xs[i] > 0)
        self.adam(gW + gb)
    def adam(self, grads, b1=0.9, b2=0.999):
        self.t += 1; params = self.W + self.b
        for p, g, m, v in zip(params, grads, self.m, self.v):
            g = np.clip(g, -1, 1); m *= b1; m += (1 - b1) * g; v *= b2; v += (1 - b2) * g * g
            p -= self.lr * (m / (1 - b1 ** self.t)) / (np.sqrt(v / (1 - b2 ** self.t)) + 1e-8)
    def copy_from(self, o):
        self.W = [w.copy() for w in o.W]; self.b = [b.copy() for b in o.b]

def masked_argmax(q, mask): return int(np.argmax(np.where(mask, q, -np.inf)))

class DQN:
    def __init__(self, obs_dim, n_actions, seed, hidden=64, lr=1e-3, gamma=0.99, batch=64, target_every=200, buf=20000):
        self.rng = np.random.default_rng(seed); self.gamma, self.batch, self.target_every = gamma, batch, target_every
        self.net = MLP([obs_dim, hidden, n_actions], self.rng, lr); self.tgt = MLP([obs_dim, hidden, n_actions], self.rng)
        self.tgt.copy_from(self.net); self.n, self.cap, self.steps = 0, buf, 0
        self.S = np.zeros((buf, obs_dim), np.float32); self.S2 = np.zeros_like(self.S); self.M2 = np.zeros((buf, n_actions), bool)
        self.A = np.zeros(buf, int); self.R = np.zeros(buf); self.D = np.zeros(buf)
    def act(self, obs, mask, eps):
        if self.rng.random() < eps: return int(self.rng.choice(np.flatnonzero(mask)))
        return masked_argmax(self.net.forward(obs[None])[0], mask)
    def store(self, s, a, r, s2, done, m2):
        i = self.n % self.cap; self.S[i], self.A[i], self.R[i], self.S2[i], self.D[i], self.M2[i] = s, a, r, s2, done, m2; self.n += 1
    def learn(self):
        if self.n < self.batch: return
        idx = self.rng.integers(min(self.n, self.cap), size=self.batch); B = self.batch
        q = self.net.forward(self.S[idx]); qa = q[np.arange(B), self.A[idx]]
        nxt = np.where(self.M2[idx], self.tgt.forward(self.S2[idx]), -1e9).max(1)
        nxt = np.where(self.M2[idx].any(1), nxt, 0)
        y = self.R[idx] + self.gamma * (1 - self.D[idx]) * nxt
        dq = np.zeros_like(q); dq[np.arange(B), self.A[idx]] = np.clip(qa - y, -1, 1) / B
        self.net.backward(dq); self.steps += 1
        if self.steps % self.target_every == 0: self.tgt.copy_from(self.net)
    def policy(self): return lambda env, obs, mask: masked_argmax(self.net.forward(obs[None])[0], mask)

def train_dqn(scenarios, episodes, seed, hidden=64, lr=1e-3, eval_scen=None, eval_every=25):
    rng = np.random.default_rng(seed); envs = [get_env(s) for s in scenarios]
    agent = DQN(envs[0].obs_dim, envs[0].n_actions, seed, hidden, lr); curve = []
    for ep in range(episodes):
        eps = max(0.05, 1 - ep / (0.6 * episodes))
        env = envs[rng.integers(len(envs))]; obs = env.reset(); mask = env.valid_mask(); done = trunc = False
        while not (done or trunc):
            a = agent.act(obs, mask, eps); obs2, r, done, trunc, _ = env.step(a); mask2 = env.valid_mask()
            agent.store(obs, a, r / 100, obs2, done, mask2); agent.learn(); obs, mask = obs2, mask2
        if eval_scen and (ep + 1) % eval_every == 0:
            curve.append((ep + 1, *evaluate(agent.policy(), eval_scen)[["success", "reward"]].mean()))
    return agent, curve

class PPO:
    def __init__(self, obs_dim, n_actions, seed, hidden=64, lr=3e-3, gamma=0.99, clip=0.2, epochs=4, ent=0.01):
        self.rng = np.random.default_rng(seed); self.gamma, self.clip, self.epochs, self.ent = gamma, clip, epochs, ent
        self.actor = MLP([obs_dim, hidden, n_actions], self.rng, lr, out_scale=0.1)
        self.critic = MLP([obs_dim, hidden, 1], self.rng, lr)
    def probs(self, X, M):                                   # masked softmax
        z = np.where(M, self.actor.forward(X), -1e9); z = z - z.max(1, keepdims=True)
        e = np.exp(z); return e / e.sum(1, keepdims=True)
    def act(self, obs, mask):
        p = self.probs(obs[None], mask[None])[0]; a = int(self.rng.choice(len(p), p=p)); return a, float(np.log(p[a] + 1e-12))
    def update(self, X, M, A, oldlp, G):
        B = len(A); adv = G - self.critic.forward(X)[:, 0]; adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(self.epochs):
            p = self.probs(X, M); lp_all = np.log(p + 1e-12); lp = lp_all[np.arange(B), A]; ratio = np.exp(lp - oldlp)
            active = ((adv >= 0) & (ratio < 1 + self.clip)) | ((adv < 0) & (ratio > 1 - self.clip))   # PPO clipping
            onehot = np.zeros_like(p); onehot[np.arange(B), A] = 1
            dz = -(adv * ratio * active)[:, None] * (onehot - p) / B                       # policy-gradient term
            H = -(p * lp_all).sum(1, keepdims=True); dz += self.ent * p * (lp_all + H) / B  # entropy bonus
            self.actor.forward(X); self.actor.backward(dz)    # (re-forward so cached activations match)
            v = self.critic.forward(X)[:, 0]; self.critic.backward(((v - G) / B)[:, None])
    def policy(self): return lambda env, obs, mask: masked_argmax(self.actor.forward(obs[None])[0], mask)

def train_ppo(scenarios, episodes, seed, hidden=64, lr=3e-3, eps_per_update=4, eval_scen=None, eval_every=25):
    rng = np.random.default_rng(seed); envs = [get_env(s) for s in scenarios]
    agent = PPO(envs[0].obs_dim, envs[0].n_actions, seed, hidden, lr); curve = []; buf = []
    for ep in range(episodes):
        env = envs[rng.integers(len(envs))]; obs = env.reset(); mask = env.valid_mask(); done = trunc = False; traj = []
        while not (done or trunc):
            a, lp = agent.act(obs, mask); obs2, r, done, trunc, _ = env.step(a)
            traj.append((obs, mask, a, lp, r / 100)); obs, mask = obs2, env.valid_mask()
        G, g = [], 0.0
        for *_, r in reversed(traj): g = r + agent.gamma * g; G.append(g)       # discounted returns
        buf += [(o, m, a, lp, gg) for (o, m, a, lp, _), gg in zip(traj, G[::-1])]
        if (ep + 1) % eps_per_update == 0:
            X, M, A, LP, GG = (np.array(z) for z in zip(*buf)); agent.update(X.astype(np.float32), M, A, LP, GG); buf = []
        if eval_scen and (ep + 1) % eval_every == 0:
            curve.append((ep + 1, *evaluate(agent.policy(), eval_scen)[["success", "reward"]].mean()))
    return agent, curve


## define the tabular Q-learning agent

def potential(env):
    return 3.0 * env.comp.sum() + 1.0 * env.scanned.sum() + 0.5 * env.disc.sum()

def training_reward(mode, r, info, phi0, phi1, gamma):
    """Reward formulation used for *training only*. Evaluation always uses the fixed env reward."""
    if mode == "sparse": return 100.0 if info["goal"] else 0.0
    if mode == "value_minus_cost": return r
    shaped = r + gamma * phi1 - phi0
    return shaped - 0.5 * info["noise"] if mode == "shaped_stealth" else shaped

class TabularQ:
    def __init__(self, n_actions, seed, alpha=0.5, gamma=0.99, exploration="epsilon", ucb_c=5.0, bonus=2.0):
        self.Q, self.N = {}, {}; self.nA = n_actions; self.rng = np.random.default_rng(seed)
        self.alpha, self.gamma, self.expl, self.c, self.bonus = alpha, gamma, exploration, ucb_c, bonus
    def row(self, key):
        if key not in self.Q: self.Q[key] = np.zeros(self.nA); self.N[key] = np.zeros(self.nA)
        return self.Q[key], self.N[key]
    def greedy(self, obs, mask):
        q = np.where(mask, self.row(obs.tobytes())[0], -np.inf)
        return int(self.rng.choice(np.flatnonzero(q == q.max())))
    def act(self, obs, mask, progress):
        q, n = self.row(obs.tobytes()); valid = np.flatnonzero(mask)
        if self.expl == "epsilon":
            if self.rng.random() < max(0.05, 1 - progress / 0.7): return int(self.rng.choice(valid))
        elif self.expl == "ucb":
            score = np.where(mask, q + self.c * np.sqrt(np.log(n.sum() + 1) / (n + 1)), -np.inf)
            return int(self.rng.choice(np.flatnonzero(score == score.max())))
        return self.greedy(obs, mask)
    def update(self, obs, a, r, obs2, mask2, done):
        q, n = self.row(obs.tobytes()); n[a] += 1
        if self.expl == "count": r = r + self.bonus / np.sqrt(n[a])
        target = r if done else r + self.gamma * np.where(mask2, self.row(obs2.tobytes())[0], -np.inf).max()
        q[a] += self.alpha * (target - q[a])
    def policy(self): return lambda env, obs, mask: self.greedy(obs, mask)

def train_tabular(scenarios, episodes, seed, mode="value_minus_cost", expl="epsilon", eval_scen=None, eval_every=10, gamma=0.99):
    rng = np.random.default_rng(seed); envs = [get_env(s) for s in scenarios]
    agent = TabularQ(envs[0].n_actions, seed, gamma=gamma, exploration=expl); curve = []
    for ep in range(episodes):
        env = envs[rng.integers(len(envs))]; obs = env.reset(); mask = env.valid_mask(); done = trunc = False
        while not (done or trunc):
            phi0 = potential(env); a = agent.act(obs, mask, ep / episodes)
            obs2, r, done, trunc, info = env.step(a); mask2 = env.valid_mask()
            r_train = training_reward(mode, r, info, phi0, 0.0 if done else potential(env), gamma)
            agent.update(obs, a, r_train, obs2, mask2, done); obs, mask = obs2, mask2
        if eval_scen and (ep + 1) % eval_every == 0:
            curve.append((ep + 1, *evaluate(agent.policy(), eval_scen)[["success", "reward"]].mean()))
    return agent, curve