## define oracle planners with full knowledge (BFS, DFS, A*)

import heapq
from collections import deque
import numpy as np
from config import COST
from env import PenTestEnv

def solve(sc, method, max_nodes=400_000, depth_limit=40):
    
    ## return (plan, nodes_expanded). plan = list of actions, or none if the node cap was hit
    env = PenTestEnv(sc); env.reset(); start = env.state_key(); goal_sub = env.subnet_of[env.goal]

    def moves(key):
        env.set_state(key); out = []
        for a in np.flatnonzero(env.valid_mask()):
            h, kind = divmod(int(a), env.nk)
            if kind >= 2 and kind - 2 != env.vuln[h]: continue
            env.set_state(key); _, _, _, _, info = env.step(a)
            out.append((int(a), env.state_key(), info["cost"], bool(env.comp[env.goal])))
        return out

    def rebuild(parent, key):
        acts = []
        while parent[key] is not None: key, a = parent[key]; acts.append(a)
        return acts[::-1]

    def h_astar(key):                                     ## admissible: >= 1 exploit per subnet hop still needed
        comp = np.frombuffer(key[2], bool)
        if comp[env.goal]: return 0
        src = {0} | set(env.subnet_of[comp].tolist())
        return COST["exploit"] * max(1, min(env.sdist[s, goal_sub] for s in src))

    parent, expanded = {start: None}, 0
    if method == "bfs":                                   ## fewest actions
        q = deque([start])
        while q:
            key = q.popleft(); expanded += 1
            if expanded > max_nodes: return None, expanded
            for a, nk, c, goal in moves(key):
                if nk in parent: continue
                parent[nk] = (key, a)
                if goal: return rebuild(parent, nk), expanded
                q.append(nk)
    elif method == "dfs":                                 ## first solution found (not optimal)
        stack, depth = [start], {start: 0}
        while stack:
            key = stack.pop(); expanded += 1
            if expanded > max_nodes: return None, expanded
            if depth[key] >= depth_limit: continue
            for a, nk, c, goal in reversed(moves(key)):
                if nk in parent: continue
                parent[nk] = (key, a); depth[nk] = depth[key] + 1
                if goal: return rebuild(parent, nk), expanded
                stack.append(nk)
    else:                                                 ## A*: minimum total action cost
        g, cnt, pq, closed = {start: 0}, 0, [(h_astar(start), 0, 0, start)], set()
        while pq:
            f, gc, _, key = heapq.heappop(pq)
            if key in closed: continue
            closed.add(key); expanded += 1
            if expanded > max_nodes: return None, expanded
            if np.frombuffer(key[2], bool)[env.goal]: return rebuild(parent, key), expanded
            for a, nk, c, goal in moves(key):
                if nk not in g or gc + c < g[nk]:
                    g[nk] = gc + c; parent[nk] = (key, a); cnt += 1
                    heapq.heappush(pq, (gc + c + h_astar(nk), gc + c, cnt, nk))
    return None, expanded

class PlannerPolicy:
    
    ## wrapper for oracle planner: plans once per network (full knowledge) & replays the plan
    def __init__(self, method): self.method, self.plan = method, None
    def __call__(self, env, obs, mask):
        if env.t == 0: self.plan = solve(env.sc, self.method)[0]
        return self.plan[env.t] if self.plan else int(np.random.choice(np.flatnonzero(mask)))
