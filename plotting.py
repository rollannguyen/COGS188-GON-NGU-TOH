## plotting for network map and navigation figures

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from config import C
from env import PenTestEnv, subnet_depth
from evaluation import run_episode

def layout(sc):
    
    ## place subnets in columns by hop depth from the internet, hosts stacked inside each subnet box
    k = sc["n_subnets"]; adj = np.zeros((k + 1, k + 1), bool)
    for a, b in sc["edges"]: adj[a, b] = adj[b, a] = True
    depth = subnet_depth(adj); sub_pos, host_pos = {0: (0.0, 0.0)}, {}
    for d in range(1, int(depth.max()) + 1):
        members = [s for s in range(1, k + 1) if depth[s] == d]
        for i, s in enumerate(members): sub_pos[s] = (d * 5.0, (i - (len(members) - 1) / 2) * 5.4)
    for s in range(1, k + 1):
        hs = [h for h in range(sc["n_hosts"]) if sc["subnet_of"][h] == s]
        for j, h in enumerate(hs): host_pos[h] = (sub_pos[s][0], sub_pos[s][1] + (j - (len(hs) - 1) / 2) * 1.15)
    return sub_pos, host_pos

def plot_network(ax, sc, order=None, scanned=None, title=None, labels=True):
    
    ## draw network with order = [(step, host)] of compromised hosts -> numbered attack path
    sub_pos, host_pos = layout(sc)
    for a, b in sc["edges"]:
        ax.plot([sub_pos[a][0], sub_pos[b][0]], [sub_pos[a][1], sub_pos[b][1]], "--", color="#c2c2c2", lw=1.5, zorder=1)
    for s in range(1, sc["n_subnets"] + 1):
        hs = [host_pos[h][1] for h in range(sc["n_hosts"]) if sc["subnet_of"][h] == s]
        x = sub_pos[s][0]; ax.add_patch(Rectangle((x - 1.0, min(hs) - 0.7), 2.0, max(hs) - min(hs) + 1.4,
                                       fc="#f1f1f1", ec="#c2c2c2", zorder=0))
        ax.text(x, max(hs) + 0.8, f"Subnet {s}", ha="center", fontsize=8, color="#666666")
    ax.scatter(*sub_pos[0], marker="D", s=260, color="#191919", zorder=3)
    ax.text(sub_pos[0][0], sub_pos[0][1] - 0.9, "Attacker\n(internet)", ha="center", va="top", fontsize=8, color="#666666")
    comp = dict((h, i + 1) for i, (_, h) in enumerate(order or []))
    for h, (x, y) in host_pos.items():
        goal = h == sc["goal"]
        face = C["green"] if h in comp else "#cfe3f8"
        ax.scatter(x, y, s=330 if goal else 230, marker="*" if goal else "o", fc=C["orange"] if goal and h not in comp else face,
                   ec=C["green"] if h in comp else ("#191919" if (scanned is not None and h in scanned) else "#8aa5c4"),
                   lw=2, zorder=4)
        ax.text(x, y, str(h), ha="center", va="center", fontsize=7.5,
                color="#ffffff" if h in comp else "#191919", zorder=5, fontweight="bold")
        if h in comp:                                                          # order in which the host was compromised
            ax.text(x - 0.62, y + 0.42, f"#{comp[h]}", fontsize=8, color=C["green"], fontweight="bold", ha="center", zorder=6)
        if labels:
            svc = ",".join(f"[{s}]" if s == sc["vuln"][h] else str(s) for s in np.flatnonzero(sc["services"][h]))
            ax.text(x + 1.05, y, f"h{h}: svc {svc}", fontsize=6.5, va="center", color="#666666")
    if order:                                                                  # numbered attack path arrows
        prev = sub_pos[0]
        for _, h in order:
            ax.annotate("", xy=host_pos[h], xytext=prev, zorder=2,
                        arrowprops=dict(arrowstyle="->", color=C["green"], lw=1.6, connectionstyle="arc3,rad=0.15", shrinkA=8, shrinkB=9))
            prev = host_pos[h]
    ax.set_aspect("equal"); ax.axis("off"); ax.grid(False)
    ax.set_xlim(-1.5, (max(p[0] for p in sub_pos.values()) + 4.2)); ax.set_ylim(-6.4, 6.4)
    if title: ax.set_title(title, fontsize=9, loc="left")


def navigation_figure(sc, policies, ncols=2):
    
    ## print map per method showing the compromise order on the same network
    nrows = int(np.ceil(len(policies) / ncols)); fig, axes = plt.subplots(nrows, ncols, figsize=(7.2 * ncols, 4.0 * nrows))
    for ax in np.ravel(axes)[len(policies):]: ax.axis("off")
    for ax, (name, pol) in zip(np.ravel(axes), policies.items()):
        env = PenTestEnv(sc); ep = run_episode(env, pol)
        plot_network(ax, sc, order=ep["order"], scanned=set(np.flatnonzero(env.scanned)), labels=False,
                     title=f"{name}: {'goal reached' if ep['success'] else 'FAILED'} in {ep['steps']} steps, reward {ep['reward']:.0f}"
                           f"  (oracle: {sc['opt_steps']} steps)")
    plt.tight_layout(); plt.show()