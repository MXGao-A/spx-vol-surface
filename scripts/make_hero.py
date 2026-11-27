"""README banner: the fitted SVI surface in 3-D plus the smile term structure.

Built only from the fitted parameters in results/surface_<date>.json, so it runs
without the raw option data.   python scripts/make_hero.py [date]
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from voltools.svi import SVISurface  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm  # noqa: E402

DATE = sys.argv[1] if len(sys.argv) > 1 else "2026-11-04"
R = json.load(open(os.path.join(ROOT, "results", f"surface_{DATE}.json")))
surf = SVISurface()
for s in R["svi"]["slices"]:
    surf.add(s["T"], np.array(s["params"]))
Ts = np.array(surf.T)

INK, MUTED, GRID = "#1f2933", "#6b7785", "#d9dee4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
fig = plt.figure(figsize=(13, 5.2), dpi=200)

# ---- left: 3-D surface
ax = fig.add_axes([0.0, 0.02, 0.56, 0.96], projection="3d")
k = np.linspace(-0.20, 0.10, 80)             # inside the quoted strike range of the shortest expiry
T = np.linspace(Ts[0], Ts[-1], 70)
K, TT = np.meshgrid(k, T)
Z = np.array([[surf.iv(kk, tt) * 100 for kk in k] for tt in T])
norm = plt.Normalize(Z.min(), Z.max())
ax.plot_surface(K, TT, Z, facecolors=cm.viridis(norm(Z)), rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False)
ax.plot_wireframe(K, TT, Z, rstride=10, cstride=10, color="white", linewidth=0.35, alpha=0.55)
for t in Ts:                                   # the fitted slices themselves
    ax.plot(k, np.full_like(k, t), surf.iv(k, t) * 100 + 0.05, color=INK, lw=0.6, alpha=0.55)
ax.set_xlabel("log-moneyness  ln(K/F)", labelpad=8)
ax.set_ylabel("maturity (years)", labelpad=8)
ax.set_zlabel("implied vol (%)", labelpad=6)
ax.view_init(elev=24, azim=-52)
ax.set_box_aspect((1.25, 1.35, 0.8))
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.set_facecolor("white"); axis.pane.set_edgecolor(GRID)
    axis._axinfo["grid"].update(color=GRID, linewidth=0.5)
ax.tick_params(labelsize=8, pad=1)

# ---- right: smile term structure
ax2 = fig.add_axes([0.63, 0.17, 0.35, 0.66])
kk = np.linspace(-0.20, 0.10, 200)
cols = cm.viridis(np.linspace(0.92, 0.08, len(Ts)))
for t, c in zip(Ts, cols):
    ax2.plot(kk, surf.iv(kk, t) * 100, color=c, lw=1.5)
ax2.axvline(0, color=GRID, lw=0.8, zorder=0)
ax2.set_xlabel("log-moneyness  ln(K/F)")
ax2.set_ylabel("implied vol (%)")
ax2.spines[["top", "right"]].set_visible(False)
ax2.grid(color=GRID, lw=0.5, alpha=0.7)
ax2.annotate(f"{int(round(Ts[0] * 365))} days", xy=(-0.18, surf.iv(-0.18, Ts[0]) * 100), xytext=(-0.15, surf.iv(-0.18, Ts[0]) * 100 + 1.0),
             fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax2.annotate(f"{int(round(Ts[-1] * 365))} days", xy=(-0.18, surf.iv(-0.18, Ts[-1]) * 100), xytext=(-0.195, surf.iv(-0.18, Ts[-1]) * 100 - 4.2),
             fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax2.set_title(f"{len(Ts)} fitted smiles — short-dated skew is steepest", fontsize=10.5, color=INK, loc="left", pad=10)

fig.text(0.03, 0.93, f"SPX implied-volatility surface — {DATE}", fontsize=15, fontweight="bold", color=INK)
fig.text(0.03, 0.885, f"arbitrage-free SVI fit to {R['data']['n_quotes']:,} OTM quotes · RMSE {R['svi']['rmse_volpts']:.2f} vol pts", fontsize=10.5, color=MUTED)
out = os.path.join(ROOT, "figures", "hero.png")
fig.savefig(out, facecolor="white")
print("wrote", out)
