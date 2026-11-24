"""Matplotlib rendering: a static trajectory plot and an animated GIF."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from .env import EnvConfig  # noqa: E402

AGENT_C, OBJECT_C, GOAL_C = "#2f6fdb", "#e07b39", "#3aa55d"


def _arena(ax, cfg: EnvConfig, goal):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.add_patch(Circle(goal, cfg.goal_radius, color=GOAL_C, alpha=0.25, lw=0))
    ax.plot(*goal, "+", color=GOAL_C, ms=10)


def plot_episode(ep: dict, cfg: EnvConfig, path: str, title: str = "") -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    _arena(ax, cfg, ep["goal"])
    ag, ob = ep["agent"], ep["object"]
    ax.plot(ag[:, 0], ag[:, 1], "-", color=AGENT_C, lw=1.2, label="agent path")
    ax.plot(ob[:, 0], ob[:, 1], "-", color=OBJECT_C, lw=2, label="object path")
    for i, alpha in ((0, 0.25), (-1, 0.9)):
        ax.add_patch(Circle(ag[i], cfg.agent_radius, color=AGENT_C, alpha=alpha))
        ax.add_patch(Circle(ob[i], cfg.object_radius, color=OBJECT_C, alpha=alpha))
    status = "success" if ep["success"] else "FAILED"
    ax.set_title(title or f"seed {ep['seed']}: {status} in {ep['length']} steps")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def animate_episode(ep: dict, cfg: EnvConfig, path: str, fps: int = 20) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    _arena(ax, cfg, ep["goal"])
    agent = ax.add_patch(Circle(ep["agent"][0], cfg.agent_radius, color=AGENT_C))
    obj = ax.add_patch(Circle(ep["object"][0], cfg.object_radius, color=OBJECT_C))
    (trail,) = ax.plot([], [], "-", color=OBJECT_C, lw=1, alpha=0.6)
    txt = ax.text(0.02, 0.96, "", transform=ax.transAxes, fontsize=8, va="top")
    phases = list(ep["phase"]) + ["done"]

    def update(t):
        agent.center = ep["agent"][t]
        obj.center = ep["object"][t]
        trail.set_data(ep["object"][: t + 1, 0], ep["object"][: t + 1, 1])
        txt.set_text(f"t={t}  phase={phases[min(t, len(phases) - 1)]}")
        return agent, obj, trail, txt

    anim = FuncAnimation(fig, update, frames=len(ep["agent"]), blit=True)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
