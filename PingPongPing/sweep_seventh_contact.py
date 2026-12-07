"""Sweep the seventh paddle hit to find a legal, high return."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from evaluate import evaluate_checkpoint
import pingpong.env as env_module


def mean(values):
    return float(np.mean(values)) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/policy.v67.seventh-touch.pt"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lift-targets", type=float, nargs="+", default=[2.8, 3.2, 3.6, 4.0])
    parser.add_argument("--strike-window-actions", type=float, nargs="+", default=[-1.0, 0.0, 1.0])
    parser.add_argument("--lateral-actions", type=float, nargs="+", default=[-1.0, 0.0, 1.0])
    parser.add_argument("--output", type=Path, default=Path("results/seventh_contact_sweep.json"))
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")

    rows = []
    candidates = list(itertools.product(
        args.lift_targets, args.strike_window_actions, args.lateral_actions
    ))
    for index, (lift_target, window_action, lateral_action) in enumerate(candidates, 1):
        env_module.SEVENTH_CONTACT_LIFT_RANGE = (lift_target, lift_target)
        action = np.array([1.0, 1.0, window_action, lateral_action])
        _, episodes = evaluate_checkpoint(
            args.checkpoint, args.episodes, 60.0, 0.0, args.seed,
            0, 0.0, 0.05, 5, action,
        )
        touches = np.asarray([ep["followup_touches"] for ep in episodes])
        contacts = [c for ep in episodes for c in ep["contacts"]
                    if c.get("touch_index") == 6]
        events = [e for ep in episodes for e in ep.get("return_events", [])
                  if e.get("touch_index") == 6]
        walls = [c["predicted_wall_position"] for c in contacts
                 if c.get("predicted_wall_position") is not None]
        row = {
            "action": action.tolist(),
            "lift_target_mps": lift_target,
            "strike_window_s": round(0.12 + (window_action + 1.0) * 0.09, 3),
            "lateral_target_mps": round(-1.5 + (lateral_action + 1.0) * 0.5, 3),
            "episodes": len(episodes),
            "mean_followup_touches": float(touches.mean()),
            "reach_eighth_paddle_hit_rate": float(np.mean(touches >= 7)),
            "seventh_contact_n": len(contacts),
            "wall_reachable_rate": mean([float(c.get("wall_reachable", False)) for c in contacts]),
            "mean_outgoing_forward_mps": mean([c["outgoing_ball_velocity"][1] for c in contacts]),
            "mean_outgoing_vertical_mps": mean([c["outgoing_ball_velocity"][2] for c in contacts]),
            "mean_predicted_wall_z_m": mean([p[2] for p in walls]),
            "legal_table_bounce_rate": len(events) / len(contacts) if contacts else None,
            "next_intercept_valid_rate": mean([float(e.get("next_intercept_valid", False)) for e in events]),
            "ending_counts": {},
        }
        for episode in episodes:
            row["ending_counts"][episode["ending"]] = row["ending_counts"].get(episode["ending"], 0) + 1
        rows.append(row)
        print(json.dumps({"candidate": index, **row}), flush=True)

    rows.sort(key=lambda r: (
        r["reach_eighth_paddle_hit_rate"],
        r["next_intercept_valid_rate"] or 0.0,
        r["wall_reachable_rate"] or 0.0,
        r["mean_followup_touches"],
    ), reverse=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "checkpoint": str(args.checkpoint),
        "episodes_per_candidate": args.episodes,
        "seed": args.seed,
        "results_ranked": rows,
    }, indent=2))
    print(f"saved_sweep={args.output}")
    print("top_candidates=" + json.dumps(rows[:5]))


if __name__ == "__main__":
    main()
