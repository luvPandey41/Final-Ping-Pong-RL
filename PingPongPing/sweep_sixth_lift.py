"""Sweep the sixth-contact loft while keeping the validated earlier hits fixed."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from evaluate import evaluate_checkpoint
import pingpong.env as env_module


def avg(values):
    return float(np.mean(values)) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/policy.v67.seventh-touch.pt"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lift-targets", type=float, nargs="+",
                        default=[2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0])
    parser.add_argument("--output", type=Path, default=Path("results/sixth_lift_sweep.json"))
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")

    rows = []
    for index, target_lift in enumerate(args.lift_targets, 1):
        env_module.SIXTH_CONTACT_LIFT_RANGE = (target_lift, target_lift)
        _, episodes = evaluate_checkpoint(
            args.checkpoint, args.episodes, 60.0, 0.0, args.seed,
            0, 0.0, 0.05, 4, np.array([1.0, 1.0, 1.0, -1.0]),
        )
        touches = np.asarray([ep["followup_touches"] for ep in episodes])
        contacts = [c for ep in episodes for c in ep["contacts"]
                    if c.get("touch_index") == 5]
        events = [e for ep in episodes for e in ep.get("return_events", [])
                  if e.get("touch_index") == 5]
        walls = [c["predicted_wall_position"] for c in contacts
                 if c.get("predicted_wall_position") is not None]
        row = {
            "lift_target_mps": target_lift,
            "episodes": len(episodes),
            "mean_followup_touches": float(touches.mean()),
            "reach_eighth_paddle_hit_rate": float(np.mean(touches >= 7)),
            "sixth_contact_n": len(contacts),
            "wall_reachable_rate": avg([float(c.get("wall_reachable", False)) for c in contacts]),
            "mean_outgoing_forward_mps": avg([c["outgoing_ball_velocity"][1] for c in contacts]),
            "mean_outgoing_vertical_mps": avg([c["outgoing_ball_velocity"][2] for c in contacts]),
            "mean_predicted_wall_z_m": avg([p[2] for p in walls]),
            "legal_table_bounce_rate": len(events) / len(contacts) if contacts else None,
            "next_intercept_valid_rate": avg([float(e.get("next_intercept_valid", False)) for e in events]),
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
