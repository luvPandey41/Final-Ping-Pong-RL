"""Sweep the action at a selected late paddle contact and measure its return."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from evaluate import evaluate_checkpoint
from pingpong.env import (
    LATE_RETURN_STRIKE_WINDOW_RANGE,
    SIXTH_CONTACT_LATERAL_AIM_RANGE,
)


def mean_or_none(values):
    return float(np.mean(values)) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/policy.v66.five-touch.pt"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--touch-count", type=int, default=4,
                        help="Override action while phase=return_intercept and env._touches equals this value (4 is paddle contact six).")
    parser.add_argument("--output", type=Path, default=Path("results/sixth_contact_sweep.json"))
    parser.add_argument("--strike-window-actions", type=float, nargs="+",
                        default=[-1.0, -0.33, 0.33, 1.0],
                        help="Normalized action[2]; -1 is the shortest window and +1 the longest.")
    parser.add_argument("--lateral-actions", type=float, nargs="+",
                        default=[-1.0, -0.5, 0.0, 0.5, 1.0],
                        help="Normalized action[3] spanning the widened sixth-contact aim range.")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")

    rows = []
    candidates = list(itertools.product(args.strike_window_actions, args.lateral_actions))
    for index, (window_action, lateral_action) in enumerate(candidates, 1):
        action = np.array([1.0, 1.0, window_action, lateral_action])
        _, episodes = evaluate_checkpoint(
            args.checkpoint, args.episodes, 60.0, 0.0, args.seed,
            0, 0.0, 0.05, args.touch_count, action,
        )
        touches = np.asarray([ep["followup_touches"] for ep in episodes])
        contacts = [c for ep in episodes for c in ep["contacts"]
                    if c.get("touch_index") == args.touch_count + 1]
        returns = [event for ep in episodes for event in ep.get("return_events", [])
                   if event.get("touch_index") == args.touch_count + 1]
        walls = [c.get("predicted_wall_position") for c in contacts
                 if c.get("predicted_wall_position") is not None]
        intercepts = [event.get("next_intercept_target") for event in returns
                      if event.get("next_intercept_target") is not None]
        row = {
            "action": action.tolist(),
            "strike_window_s": round(
                LATE_RETURN_STRIKE_WINDOW_RANGE[0] + (window_action + 1.0) * 0.5
                * (LATE_RETURN_STRIKE_WINDOW_RANGE[1] - LATE_RETURN_STRIKE_WINDOW_RANGE[0]), 3
            ),
            "lateral_target_mps": round(
                SIXTH_CONTACT_LATERAL_AIM_RANGE[0] + (lateral_action + 1.0) * 0.5
                * (SIXTH_CONTACT_LATERAL_AIM_RANGE[1] - SIXTH_CONTACT_LATERAL_AIM_RANGE[0]), 3
            ),
            "episodes": len(episodes),
            "mean_followup_touches": float(touches.mean()),
            "reach_sixth_contact_rate": float(np.mean(touches >= args.touch_count + 1)),
            "reach_seventh_contact_rate": float(np.mean(touches >= args.touch_count + 2)),
            "target_contact_n": len(contacts),
            "target_wall_reachable_rate": mean_or_none([
                float(c.get("wall_reachable", False)) for c in contacts
            ]),
            "mean_wall_crossing_x_m": mean_or_none([w[0] for w in walls]),
            "mean_wall_crossing_z_m": mean_or_none([w[2] for w in walls]),
            "legal_bounce_rate": len(returns) / len(contacts) if contacts else None,
            "post_contact_intercept_valid_rate": mean_or_none([
                float(event.get("next_intercept_valid", False)) for event in returns
            ]),
            "mean_next_intercept_x_m": mean_or_none([p[0] for p in intercepts]),
            "mean_next_intercept_z_m": mean_or_none([p[2] for p in intercepts]),
            "mean_next_intercept_time_s": mean_or_none([
                event["next_intercept_time_s"] for event in returns
                if event.get("next_intercept_time_s") is not None
            ]),
        }
        rows.append(row)
        print(json.dumps({"candidate": index, **row}), flush=True)

    rows.sort(key=lambda row: (
        row["reach_seventh_contact_rate"],
        row["post_contact_intercept_valid_rate"] or 0.0,
        row["reach_sixth_contact_rate"],
        row["mean_followup_touches"],
    ), reverse=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "checkpoint": str(args.checkpoint),
        "episodes_per_candidate": args.episodes,
        "seed": args.seed,
        "overridden_touch_count": args.touch_count,
        "results_ranked": rows,
    }, indent=2))
    print(f"saved_sweep={args.output}")
    print("top_candidates=" + json.dumps(rows[:5]))


if __name__ == "__main__":
    main()
