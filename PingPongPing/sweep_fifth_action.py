"""Screen strike-window and lateral-aim actions at the fifth paddle contact."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from evaluate import evaluate_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/policy.pre_env_v57.pt"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("results/fifth_action_sweep.json"))
    parser.add_argument(
        "--strike-window-actions", type=float, nargs="+",
        default=[-1.0, -0.33, 0.33, 1.0],
        help="Normalized action[2] values; -1 is the shortest, +1 the longest window.",
    )
    parser.add_argument(
        "--lateral-actions", type=float, nargs="+",
        default=[-1.0, -0.5, 0.0, 0.5, 1.0],
        help="Normalized action[3] values for the late return aim.",
    )
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")

    rows = []
    candidates = list(itertools.product(
        args.strike_window_actions, args.lateral_actions
    ))
    for index, (window_action, lateral_action) in enumerate(candidates, 1):
        action = np.array([1.0, 1.0, window_action, lateral_action])
        _, episodes = evaluate_checkpoint(
            args.checkpoint, args.episodes, 60.0, 0.0, args.seed,
            0, 0.0, 0.05, 3, action,
        )
        touches = np.asarray([episode["followup_touches"] for episode in episodes])
        fifth_contacts = [
            contact for episode in episodes for contact in episode["contacts"]
            if contact.get("touch_index") == 4
        ]
        next_events = [
            event for episode in episodes for event in episode.get("return_events", [])
            if event.get("touch_index") == 4
        ]
        row = {
            "action": action.tolist(),
            "strike_window_s": round(0.12 + (window_action + 1.0) * 0.09, 3),
            "lateral_target_mps": round(-1.5 + (lateral_action + 1.0) * 0.5, 3),
            "episodes": len(episodes),
            "mean_followup_touches": float(touches.mean()),
            "reach_4_rate": float(np.mean(touches >= 4)),
            "reach_5_rate": float(np.mean(touches >= 5)),
            "fifth_contact_n": len(fifth_contacts),
            "fifth_wall_reachable_rate": float(np.mean([
                contact.get("wall_reachable", False) for contact in fifth_contacts
            ])) if fifth_contacts else None,
            "mean_fifth_wall_z_m": float(np.mean([
                contact["predicted_wall_position"][2] for contact in fifth_contacts
            ])) if fifth_contacts else None,
            "mean_fifth_wall_first_margin_s": float(np.mean([
                contact.get("wall_first_margin", -0.5) for contact in fifth_contacts
            ])) if fifth_contacts else None,
            "mean_fifth_landing_margin_m": float(np.mean([
                contact.get("landing_margin", -0.5) for contact in fifth_contacts
            ])) if fifth_contacts else None,
            "post_fifth_intercept_valid_rate": float(np.mean([
                event.get("next_intercept_valid", False) for event in next_events
            ])) if next_events else None,
            "post_fifth_intercept_distance_m": float(np.mean([
                event["next_intercept_distance_m"] for event in next_events
                if event.get("next_intercept_distance_m") is not None
            ])) if any(
                event.get("next_intercept_distance_m") is not None
                for event in next_events
            ) else None,
        }
        rows.append(row)
        print(json.dumps({"candidate": index, **row}), flush=True)

    rows.sort(key=lambda row: (
        row["reach_5_rate"],
        row["reach_4_rate"],
        row["mean_followup_touches"],
        row["fifth_wall_reachable_rate"] or 0.0,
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
