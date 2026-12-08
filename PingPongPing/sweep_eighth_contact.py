"""Sweep the eighth paddle hit while preserving the validated first seven."""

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
    parser.add_argument("--checkpoint", type=Path, default=Path("models/policy.v79.ninth-hit-receiver.pt"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lift-targets", type=float, nargs="+", default=[4.0, 4.5, 5.0])
    parser.add_argument("--strike-window-actions", type=float, nargs="+", default=[-1.0, 0.0, 1.0])
    parser.add_argument("--lateral-actions", type=float, nargs="+", default=[-1.0, 0.0, 1.0])
    parser.add_argument("--overshoot-distances", type=float, nargs="+", default=[0.30])
    parser.add_argument("--lateral-stroke-gains", type=float, nargs="+", default=[0.60])
    parser.add_argument("--orientation-gains", type=float, nargs="+", default=[0.80])
    parser.add_argument(
        "--late-receive-elbow-mins", type=float, nargs="+",
        default=[env_module.LATE_RECEIVE_ELBOW_MIN],
    )
    parser.add_argument(
        "--use-policy-action", action="store_true",
        help="Let the checkpoint choose the eighth-hit action while sweeping environment settings.",
    )
    parser.add_argument(
        "--lateral-aim-ranges", type=float, nargs=2, action="append",
        metavar=("MIN", "MAX"),
        help="Physical lateral aim range in m/s; repeat to compare ranges. Defaults to the current range.",
    )
    parser.add_argument("--output", type=Path, default=Path("results/eighth_contact_sweep.json"))
    args = parser.parse_args()

    rows = []
    lateral_ranges = args.lateral_aim_ranges or [env_module.EIGHTH_CONTACT_LATERAL_AIM_RANGE]
    strike_window_actions = (
        [0.0] if args.use_policy_action else args.strike_window_actions
    )
    lateral_actions = [0.0] if args.use_policy_action else args.lateral_actions
    candidates = list(itertools.product(
        args.lift_targets, strike_window_actions, lateral_actions,
        args.overshoot_distances, args.lateral_stroke_gains,
        args.orientation_gains, args.late_receive_elbow_mins, lateral_ranges,
    ))
    for index, (lift_target, window_action, lateral_action, overshoot,
                lateral_stroke_gain, orientation_gain, elbow_min,
                lateral_range) in enumerate(candidates, 1):
        env_module.SIXTH_CONTACT_LIFT_RANGE = (3.2, 3.2)
        env_module.SEVENTH_CONTACT_LIFT_RANGE = (3.6, 3.6)
        env_module.SEVENTH_CONTACT_OVERSHOOT_DISTANCE = 0.60
        env_module.EIGHTH_CONTACT_LIFT_RANGE = (lift_target, lift_target)
        env_module.EIGHTH_CONTACT_OVERSHOOT_DISTANCE = overshoot
        env_module.EIGHTH_CONTACT_LATERAL_STROKE_GAIN = lateral_stroke_gain
        env_module.EIGHTH_CONTACT_ORIENTATION_GAIN = orientation_gain
        env_module.LATE_RECEIVE_ELBOW_MIN = elbow_min
        env_module.EIGHTH_CONTACT_LATERAL_AIM_RANGE = tuple(lateral_range)
        action = np.array([1.0, 1.0, window_action, lateral_action])
        _, episodes = evaluate_checkpoint(
            args.checkpoint, args.episodes, 60.0, 0.0, args.seed,
            0, 0.0, 0.05,
            None if args.use_policy_action else 6,
            None if args.use_policy_action else action,
        )
        touches = np.asarray([ep["followup_touches"] for ep in episodes])
        contacts = [c for ep in episodes for c in ep["contacts"]
                    if c.get("touch_index") == 7]
        events = [e for ep in episodes for e in ep.get("return_events", [])
                  if e.get("touch_index") == 7]
        intercepts = [e for e in events if e.get("next_intercept_target") is not None]
        walls = [c["predicted_wall_position"] for c in contacts
                 if c.get("predicted_wall_position") is not None]
        row = {
            "action": action.tolist(),
            "lift_target_mps": lift_target,
            "strike_window_s": round(
                env_module.EIGHTH_CONTACT_STRIKE_WINDOW_RANGE[0]
                + 0.5 * (window_action + 1.0)
                * (env_module.EIGHTH_CONTACT_STRIKE_WINDOW_RANGE[1]
                   - env_module.EIGHTH_CONTACT_STRIKE_WINDOW_RANGE[0]), 3
            ),
            "requested_lateral_target_mps": None if args.use_policy_action else round(
                env_module.EIGHTH_CONTACT_LATERAL_AIM_RANGE[0]
                + (lateral_action + 1.0) * 0.5
                * (env_module.EIGHTH_CONTACT_LATERAL_AIM_RANGE[1]
                   - env_module.EIGHTH_CONTACT_LATERAL_AIM_RANGE[0]), 3
            ),
            "mean_effective_lateral_target_mps": mean([
                float(c.get("lateral_target", 0.0)) for c in contacts
            ]),
            "lateral_aim_range_mps": list(lateral_range),
            "overshoot_distance_m": overshoot,
            "lateral_stroke_gain": lateral_stroke_gain,
            "orientation_gain": orientation_gain,
            "late_receive_elbow_min_rad": elbow_min,
            "episodes": len(episodes),
            "mean_followup_touches": float(touches.mean()),
            "reach_ninth_paddle_hit_rate": float(np.mean(touches >= 8)),
            "reach_tenth_paddle_hit_rate": float(np.mean(touches >= 9)),
            "reach_eighth_paddle_hit_rate": float(np.mean(touches >= 7)),
            "eighth_contact_n": len(contacts),
            "wall_reachable_rate": mean([float(c.get("wall_reachable", False)) for c in contacts]),
            "mean_outgoing_forward_mps": mean([c["outgoing_ball_velocity"][1] for c in contacts]),
            "mean_outgoing_lateral_mps": mean([c["outgoing_ball_velocity"][0] for c in contacts]),
            "mean_outgoing_vertical_mps": mean([c["outgoing_ball_velocity"][2] for c in contacts]),
            "mean_paddle_normal_error": mean([
                float(np.linalg.norm(np.asarray(c.get("target_normal", [0, 0, 0]))
                                     - np.asarray(c.get("paddle_normal", [0, 0, 0]))))
                for c in contacts
            ]),
            "mean_stroke_speed": mean([c.get("stroke_speed", 0.0) for c in contacts]),
            "mean_predicted_wall_z_m": mean([p[2] for p in walls]),
            "legal_table_bounce_rate": len(events) / len(contacts) if contacts else None,
            "next_intercept_valid_rate": mean([float(e.get("next_intercept_valid", False)) for e in events]),
            "mean_next_intercept_x_m": mean([e["next_intercept_target"][0] for e in intercepts]),
            "mean_next_intercept_distance_m": mean([e["next_intercept_distance_m"] for e in intercepts
                                                       if e.get("next_intercept_distance_m") is not None]),
            "mean_receive_box_distance_m": mean([e["next_receive_box_distance_m"] for e in events
                                                   if e.get("next_receive_box_distance_m") is not None]),
            "receive_box_hit_rate": mean([
                float(e.get("next_receive_box_distance_m") is not None
                      and e["next_receive_box_distance_m"] <= 1e-6)
                for e in events
            ]),
            "mean_next_intercept_time_s": mean([e["next_intercept_time_s"] for e in intercepts
                                                   if e.get("next_intercept_time_s") is not None]),
            "ending_counts": {},
        }
        for episode in episodes:
            row["ending_counts"][episode["ending"]] = row["ending_counts"].get(episode["ending"], 0) + 1
        rows.append(row)
        print(json.dumps({"candidate": index, **row}), flush=True)

    # Actual rally length is the objective. Use receive geometry and shot
    # legality only to break ties, so a pretty prediction cannot outrank a
    # candidate that makes more contacts.
    rows.sort(key=lambda r: (
        r["mean_followup_touches"], r["reach_tenth_paddle_hit_rate"],
        r["reach_ninth_paddle_hit_rate"], r["next_intercept_valid_rate"] or 0.0,
        -(r["mean_receive_box_distance_m"]
          if r["mean_receive_box_distance_m"] is not None else 10.0),
        -(r["mean_next_intercept_distance_m"]
          if r["mean_next_intercept_distance_m"] is not None else 10.0),
        r["wall_reachable_rate"] or 0.0, r["legal_table_bounce_rate"] or 0.0,
    ), reverse=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "checkpoint": str(args.checkpoint), "episodes_per_candidate": args.episodes,
        "seed": args.seed, "results_ranked": rows,
    }, indent=2))
    print(f"saved_sweep={args.output}")
    print("top_candidates=" + json.dumps(rows[:5]))


if __name__ == "__main__":
    main()
