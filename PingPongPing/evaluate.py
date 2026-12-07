"""Evaluate a saved policy and report which rally stage limits its progress."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from pingpong import PingPongEnv
from pingpong.env import (
    ENVIRONMENT_VERSION,
    LATERAL_AIM_RANGE,
    OUTGOING_LIFT_RANGE,
    RETURN_LATERAL_AIM_RANGE,
    RETURN_OUTGOING_LIFT_RANGE,
    RETURN_SAFE_ACTION,
    SECOND_RETURN_SAFE_ACTION,
    JOINT_NAMES,
    LATE_RETURN_POLICY_TOUCH_THRESHOLD,
    LATE_RETURN_STRIKE_WINDOW_RANGE,
    LATE_RETURN_OUTGOING_LIFT_RANGE,
    LATE_RETURN_LATERAL_AIM_RANGE,
    NINTH_CONTACT_STRIKE_WINDOW_RANGE,
    EIGHTH_CONTACT_STRIKE_WINDOW_RANGE,
    EIGHTH_CONTACT_LIFT_RANGE,
    EIGHTH_CONTACT_LATERAL_AIM_RANGE,
    SEVENTH_CONTACT_LIFT_RANGE,
    SIXTH_CONTACT_LIFT_RANGE,
    SIXTH_CONTACT_LATERAL_AIM_RANGE,
    RETURN_SWING_DISTANCE_RANGE,
    FIFTH_PADDLE_CONTACT_ACTION,
    SIXTH_PADDLE_CONTACT_ACTION,
    SEVENTH_PADDLE_CONTACT_ACTION,
    SWING_DISTANCE_RANGE,
    SWING_DURATION_RANGE,
)
from pingpong.policy import ActorCritic

ACTION_NAMES = ("stroke_distance", "lift", "swing_duration", "lateral_aim")
PHASE_NAMES = {0: "opening", 1: "wall", 2: "table", 3: "return_intercept"}


def vector(value, digits=3):
    return np.asarray(value, dtype=np.float64).round(digits).tolist()


def jsonable(value):
    if isinstance(value, np.ndarray):
        return vector(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def joint_diagnostics(env):
    """Return arm pose, actuator tracking error, and distance to each joint stop."""
    names = JOINT_NAMES[:-1]
    qpos = np.asarray(env.data.qpos[env.qpos_ids[:-1]], dtype=np.float64)
    qvel = np.asarray(env.data.qvel[env.qvel_ids[:-1]], dtype=np.float64)
    target = np.asarray(env.data.ctrl[env.controlled_actuator_ids], dtype=np.float64)
    ranges = np.asarray(env.model.jnt_range[env.joint_ids[:-1]], dtype=np.float64)
    margins = np.minimum(qpos - ranges[:, 0], ranges[:, 1] - qpos)
    fractions = (qpos - ranges[:, 0]) / np.maximum(ranges[:, 1] - ranges[:, 0], 1e-8)
    return {
        "joint_positions_rad": {name: round(float(value), 4) for name, value in zip(names, qpos)},
        "joint_velocities_rad_s": {name: round(float(value), 4) for name, value in zip(names, qvel)},
        "joint_targets_rad": {name: round(float(value), 4) for name, value in zip(names, target)},
        "joint_tracking_error_rad": {
            name: round(float(error), 4) for name, error in zip(names, target - qpos)
        },
        "joint_limit_margin_rad": {
            name: round(float(value), 4) for name, value in zip(names, margins)
        },
        "joint_limit_fraction": {
            name: round(float(value), 4) for name, value in zip(names, fractions)
        },
        "joints_near_limit": [name for name, margin in zip(names, margins) if margin < 0.10],
    }


def decode_action(action, phase=0, force_return_safe=False, followup_touches=0):
    """Translate normalized outputs using the active opening or return ranges."""
    a = (
        (SECOND_RETURN_SAFE_ACTION.copy() if followup_touches == 1
         else RETURN_SAFE_ACTION.copy()) if phase == 3 and force_return_safe
        else np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    )

    def scale(index, limits):
        return float(limits[0] + 0.5 * (a[index] + 1.0) * (limits[1] - limits[0]))

    lift_range = (
        EIGHTH_CONTACT_LIFT_RANGE
        if phase == 3 and followup_touches == 6
        else SEVENTH_CONTACT_LIFT_RANGE
        if phase == 3 and followup_touches == 5
        else SIXTH_CONTACT_LIFT_RANGE
        if phase == 3 and followup_touches == 3
        else LATE_RETURN_OUTGOING_LIFT_RANGE
        if phase == 3 and followup_touches >= LATE_RETURN_POLICY_TOUCH_THRESHOLD
        else RETURN_OUTGOING_LIFT_RANGE if phase >= 1
        else OUTGOING_LIFT_RANGE
    )
    lateral_range = (
        EIGHTH_CONTACT_LATERAL_AIM_RANGE
        if phase == 3 and followup_touches == 6
        else SIXTH_CONTACT_LATERAL_AIM_RANGE
        if phase == 3 and followup_touches == 4
        else LATE_RETURN_LATERAL_AIM_RANGE
        if phase == 3 and followup_touches >= LATE_RETURN_POLICY_TOUCH_THRESHOLD
        else RETURN_LATERAL_AIM_RANGE if phase >= 1
        else LATERAL_AIM_RANGE
    )
    strike_window_range = (
        NINTH_CONTACT_STRIKE_WINDOW_RANGE
        if phase == 3 and followup_touches >= 7
        else EIGHTH_CONTACT_STRIKE_WINDOW_RANGE
        if phase == 3 and followup_touches == 6
        else LATE_RETURN_STRIKE_WINDOW_RANGE
    )
    return {
        "stroke_distance_m": round(scale(
            0, RETURN_SWING_DISTANCE_RANGE if phase >= 1 else SWING_DISTANCE_RANGE
        ), 3),
        "lift_target_mps": round(scale(1, lift_range), 3),
        "swing_duration_s": round(scale(2, SWING_DURATION_RANGE), 3),
        "late_return_strike_window_s": round(
            strike_window_range[0]
            + 0.5 * (a[2] + 1.0)
            * (strike_window_range[1] - strike_window_range[0]), 3
        ) if phase == 3 and followup_touches >= LATE_RETURN_POLICY_TOUCH_THRESHOLD else None,
        "lateral_target_mps": round(scale(3, lateral_range), 3),
    }


def diagnose_episode(summary):
    """Label the earliest rally stage that failed, with a likely debugging focus."""
    if summary["paddle_hits"] == 0:
        if summary["phase_valid_fraction"]["opening"] == 0.0:
            return "opening_prediction", "No valid opening intercept was predicted. Inspect serve geometry and prediction validity."
        return "opening_contact", "An opening intercept was available, but no paddle contact occurred. Inspect approach distance and action saturation."

    contacts = summary["contacts"]
    if summary["wall_hits"] == 0:
        if contacts and not any(c.get("wall_reachable", False) for c in contacts):
            return "shot_to_wall", "The paddle contacted the ball, but measured outgoing shots were not predicted to reach the wall first. Inspect forward speed, lift, and aim."
        return "wall_contact", "A paddle contact occurred, but no wall hit was recorded. Inspect the event trace and shot trajectory."

    if summary["legal_table_bounces"] == 0:
        return "wall_to_table", "The ball reached the wall but did not complete a legal table bounce. Inspect wall rebound and landing position."

    if summary["followup_touches"] == 0:
        if summary["phase_valid_fraction"]["return_intercept"] < 0.25:
            return "return_prediction", "The return had few valid predicted paddle crossings. Inspect return height, bounce prediction, and intercept limits."
        return "return_contact", "A legal return bounce occurred, but the paddle missed the next crossing. Inspect return-phase target distance and timing."

    last_contact = contacts[-1] if contacts else {}
    if not last_contact.get("wall_reachable", False):
        return "followup_shot", "The robot made a follow-up hit, but its shot was not predicted to reach the wall. Inspect the later-contact swing and shot direction."
    return "later_rally", "The episode passed the opening return. Inspect the final event to see which later rally stage failed."


def load_model(checkpoint_path, env):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    obs_size = int(checkpoint.get("observation_size", env.observation_space.shape[0]))
    action_size = int(checkpoint.get("action_size", env.action_space.shape[0]))
    if obs_size != env.observation_space.shape[0] or action_size != env.action_space.shape[0]:
        raise SystemExit(
            f"Checkpoint {checkpoint_path} has observation/action sizes "
            f"{obs_size}/{action_size}; this environment expects "
            f"{env.observation_space.shape[0]}/{env.action_space.shape[0]}."
        )
    model = ActorCritic(env.observation_space.shape[0], env.action_space.shape[0])
    model.load_state_dict(checkpoint["model"], strict=False)
    model.eval()
    return checkpoint, model


def evaluate_checkpoint(
    checkpoint_path, episodes, seconds, shot_variation, seed,
    trace_episodes, trace_seconds, sample_period,
    override_touch_count=None, override_action=None,
):
    env = PingPongEnv(max_episode_seconds=seconds, recovery_probability=0.0)
    env.shot_variation = shot_variation
    # Keep the validated fifth-contact action active when sweeping a later
    # contact. Disable it only when the caller is explicitly replacing that
    # fifth-contact action itself.
    env.fifth_contact_override_enabled = (
        override_action is None or override_touch_count != 3
    )
    env.sixth_contact_override_enabled = (
        override_action is None or override_touch_count != 4
    )
    env.seventh_contact_override_enabled = (
        override_action is None or override_touch_count != 5
    )
    checkpoint, model = load_model(checkpoint_path, env)
    results = []

    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            start_position = vector(env.data.qpos[env.ball_qpos:env.ball_qpos + 3])
            start_velocity = vector(env.data.qvel[env.ball_qvel:env.ball_qvel + 3])
            done = False
            steps = 0
            total_reward = 0.0
            event_trace = []
            trajectory = []
            contacts = []
            return_events = []
            reason_counts = Counter()
            phase_steps = Counter()
            phase_valid = Counter()
            phase_target_distances = defaultdict(list)
            return_depth_steps = Counter()
            return_depth_valid = Counter()
            return_depth_distances = defaultdict(list)
            action_samples = []
            paddle_hits = wall_hits = table_bounces = legal_tables = handle_hits = 0
            return_action_override_steps = 0
            late_collision_disabled_steps = 0
            next_sample_time = 0.0
            last_info = {}

            while not done:
                sim_time = float(env.data.time)
                phase = int(env._phase)
                return_action_override = bool(
                    phase == 3
                    and env._touches < LATE_RETURN_POLICY_TOUCH_THRESHOLD
                )
                fifth_contact_action_override = bool(
                    env.fifth_contact_override_enabled
                    and phase == 3
                    and env._touches == 3
                )
                sixth_contact_action_override = bool(
                    env.sixth_contact_override_enabled
                    and phase == 3
                    and env._touches == 4
                )
                seventh_contact_action_override = bool(
                    env.seventh_contact_override_enabled
                    and phase == 3
                    and env._touches == 5
                )
                phase_steps[phase] += 1
                prediction = env._predict_intercept()
                target_x, target_z, time_to_intercept, target_valid, predicted_velocity = prediction
                paddle_pos = env.data.geom_xpos[env.paddle_geom].copy()
                target_distance = None
                if target_valid:
                    phase_valid[phase] += 1
                    target = np.array([target_x, env.intercept_plane_y, target_z])
                    target_distance = float(np.linalg.norm(target - paddle_pos))
                    phase_target_distances[phase].append(target_distance)
                if phase == 3:
                    return_depth = int(env._touches)
                    return_depth_steps[return_depth] += 1
                    if target_valid:
                        return_depth_valid[return_depth] += 1
                        return_depth_distances[return_depth].append(target_distance)

                state = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    action = model.deterministic_action(state).squeeze(0).numpy()
                if (
                    override_action is not None
                    and phase == 3
                    and int(env._touches) == override_touch_count
                ):
                    action = override_action.copy()
                action_samples.append(action.copy())
                effective_action = (
                    SEVENTH_PADDLE_CONTACT_ACTION.copy()
                    if seventh_contact_action_override else
                    SIXTH_PADDLE_CONTACT_ACTION.copy()
                    if sixth_contact_action_override else
                    FIFTH_PADDLE_CONTACT_ACTION.copy()
                    if fifth_contact_action_override else
                    SECOND_RETURN_SAFE_ACTION.copy()
                    if return_action_override and env._touches == 1 else
                    RETURN_SAFE_ACTION.copy()
                    if return_action_override else action
                )

                if sim_time + 1e-9 >= next_sample_time:
                    trajectory.append({
                        "time": round(sim_time, 3),
                        "rally_phase": PHASE_NAMES.get(phase, str(phase)),
                        "swing_phase": int(env._swing_phase),
                        "ball_pos": vector(env.data.qpos[env.ball_qpos:env.ball_qpos + 3]),
                        "ball_vel": vector(env.data.qvel[env.ball_qvel:env.ball_qvel + 3]),
                        "paddle_pos": vector(paddle_pos),
                        "arm_joints": joint_diagnostics(env),
                        "intercept": {
                            "valid": bool(target_valid),
                            "x": round(float(target_x), 3) if target_valid else None,
                            "z": round(float(target_z), 3) if target_valid else None,
                            "time_s": round(float(time_to_intercept), 3) if target_valid else None,
                            "distance_m": round(target_distance, 3) if target_distance is not None else None,
                            "predicted_velocity": vector(predicted_velocity),
                        },
                        "policy_action": vector(action),
                        "effective_action": vector(effective_action),
                        "action_physical": decode_action(
                            effective_action, phase, return_action_override, env._touches
                        ),
                        "controller_override": return_action_override,
                        "fifth_contact_action_override": fifth_contact_action_override,
                    })
                    next_sample_time += sample_period

                observation, reward, terminated, truncated, last_info = env.step(action)
                return_action_override_steps += int(last_info.get("return_action_override", False))
                late_collision_disabled_steps += int(
                    last_info.get("late_return_mount_collision_disabled", False)
                )
                done = bool(terminated or truncated)
                steps += 1
                total_reward += float(reward)
                reason_counts[str(last_info.get("termination_reason", "running"))] += 1
                paddle_hits += int(last_info.get("new_paddle_contacts", 0))
                wall_hits += int(last_info.get("wall_first_hits", 0))
                table_bounces += int(last_info.get("table_bounces", 0))
                legal_tables += int(last_info.get("legal_table_bounces", 0))
                handle_hits += int(last_info.get("new_handle_contacts", 0))

                for metric in last_info.get("contact_metrics", []):
                    contact = jsonable(metric)
                    contact.update(joint_diagnostics(env))
                    contact["time"] = round(float(env.data.time), 3)
                    contacts.append(contact)
                    event_trace.append({"event": "settled_contact_metrics", **contact})
                for metric in last_info.get("return_event_metrics", []):
                    return_event = jsonable(metric)
                    return_event.update({
                        "event": "next_intercept",
                        "time": round(float(env.data.time), 3),
                    })
                    return_events.append(return_event)
                    event_trace.append(return_event)
                if last_info.get("new_paddle_contacts", 0):
                    event_trace.append({
                        "event": "paddle", "time": round(float(env.data.time), 3),
                        "contact_number": int(last_info["paddle_contacts"]),
                        "rally_phase": PHASE_NAMES.get(phase, str(phase)),
                        "ball_pos": vector(last_info["ball_position"]),
                        "ball_vel": vector(last_info["ball_velocity"]),
                        "paddle_pos": vector(env.data.geom_xpos[env.paddle_geom]),
                        "arm_joints": joint_diagnostics(env),
                        "policy_action": vector(action),
                        "effective_action": vector(
                            effective_action
                        ),
                        "action_physical": decode_action(
                            effective_action, phase, return_action_override, env._touches
                        ),
                        "controller_override": return_action_override,
                        "fifth_contact_action_override": fifth_contact_action_override,
                        "intercept_valid": bool(target_valid),
                        "intercept_target": [round(float(target_x), 3), round(float(target_z), 3)] if target_valid else None,
                        "intercept_distance_m": round(target_distance, 3) if target_distance is not None else None,
                    })
                if last_info.get("new_handle_contacts", 0):
                    event_trace.append({
                        "event": "handle", "time": round(float(env.data.time), 3),
                        "ball_pos": vector(last_info["ball_position"]),
                        "ball_vel": vector(last_info["ball_velocity"]),
                    })
                if last_info.get("wall_first_hits", 0):
                    event_trace.append({
                        "event": "wall_first", "time": round(float(env.data.time), 3),
                        "ball_pos": vector(last_info["ball_position"]),
                        "ball_vel": vector(last_info["ball_velocity"]),
                        "actual_rebound_reward": float(last_info.get("actual_wall_rebound_reward", 0.0)),
                    })
                if last_info.get("table_bounces", 0):
                    event_trace.append({
                        "event": "table", "time": round(float(env.data.time), 3),
                        "legal": bool(last_info.get("legal_table_bounces", 0)),
                        "ball_pos": vector(last_info["ball_position"]),
                        "ball_vel": vector(last_info["ball_velocity"]),
                        "return_intercept_valid": last_info.get("return_intercept_after_bounce_valid"),
                        "return_intercept_reward": float(last_info.get("actual_return_intercept_reward", 0.0)),
                    })
                if done:
                    event_trace.append({
                        "event": "episode_end", "time": round(float(env.data.time), 3),
                        "reason": str(last_info.get("termination_reason", "unknown")),
                        "ball_pos": vector(last_info["ball_position"]),
                        "ball_vel": vector(last_info["ball_velocity"]),
                        "rally_phase": PHASE_NAMES.get(int(last_info["rally_phase"]), str(last_info["rally_phase"])),
                        "swing_phase": int(last_info["swing_phase"]),
                    })

            phase_valid_fraction = {
                phase_name: (
                    float(phase_valid[phase_id] / phase_steps[phase_id])
                    if phase_steps[phase_id] else 0.0
                )
                for phase_id, phase_name in PHASE_NAMES.items()
            }
            phase_min_distance = {
                phase_name: (
                    round(float(min(phase_target_distances[phase_id])), 3)
                    if phase_target_distances[phase_id] else None
                )
                for phase_id, phase_name in PHASE_NAMES.items()
            }
            return_depth_intercepts = {
                str(depth): {
                    "valid_step_rate": float(
                        return_depth_valid[depth] / return_depth_steps[depth]
                    ),
                    "minimum_distance_m": (
                        round(float(min(return_depth_distances[depth])), 3)
                        if return_depth_distances[depth] else None
                    ),
                }
                for depth in sorted(return_depth_steps)
            }
            action_matrix = np.asarray(action_samples, dtype=np.float64)
            action_mean = action_matrix.mean(axis=0)
            action_saturated_fraction = (np.abs(action_matrix) >= 0.95).mean(axis=0)
            summary = {
                "episode": episode + 1,
                "seed": seed + episode,
                "start_position": start_position,
                "start_velocity": start_velocity,
                "paddle_hits": int(last_info.get("paddle_contacts", 0)),
                "handle_contacts": handle_hits,
                "return_action_override_steps": return_action_override_steps,
                "late_collision_disabled_steps": late_collision_disabled_steps,
                "followup_touches": int(last_info.get("touches", 0)),
                "wall_hits": wall_hits,
                "table_bounces": table_bounces,
                "legal_table_bounces": legal_tables,
                "ending": str(last_info.get("termination_reason", "unknown")),
                "final_position": vector(last_info["ball_position"]),
                "final_velocity": vector(last_info["ball_velocity"]),
                "steps": steps,
                "episode_reward": round(total_reward, 3),
                "action_mean_normalized": vector(action_mean),
                "action_saturated_fraction": vector(action_saturated_fraction),
                "phase_valid_fraction": phase_valid_fraction,
                "phase_min_intercept_distance_m": phase_min_distance,
                "return_depth_intercepts": return_depth_intercepts,
                "contacts": contacts,
                "return_events": return_events,
                "events": event_trace,
                "trajectory": trajectory,
            }
            summary["failure_stage"], summary["diagnosis"] = diagnose_episode(summary)
            results.append(summary)

            if episode < trace_episodes:
                print("episode " + json.dumps({
                    key: summary[key] for key in (
                        "episode", "seed", "paddle_hits", "followup_touches", "wall_hits",
                        "legal_table_bounces", "ending", "failure_stage", "diagnosis",
                        "episode_reward", "action_mean_normalized", "action_saturated_fraction",
                        "phase_valid_fraction", "phase_min_intercept_distance_m",
                        "final_position", "final_velocity",
                    )
                }))
                for event in event_trace:
                    if event.get("time", 0.0) <= trace_seconds or event["event"] == "episode_end":
                        print("  event " + json.dumps(event))
                print("  trajectory " + json.dumps([
                    point for point in trajectory if point["time"] <= trace_seconds
                ]))

    finally:
        env.close()

    return checkpoint, results


def summarize(label, checkpoint, results):
    followups = np.asarray([ep["followup_touches"] for ep in results], dtype=np.float64)
    failure_stages = Counter(ep["failure_stage"] for ep in results)
    all_contacts = [contact for ep in results for contact in ep["contacts"]]
    print(
        f"summary[{label}] steps={checkpoint.get('total_steps', 0):,} "
        f"checkpoint_env_v={checkpoint.get('environment_version', 'unknown')} "
        f"active_env_v={ENVIRONMENT_VERSION} episodes={len(results)} "
        f"mean_touches={followups.mean():.2f} median_touches={np.median(followups):.1f} "
        f"max_touches={int(followups.max(initial=0))} "
        f"reach_1={np.mean(followups >= 1):.1%} reach_3={np.mean(followups >= 3):.1%} "
        f"reach_5={np.mean(followups >= 5):.1%} "
        f"touch_transitions=" + json.dumps({
            str(stage): {
                "episodes_reaching": int(np.sum(followups >= stage)),
                "next_touch_rate": (
                    float(np.sum(followups >= stage + 1) / np.sum(followups >= stage))
                    if np.sum(followups >= stage) else None
                ),
            }
            for stage in range(1, min(int(followups.max(initial=0)), 6) + 1)
        }) + " "
        f"mean_paddle_hits={np.mean([ep['paddle_hits'] for ep in results]):.2f} "
        f"wall_first_episodes={sum(ep['wall_hits'] > 0 for ep in results)}/{len(results)} "
        f"legal_return_bounce_episodes={sum(ep['legal_table_bounces'] > 0 for ep in results)}/{len(results)} "
        f"mean_handle_contacts={np.mean([ep['handle_contacts'] for ep in results]):.2f} "
        f"mean_return_override_steps="
        f"{np.mean([ep['return_action_override_steps'] for ep in results]):.1f} "
        f"mean_late_collision_disabled_steps="
        f"{np.mean([ep['late_collision_disabled_steps'] for ep in results]):.1f} "
        f"endings={dict(Counter(ep['ending'] for ep in results))}"
    )
    print(f"failure_stages[{label}]={dict(failure_stages)}")
    mean_actions = np.mean([ep["action_mean_normalized"] for ep in results], axis=0)
    saturated = np.mean([ep["action_saturated_fraction"] for ep in results], axis=0)
    print("actions[" + label + "]=" + json.dumps({
        name: {"mean_normalized": round(float(mean_actions[i]), 3),
               "near_limit_fraction": round(float(saturated[i]), 3)}
        for i, name in enumerate(ACTION_NAMES)
    }))
    for phase_name in PHASE_NAMES.values():
        fractions = [ep["phase_valid_fraction"][phase_name] for ep in results]
        distances = [ep["phase_min_intercept_distance_m"][phase_name] for ep in results]
        distances = [distance for distance in distances if distance is not None]
        print(
            f"intercept[{label}][{phase_name}] valid_step_rate={np.mean(fractions):.1%} "
            f"mean_episode_min_distance_m="
            f"{np.mean(distances):.3f}" if distances else
            f"intercept[{label}][{phase_name}] valid_step_rate={np.mean(fractions):.1%} no_valid_targets"
        )
    all_depths = sorted({
        int(depth) for episode in results
        for depth in episode.get("return_depth_intercepts", {})
    })
    if all_depths:
        print("return_depth_intercepts[" + label + "]=" + json.dumps({
            str(depth): {
                "episodes": sum(
                    str(depth) in episode.get("return_depth_intercepts", {})
                    for episode in results
                ),
                "mean_valid_step_rate": float(np.mean([
                    episode["return_depth_intercepts"][str(depth)]["valid_step_rate"]
                    for episode in results
                    if str(depth) in episode.get("return_depth_intercepts", {})
                ])),
                "mean_episode_min_distance_m": float(np.mean([
                    episode["return_depth_intercepts"][str(depth)]["minimum_distance_m"]
                    for episode in results
                    if str(depth) in episode.get("return_depth_intercepts", {})
                    and episode["return_depth_intercepts"][str(depth)]["minimum_distance_m"] is not None
                ])) if any(
                    str(depth) in episode.get("return_depth_intercepts", {})
                    and episode["return_depth_intercepts"][str(depth)]["minimum_distance_m"] is not None
                    for episode in results
                ) else None,
            }
            for depth in all_depths
        }))
    if all_contacts:
        for touch_index in sorted({int(contact["touch_index"]) for contact in all_contacts}):
            group = [c for c in all_contacts if int(c["touch_index"]) == touch_index]
            reachable = [c for c in group if c.get("wall_reachable", False)]
            contact_summary = {
                "n": len(group),
                "mean_outgoing_v": np.mean(
                    [c["outgoing_ball_velocity"] for c in group], axis=0
                ).round(2).tolist(),
                "mean_incoming_v": np.mean([
                    c.get("incoming_ball_velocity", [0.0, 0.0, 0.0]) for c in group
                ], axis=0).round(2).tolist(),
                "mean_impact_ball_z_m": float(np.mean([
                    c.get("incoming_ball_position", [0.0, 0.0, 0.0])[2]
                    for c in group
                ])),
                "mean_impact_paddle_z_m": float(np.mean([
                    c.get("impact_paddle_position", [0.0, 0.0, 0.0])[2]
                    for c in group
                ])),
                "mean_impact_intercept_error_m": float(np.mean([
                    c["impact_intercept_error_m"] for c in group
                    if c.get("impact_intercept_error_m") is not None
                ])) if any(c.get("impact_intercept_error_m") is not None for c in group) else None,
                "mean_desired_lift_mps": float(np.mean([
                    c.get("desired_outgoing_velocity", [0.0, 0.0, 0.0])[2]
                    for c in group
                ])),
                "mean_paddle_velocity": np.mean([
                    c.get("paddle_velocity", [0.0, 0.0, 0.0]) for c in group
                ], axis=0).round(2).tolist(),
                "wall_reachable_rate": float(np.mean([
                    c.get("wall_reachable", False) for c in group
                ])),
                "mean_stroke_speed": float(np.mean([
                    c.get("stroke_speed", 0.0) for c in group
                ])),
                "mean_return_viability_reward": float(np.mean([
                    c.get("return_viability_reward", 0.0) for c in group
                ])),
                "mean_wall_clearance_reward": float(np.mean([
                    c.get("wall_clearance_reward", 0.0) for c in group
                ])),
                "mean_landing_safety_reward": float(np.mean([
                    c.get("landing_safety_reward", 0.0) for c in group
                ])),
                "mean_wall_face_margin_m": float(np.mean([
                    c.get("wall_face_margin", -0.5) for c in group
                ])),
                "mean_wall_first_margin_s": float(np.mean([
                    c.get("wall_first_margin", -0.5) for c in group
                ])),
                "mean_landing_margin_m": float(np.mean([
                    c.get("landing_margin", -0.5) for c in group
                ])),
                "mean_predicted_landing_x_m": float(np.mean([
                    c["predicted_landing_x"] for c in group
                    if c.get("predicted_landing_x") is not None
                ])) if any(c.get("predicted_landing_x") is not None for c in group) else None,
            }
            if reachable:
                contact_summary["mean_predicted_wall_z_m"] = float(np.mean([
                    c["predicted_wall_position"][2] for c in reachable
                ]))
            face_crossings = [
                c["predicted_wall_position"][2] for c in group
                if c.get("wall_face_margin", -0.5) > -0.5
            ]
            if face_crossings:
                contact_summary["mean_predicted_wall_z_on_face_m"] = float(
                    np.mean(face_crossings)
                )
                contact_summary["wall_height_quality_mean"] = float(np.mean([
                    c.get("wall_height_quality", 0.0) for c in group
                    if c.get("wall_face_margin", -0.5) > -0.5
                ]))
            print(f"contacts[{label}][touch_index={touch_index}]=" + json.dumps(
                jsonable(contact_summary)
            ))
    wall_events = [
        event for episode in results for event in episode["events"]
        if event.get("event") == "wall_first"
    ]
    legal_table_events = [
        event for episode in results for event in episode["events"]
        if event.get("event") == "table" and event.get("legal")
    ]
    if wall_events or legal_table_events:
        print("realized_return_events[" + label + "]=" + json.dumps({
            "wall_hits": len(wall_events),
            "mean_wall_rebound_reward": float(np.mean([
                event.get("actual_rebound_reward", 0.0) for event in wall_events
            ])) if wall_events else None,
            "legal_table_bounces": len(legal_table_events),
            "next_intercept_valid_rate": float(np.mean([
                event.get("return_intercept_valid", False) for event in legal_table_events
            ])) if legal_table_events else None,
            "mean_next_intercept_reward": float(np.mean([
                event.get("return_intercept_reward", 0.0) for event in legal_table_events
            ])) if legal_table_events else None,
        }))
    return_events = [
        event for episode in results for event in episode.get("return_events", [])
    ]
    if return_events:
        print("next_intercept_by_touch[" + label + "]=" + json.dumps({
            str(touch_index): {
                "n": sum(event["touch_index"] == touch_index for event in return_events),
                "valid_rate": float(np.mean([
                    event["next_intercept_valid"] for event in return_events
                    if event["touch_index"] == touch_index
                ])),
                "mean_distance_m": float(np.mean([
                    event["next_intercept_distance_m"] for event in return_events
                    if event["touch_index"] == touch_index
                    and event["next_intercept_distance_m"] is not None
                ])) if any(
                    event["touch_index"] == touch_index
                    and event["next_intercept_distance_m"] is not None
                    for event in return_events
                ) else None,
                "mean_time_s": float(np.mean([
                    event["next_intercept_time_s"] for event in return_events
                    if event["touch_index"] == touch_index
                    and event["next_intercept_time_s"] is not None
                ])) if any(
                    event["touch_index"] == touch_index
                    and event["next_intercept_time_s"] is not None
                    for event in return_events
                ) else None,
                "mean_prediction_x_m": float(np.mean([
                    event["next_intercept_prediction"][0] for event in return_events
                    if event["touch_index"] == touch_index
                    and event.get("next_intercept_prediction") is not None
                ])) if any(
                    event["touch_index"] == touch_index
                    and event.get("next_intercept_prediction") is not None
                    for event in return_events
                ) else None,
                "mean_receive_box_distance_m": float(np.mean([
                    event["receive_box_distance_m"] for event in return_events
                    if event["touch_index"] == touch_index
                    and event.get("receive_box_distance_m") is not None
                ])) if any(
                    event["touch_index"] == touch_index
                    and event.get("receive_box_distance_m") is not None
                    for event in return_events
                ) else None,
                "mean_receive_box_reward": float(np.mean([
                    event.get("receive_box_reward", 0.0) for event in return_events
                    if event["touch_index"] == touch_index
                ])),
            }
            for touch_index in sorted({event["touch_index"] for event in return_events})
        }))


def write_csv(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "episode", "seed", "paddle_hits", "followup_touches", "wall_hits",
        "table_bounces", "legal_table_bounces", "handle_contacts",
        "return_action_override_steps", "ending",
        "late_collision_disabled_steps",
        "failure_stage", "diagnosis", "episode_reward", "steps", "start_position",
        "start_velocity", "final_position", "final_velocity", "action_mean_normalized",
        "action_saturated_fraction", "phase_valid_fraction",
        "phase_min_intercept_distance_m", "return_depth_intercepts",
        "contacts", "return_events", "events", "trajectory",
    ]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for episode in results:
            writer.writerow({key: json.dumps(jsonable(episode[key])) if key in {
                "start_position", "start_velocity", "final_position", "final_velocity",
                "action_mean_normalized", "action_saturated_fraction",
                "phase_valid_fraction", "phase_min_intercept_distance_m", "contacts",
                "return_depth_intercepts", "return_events", "events", "trajectory",
            } else episode[key] for key in fields})
    print(f"wrote_csv={path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/policy.pt"))
    parser.add_argument("--compare-checkpoint", type=Path,
                        help="Evaluate a baseline checkpoint on the same episode seeds.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--shot-variation", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--trace-episodes", type=int, default=1,
                        help="Print detailed event and intercept traces for the first N episodes.")
    parser.add_argument("--trace-seconds", type=float, default=3.0,
                        help="Limit sampled trajectory output to this many seconds per traced episode.")
    parser.add_argument("--sample-period", type=float, default=0.05,
                        help="Seconds between trajectory snapshots.")
    parser.add_argument("--csv", type=Path,
                        help="Write episode diagnoses, events, intercept data, and trajectories.")
    parser.add_argument(
        "--override-return-touch-count", type=int,
        help="For action sweeps, replace the policy action at this return-state touch count.",
    )
    parser.add_argument(
        "--override-action", type=str,
        help="Four comma-separated normalized actions, applied only at the selected return state.",
    )
    args = parser.parse_args()
    if args.episodes <= 0 or args.seconds <= 0 or args.sample_period <= 0:
        parser.error("--episodes, --seconds, and --sample-period must be positive")
    if (args.override_return_touch_count is None) != (args.override_action is None):
        parser.error("--override-return-touch-count and --override-action must be used together")
    override_action = None
    if args.override_action is not None:
        try:
            override_action = np.asarray(
                [float(value) for value in args.override_action.split(",")],
                dtype=np.float64,
            )
        except ValueError:
            parser.error("--override-action must contain four comma-separated numbers")
        if override_action.shape != (4,) or not np.all(np.isfinite(override_action)):
            parser.error("--override-action must contain four finite numbers")
        override_action = np.clip(override_action, -1.0, 1.0)

    checkpoint, results = evaluate_checkpoint(
        args.checkpoint, args.episodes, args.seconds, args.shot_variation,
        args.seed, args.trace_episodes, args.trace_seconds, args.sample_period,
        args.override_return_touch_count, override_action,
    )
    summarize("current", checkpoint, results)
    if args.csv:
        write_csv(args.csv, results)

    if args.compare_checkpoint:
        baseline, baseline_results = evaluate_checkpoint(
            args.compare_checkpoint, args.episodes, args.seconds, args.shot_variation,
            args.seed, 0, args.trace_seconds, args.sample_period,
        )
        summarize("baseline", baseline, baseline_results)
        current_touches = np.asarray([ep["followup_touches"] for ep in results])
        baseline_touches = np.asarray([ep["followup_touches"] for ep in baseline_results])
        print(
            "paired_change "
            f"mean_touches={np.mean(current_touches - baseline_touches):+.2f} "
            f"reach_1={np.mean(current_touches >= 1) - np.mean(baseline_touches >= 1):+.1%} "
            f"reach_2={np.mean(current_touches >= 2) - np.mean(baseline_touches >= 2):+.1%} "
            f"reach_3={np.mean(current_touches >= 3) - np.mean(baseline_touches >= 3):+.1%} "
            f"reach_4={np.mean(current_touches >= 4) - np.mean(baseline_touches >= 4):+.1%} "
            f"reach_5={np.mean(current_touches >= 5) - np.mean(baseline_touches >= 5):+.1%}"
        )
        transition_changes = {}
        for stage in range(1, 6):
            current_reached = current_touches >= stage
            baseline_reached = baseline_touches >= stage
            current_rate = (
                float(np.mean(current_touches[current_reached] >= stage + 1))
                if np.any(current_reached) else None
            )
            baseline_rate = (
                float(np.mean(baseline_touches[baseline_reached] >= stage + 1))
                if np.any(baseline_reached) else None
            )
            transition_changes[str(stage)] = {
                "current": current_rate,
                "baseline": baseline_rate,
                "change": (
                    current_rate - baseline_rate
                    if current_rate is not None and baseline_rate is not None
                    else None
                ),
            }
        print("paired_touch_transitions=" + json.dumps(transition_changes))


if __name__ == "__main__":
    main()
