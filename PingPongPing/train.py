"""Bare-bones PPO trainer for the planner-assisted residual policy."""

import argparse
from collections import Counter, deque
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pingpong import PingPongEnv
from pingpong.env import ENVIRONMENT_VERSION, LATE_RETURN_POLICY_TOUCH_THRESHOLD
from pingpong.policy import ActorCritic

ROLLOUT_STEPS = 2048
MINIBATCH_SIZE = 256
PPO_EPOCHS = 4
GAMMA = 0.999
GAE_LAMBDA = 0.98
POLICY_TEACHER_ANCHOR_SCALE = 5.0
ACTIVE_POLICY_ANCHOR_SCALE = 0.05
DEFAULT_ACTOR_TRAIN_TOUCH_COUNT = 6  # eighth-hit shot that creates the next receive


def actor_head_for_touch_count(touch_count):
    """Return the residual actor selected by the observation stage marker."""
    if touch_count >= 8:
        return "marathon"
    if touch_count == 7:
        return "endgame"
    if touch_count == 6:
        return "deep"
    return "late"


def copy_actor_to_later_touches(model, touch_count):
    """Carry a trained late-shot behavior forward without changing earlier heads."""
    source = actor_head_for_touch_count(touch_count)
    if source == "deep":
        targets = ("endgame", "marathon")
    elif source == "endgame":
        targets = ("marathon",)
    else:
        targets = ()
    with torch.no_grad():
        for target in targets:
            getattr(model, f"{target}_actor").load_state_dict(
                getattr(model, f"{source}_actor").state_dict()
            )
            getattr(model, f"{target}_log_std").copy_(
                getattr(model, f"{source}_log_std")
            )


def update(model, optimizer, data, opening_teacher, behavior_teacher,
           actor_train_touch_count, active_policy_anchor_scale):
    advantages = np.zeros(len(data["rewards"]), dtype=np.float32)
    next_advantage = 0.0
    for i in reversed(range(len(advantages))):
        bootstrap = 1.0 - data["terminated"][i]
        continuation = 1.0 - data["ended"][i]
        delta = (
            data["rewards"][i] + GAMMA * bootstrap * data["next_values"][i]
            - data["values"][i]
        )
        next_advantage = (
            delta + GAMMA * GAE_LAMBDA * continuation * next_advantage
        )
        advantages[i] = next_advantage
    returns = advantages + data["values"]
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    obs = torch.as_tensor(data["observations"], dtype=torch.float32)
    raw = torch.as_tensor(data["raw_actions"], dtype=torch.float32)
    old_logp = torch.as_tensor(data["logp"], dtype=torch.float32)
    adv = torch.as_tensor(advantages, dtype=torch.float32)
    ret = torch.as_tensor(returns, dtype=torch.float32)
    rally_phase = torch.argmax(obs[:, 32:36], dim=-1)
    touch_count = torch.as_tensor(
        data["touches_before_action"], dtype=torch.int64
    )
    late_policy_state = torch.as_tensor(
        data["late_return_policy_active"], dtype=torch.bool
    ) & (rally_phase == 3)
    # Update the endgame actor only from the incoming ninth-hit state.
    # Earlier validated stages stay anchored to the warm-start behavior.
    train_actor_mask = late_policy_state & (
        touch_count == actor_train_touch_count
    )
    for _ in range(PPO_EPOCHS):
        ids = np.random.permutation(len(obs))
        for start in range(0, len(ids), MINIBATCH_SIZE):
            batch = torch.as_tensor(ids[start:start + MINIBATCH_SIZE])
            distribution, value = model.distribution_and_value(obs[batch])
            logp = model.log_probability(distribution, raw[batch])
            ratio = torch.exp(logp - old_logp[batch])
            unclipped = ratio * adv[batch]
            clipped = torch.clamp(ratio, 0.8, 1.2) * adv[batch]
            actor_mask = train_actor_mask[batch]
            if actor_mask.any():
                policy_loss = -torch.minimum(
                    unclipped[actor_mask], clipped[actor_mask]
                ).mean()
                entropy = distribution.entropy().sum(-1)[actor_mask].mean()
                with torch.no_grad():
                    behavior_distribution, _ = behavior_teacher.distribution_and_value(
                        obs[batch][actor_mask]
                    )
                active_policy_anchor = (
                    (distribution.mean[actor_mask] - behavior_distribution.mean)
                    .square().mean()
                    + (distribution.scale[actor_mask] - behavior_distribution.scale)
                    .square().mean()
                )
            else:
                policy_loss = logp.sum() * 0.0
                entropy = distribution.entropy().sum() * 0.0
                active_policy_anchor = distribution.mean.sum() * 0.0
            value_loss = (value - ret[batch]).square().mean()
            batch_late_state = late_policy_state[batch]
            batch_actor_mask = train_actor_mask[batch]
            earlier_late_mask = batch_late_state & ~batch_actor_mask
            opening_mask = ~batch_late_state
            policy_anchor = distribution.mean.sum() * 0.0
            if earlier_late_mask.any():
                with torch.no_grad():
                    teacher_distribution, _ = behavior_teacher.distribution_and_value(
                        obs[batch][earlier_late_mask]
                    )
                policy_anchor = policy_anchor + (
                    (distribution.mean[earlier_late_mask] - teacher_distribution.mean)
                    .square().mean()
                    + (distribution.scale[earlier_late_mask] - teacher_distribution.scale)
                    .square().mean()
                )
            if opening_mask.any():
                with torch.no_grad():
                    teacher_distribution, _ = opening_teacher.distribution_and_value(
                        obs[batch][opening_mask]
                    )
                policy_anchor = policy_anchor + (
                    (distribution.mean[opening_mask] - teacher_distribution.mean)
                    .square().mean()
                    + (distribution.scale[opening_mask] - teacher_distribution.scale)
                    .square().mean()
                )
            loss = (
                policy_loss + 0.5 * value_loss - 0.003 * entropy
                + POLICY_TEACHER_ANCHOR_SCALE * policy_anchor
                + active_policy_anchor_scale * active_policy_anchor
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--deep-recovery-focus", type=float, default=0.75,
        help="Chance that a recovery reset starts at the selected late-rally touch count.",
    )
    parser.add_argument(
        "--actor-train-touch-count", type=int,
        default=DEFAULT_ACTOR_TRAIN_TOUCH_COUNT,
        help="Touch count whose late-return actor is trained; 6 targets the eighth paddle hit.",
    )
    parser.add_argument(
        "--generalize-to-later-touches", action="store_true",
        help="Copy the trained late actor into later-touch heads while preserving earlier heads.",
    )
    parser.add_argument(
        "--active-policy-anchor-scale", type=float,
        default=ACTIVE_POLICY_ANCHOR_SCALE,
        help="Strength of the behavior anchor on the selected late actor (0 permits larger changes).",
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("models/policy.pt"))
    parser.add_argument(
        "--initialize-from", type=Path,
        help="Warm-start a new checkpoint from these policy weights.",
    )
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    if args.actor_train_touch_count < 0:
        parser.error("--actor-train-touch-count must be zero or greater")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = PingPongEnv(seed=args.seed)
    env.recovery_focus_touch_count = args.actor_train_touch_count
    env.recovery_focus_probability = float(np.clip(args.deep_recovery_focus, 0.0, 1.0))
    observation, reset_info = env.reset(seed=args.seed)
    is_recovery = reset_info["recovery_start"]
    model = ActorCritic(env.observation_space.shape[0], env.action_space.shape[0])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    total_steps, best_touches = 0, 0
    teacher_state = model.state_dict()
    if args.fresh and args.checkpoint.exists():
        backup = args.checkpoint.with_name(
            f"{args.checkpoint.stem}.pre_centered_serve{args.checkpoint.suffix}"
        )
        if not backup.exists():
            shutil.copy2(args.checkpoint, backup)
            print(f"Preserved the previous checkpoint at {backup}.")

    if args.checkpoint.exists() and not args.fresh:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        old_version = int(checkpoint.get("environment_version", 0))
        same_shapes = (
            int(checkpoint.get("observation_size", -1)) == env.observation_space.shape[0]
            and int(checkpoint.get("action_size", -1)) == env.action_space.shape[0]
        )
        if old_version != ENVIRONMENT_VERSION:
            backup = args.checkpoint.with_name(
                f"{args.checkpoint.stem}.pre_env_v{old_version}{args.checkpoint.suffix}"
            )
            if not backup.exists():
                shutil.copy2(args.checkpoint, backup)
            if same_shapes:
                model.load_state_dict(checkpoint["model"], strict=False)
                teacher_state = checkpoint.get("opening_teacher", checkpoint["model"])
                print(
                    f"Warm-starting policy weights from environment v{old_version}; "
                    f"optimizer and step counter reset. Backup: {backup}."
                )
            else:
                print(
                    f"Checkpoint shapes do not match; starting fresh. Backup: {backup}."
                )
        else:
            model.load_state_dict(checkpoint["model"], strict=False)
            teacher_state = checkpoint.get("opening_teacher", checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            total_steps = int(checkpoint.get("total_steps", 0))
            print(f"Resuming at {total_steps:,} steps.")
    elif args.initialize_from and not args.fresh:
        source = torch.load(args.initialize_from, map_location="cpu", weights_only=True)
        same_shapes = (
            int(source.get("observation_size", -1)) == env.observation_space.shape[0]
            and int(source.get("action_size", -1)) == env.action_space.shape[0]
        )
        if not same_shapes:
            raise SystemExit(
                f"Cannot initialize from {args.initialize_from}: model dimensions do not match."
            )
        model.load_state_dict(source["model"], strict=False)
        teacher_state = source.get("opening_teacher", source["model"])
        print(f"Initialized {args.checkpoint} from {args.initialize_from}; optimizer starts fresh.")

    opening_teacher = ActorCritic(
        env.observation_space.shape[0], env.action_space.shape[0]
    )
    opening_teacher.load_state_dict(teacher_state, strict=False)
    opening_teacher.eval()
    for parameter in opening_teacher.parameters():
        parameter.requires_grad_(False)
    behavior_teacher = ActorCritic(
        env.observation_space.shape[0], env.action_space.shape[0]
    )
    behavior_teacher.load_state_dict(model.state_dict(), strict=False)
    behavior_teacher.eval()
    for parameter in behavior_teacher.parameters():
        parameter.requires_grad_(False)
    # Keep the shared representation and opening actor fixed. Train the
    # residual head that the selected touch-count stage actually routes to.
    active_actor = actor_head_for_touch_count(args.actor_train_touch_count)
    for parameter in model.trunk.parameters():
        parameter.requires_grad_(False)
    for parameter in model.actor.parameters():
        parameter.requires_grad_(False)
    for parameter in model.late_actor.parameters():
        parameter.requires_grad_(False)
    for name in ("late", "deep", "endgame", "marathon"):
        actor = getattr(model, f"{name}_actor")
        for parameter in actor.parameters():
            parameter.requires_grad_(name == active_actor)
    model.log_std.requires_grad_(False)
    for name in ("late", "deep", "endgame", "marathon"):
        getattr(model, f"{name}_log_std").requires_grad_(name == active_actor)

    starting_steps = total_steps
    target_steps = starting_steps + args.steps
    regular_touches = deque(maxlen=50)
    episode_start_touches = int(reset_info.get("touches", 0))
    episode_touches = episode_start_touches
    episode_length = episodes = 0
    last_logged_episode_block = 0
    pending_completed = []
    pending_endings = Counter()
    pending_contact_metrics = []
    pending_wall_hits = pending_legal_table_bounces = pending_handle_hits = 0
    pending_ending_states = {}
    pending_recovery_depths = Counter()
    pending_wall_rebound_rewards = []
    pending_return_bounce_rewards = []
    pending_return_bounce_valid = []
    if is_recovery:
        pending_recovery_depths[int(reset_info.get("recovery_touches", 0))] += 1
    while total_steps < target_steps:
        rollout = {key: [] for key in (
            "observations", "raw_actions", "logp", "rewards", "values",
            "next_values", "terminated", "ended", "late_return_policy_active",
            "touches_before_action",
        )}
        completed = []
        rollout_endings = Counter()
        contact_metrics = []
        rollout_wall_hits = rollout_legal_table_bounces = rollout_handle_hits = 0
        ending_states = {}
        for _ in range(ROLLOUT_STEPS):
            state = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
            late_return_policy_active = bool(
                env._phase == 3
                and env._touches >= LATE_RETURN_POLICY_TOUCH_THRESHOLD
            )
            touches_before_action = int(env._touches)
            actor_training_state = bool(
                late_return_policy_active
                and touches_before_action == args.actor_train_touch_count
            )
            with torch.no_grad():
                distribution, value = model.distribution_and_value(state)
                sampled_raw = distribution.sample()
                raw = (
                    sampled_raw if actor_training_state
                    else distribution.mean
                )
                action = torch.tanh(raw)
                logp = model.log_probability(distribution, raw)
            next_observation, reward, terminated, truncated, info = env.step(
                action.squeeze(0).numpy()
            )
            if info.get("wall_first_hits", 0):
                pending_wall_rebound_rewards.append(
                    float(info.get("actual_wall_rebound_reward", 0.0))
                )
            if info.get("legal_table_bounces", 0):
                pending_return_bounce_rewards.append(
                    float(info.get("actual_return_intercept_reward", 0.0))
                )
                pending_return_bounce_valid.append(
                    bool(info.get("return_intercept_after_bounce_valid", False))
                )
            ended = terminated or truncated
            next_value = 0.0
            if not terminated:
                with torch.no_grad():
                    next_state = torch.as_tensor(
                        next_observation, dtype=torch.float32
                    ).unsqueeze(0)
                    _, nv = model.distribution_and_value(next_state)
                    next_value = float(nv.item())

            rollout["observations"].append(observation.copy())
            rollout["raw_actions"].append(raw.squeeze(0).numpy())
            rollout["logp"].append(float(logp.item()))
            rollout["rewards"].append(float(reward))
            rollout["values"].append(float(value.item()))
            rollout["next_values"].append(next_value)
            rollout["terminated"].append(float(terminated))
            rollout["ended"].append(float(ended))
            rollout["late_return_policy_active"].append(
                float(info.get("late_return_policy_active", False))
            )
            rollout["touches_before_action"].append(touches_before_action)
            observation = next_observation
            contact_metrics.extend(info.get("contact_metrics", []))
            rollout_wall_hits += int(info.get("wall_first_hits", 0))
            rollout_legal_table_bounces += int(info.get("legal_table_bounces", 0))
            rollout_handle_hits += int(info.get("new_handle_contacts", 0))
            episode_length += 1
            episode_touches = max(episode_touches, int(info["touches"]))
            total_steps += 1

            if ended:
                episodes += 1
                rollout_endings[info["termination_reason"]] += 1
                ending_states.setdefault(info["termination_reason"], []).append({
                    "position": np.asarray(info["ball_position"], dtype=np.float64),
                    "velocity": np.asarray(info["ball_velocity"], dtype=np.float64),
                    "rally_phase": int(info["rally_phase"]),
                    "swing_phase": int(info["swing_phase"]),
                })
                episode_progress = max(episode_touches - episode_start_touches, 0)
                best_touches = max(best_touches, episode_progress)
                completed.append(episode_progress)
                if not is_recovery:
                    regular_touches.append(episode_progress)
                observation, reset_info = env.reset()
                is_recovery = reset_info["recovery_start"]
                episode_start_touches = int(reset_info.get("touches", 0))
                episode_touches = episode_start_touches
                episode_length = 0
                if is_recovery:
                    pending_recovery_depths[int(reset_info.get("recovery_touches", 0))] += 1
                if (
                    args.deep_recovery_focus < 0.95
                    and len(regular_touches) == regular_touches.maxlen
                    and np.mean(np.asarray(regular_touches) >= 4) >= 0.70
                ):
                    env.shot_variation = 0.05
            if total_steps >= target_steps:
                break

        update(model, optimizer, {
            key: np.asarray(value, dtype=np.float32)
            for key, value in rollout.items()
        }, opening_teacher, behavior_teacher, args.actor_train_touch_count,
           args.active_policy_anchor_scale)
        if args.generalize_to_later_touches:
            copy_actor_to_later_touches(model, args.actor_train_touch_count)
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": model.state_dict(), "opening_teacher": opening_teacher.state_dict(),
            "optimizer": optimizer.state_dict(), "total_steps": total_steps,
            "environment_version": ENVIRONMENT_VERSION,
            "observation_size": env.observation_space.shape[0],
            "action_size": env.action_space.shape[0],
        }, args.checkpoint)
        pending_completed.extend(completed)
        pending_endings.update(rollout_endings)
        pending_contact_metrics.extend(contact_metrics)
        pending_wall_hits += rollout_wall_hits
        pending_legal_table_bounces += rollout_legal_table_bounces
        pending_handle_hits += rollout_handle_hits
        for reason, samples in ending_states.items():
            pending_ending_states.setdefault(reason, []).extend(samples)

        episode_block = episodes // 100
        if episode_block > last_logged_episode_block:
            def contact_summary(touch_index):
                samples = [
                    m for m in pending_contact_metrics
                    if (
                        m["touch_index"] > 0 if touch_index is None
                        else m["touch_index"] == touch_index
                    )
                ]
                if not samples:
                    return "n=0"
                mean_out = np.mean(
                    [m["outgoing_ball_velocity"] for m in samples], axis=0
                ).round(2).tolist()
                mean_stroke = np.mean([m["stroke_speed"] for m in samples])
                mean_upward_swing = np.mean([
                    m.get("upward_swing_speed", 0.0) for m in samples
                ])
                mean_swing_reward = np.mean([
                    m.get("swing_speed_reward", 0.0)
                    + m.get("upward_swing_reward", 0.0) for m in samples
                ])
                mean_viability_reward = np.mean([
                    m.get("return_viability_reward", 0.0) for m in samples
                ])
                mean_wall_clearance = np.mean([
                    m.get("wall_clearance_reward", 0.0) for m in samples
                ])
                mean_landing_safety = np.mean([
                    m.get("landing_safety_reward", 0.0) for m in samples
                ])
                mean_margin = np.mean([m["wall_first_margin"] for m in samples])
                mean_landing_margin = np.mean([m["landing_margin"] for m in samples])
                wall_rate = np.mean([m["wall_reachable"] for m in samples])
                mean_aim = np.mean([m["lateral_target"] for m in samples])
                return (
                    f"n={len(samples)},out={mean_out},stroke={mean_stroke:.2f},"
                    f"upward_swing={mean_upward_swing:.2f},"
                    f"swing_reward={mean_swing_reward:.2f},"
                    f"viability_reward={mean_viability_reward:.2f},"
                    f"wall_clearance_reward={mean_wall_clearance:.2f},"
                    f"landing_safety_reward={mean_landing_safety:.2f},"
                    f"wall_margin={mean_margin:.3f}s,landing_margin={mean_landing_margin:.3f}m,"
                    f"aim_x={mean_aim:.2f},wall_reachable={wall_rate:.0%}"
                )

            end_summary = {
                reason: {
                    "n": len(samples),
                    "mean_ball": np.mean(
                        [s["position"] for s in samples], axis=0
                    ).round(2).tolist(),
                    "mean_velocity": np.mean(
                        [s["velocity"] for s in samples], axis=0
                    ).round(2).tolist(),
                    "phase": samples[-1]["rally_phase"],
                    "swing": samples[-1]["swing_phase"],
                }
                for reason, samples in pending_ending_states.items()
            }
            print(
                f"steps={total_steps:,}/{target_steps:,} episodes={episodes} "
                f"mean_followup_touches={np.mean(pending_completed):.2f} "
                f"best_followup_touches={best_touches} "
                f"regular_reach_3="
                f"{np.mean(np.asarray(regular_touches) >= 3):.0%} "
                f"shot_variation={env.shot_variation:.2f} "
                f"endings={dict(pending_endings)} "
                f"opening_contact=({contact_summary(0)}) "
                f"all_followup_contacts=({contact_summary(None)}) "
                f"followup_contact=({contact_summary(1)}) "
                f"late_return_contact=({contact_summary(3)}) "
                f"fifth_hit_contact=({contact_summary(4)}) "
                f"wall_hits={pending_wall_hits} "
                f"handle_contacts={pending_handle_hits} "
                f"legal_table_bounces={pending_legal_table_bounces} "
                f"recovery_start_depths={dict(pending_recovery_depths)} "
                f"realized_wall_rebound_reward="
                f"{np.mean(pending_wall_rebound_rewards) if pending_wall_rebound_rewards else 0.0:.2f} "
                f"next_intercept_after_bounce="
                f"{np.mean(pending_return_bounce_valid) if pending_return_bounce_valid else 0.0:.0%} "
                f"next_intercept_reward="
                f"{np.mean(pending_return_bounce_rewards) if pending_return_bounce_rewards else 0.0:.2f} "
                f"ending_state={end_summary}",
                flush=True,
            )
            last_logged_episode_block = episode_block
            pending_completed.clear()
            pending_endings.clear()
            pending_contact_metrics.clear()
            pending_wall_hits = pending_legal_table_bounces = pending_handle_hits = 0
            pending_ending_states.clear()
            pending_recovery_depths.clear()
            pending_wall_rebound_rewards.clear()
            pending_return_bounce_rewards.clear()
            pending_return_bounce_valid.clear()

    env.close()
    print(f"Saved {args.checkpoint}")


if __name__ == "__main__":
    main()
