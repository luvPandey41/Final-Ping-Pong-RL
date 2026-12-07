"""Watch a trained policy and its planner in the MuJoCo viewer."""

import argparse
import csv
import json
import time
from pathlib import Path

import mujoco.viewer
import mujoco
import torch

from pingpong import PingPongEnv
from pingpong.env import ENVIRONMENT_VERSION
from pingpong.policy import ActorCritic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("models/policy.v79.ninth-hit-receiver.pt"))
    parser.add_argument("--speed", type=float, default=0.5)
    parser.add_argument("--episodes", type=int, default=100,
                        help="Number of seeded runs to compare when using --live.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--results-csv", type=Path,
        default=Path("results/v79_ninth_hit_receiver_final_eval.csv"),
        help="Saved evaluation runs; the highest-touch episode is replayed by default.",
    )
    parser.add_argument("--live", action="store_true",
                        help="Rerun the checkpoint instead of replaying a saved evaluation episode.")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    env = PingPongEnv(max_episode_seconds=60, recovery_probability=0.0)
    best_frames = None
    best_touches = -1
    best_episode = 0
    best_summary = None

    if args.live:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        checkpoint_version = checkpoint.get("environment_version")
        if checkpoint_version is None or not 13 <= int(checkpoint_version) <= ENVIRONMENT_VERSION:
            raise SystemExit(
                "This checkpoint has an incompatible observation/action layout. "
                "Train a fresh policy before viewing it."
            )
        model = ActorCritic(env.observation_space.shape[0], env.action_space.shape[0])
        model.load_state_dict(checkpoint["model"], strict=False)
        model.eval()

        # Select a representative run, then replay its exact recorded states.
        for episode in range(args.episodes):
            observation, _ = env.reset(seed=args.seed + episode)
            frames = []
            done = False
            info = {}
            while not done:
                state = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    action = model.deterministic_action(state).squeeze(0).numpy()
                observation, _, terminated, truncated, info = env.step(action)
                frames.append((
                    env.data.qpos.copy(), env.data.qvel.copy(), env.data.ctrl.copy(),
                    float(env.data.time),
                ))
                done = terminated or truncated
            touches = int(info.get("touches", 0))
            print(
                f"candidate_episode={episode + 1} seed={args.seed + episode} "
                f"followup_touches={touches} reason={info.get('termination_reason', 'unknown')}"
            )
            if touches > best_touches:
                best_frames = frames
                best_touches = touches
                best_episode = episode + 1
                best_summary = {
                    "paddle_contacts": int(info.get("paddle_contacts", 0)),
                    "handle_contacts": int(info.get("handle_contacts", 0)),
                    "termination_reason": info.get("termination_reason", "unknown"),
                }

        playback = "state"
    else:
        if not args.results_csv.exists():
            raise SystemExit(
                f"Saved evaluation file not found: {args.results_csv}. "
                "Pass --live to select the best run from checkpoint episodes."
            )
        csv.field_size_limit(2**31 - 1)
        best_row = None
        with args.results_csv.open(newline="") as result_file:
            for row in csv.DictReader(result_file):
                if best_row is None or int(row["followup_touches"]) > int(best_row["followup_touches"]):
                    best_row = row
        if best_row is None:
            raise SystemExit(f"No episodes found in {args.results_csv}")
        best_episode = int(best_row["episode"])
        best_touches = int(best_row["followup_touches"])
        best_summary = {
            "paddle_contacts": int(best_row["paddle_hits"]),
            "handle_contacts": int(best_row["handle_contacts"]),
            "termination_reason": best_row["ending"],
            "seed": int(best_row["seed"]),
        }
        best_frames = json.loads(best_row["trajectory"])
        playback = "trajectory"

    print(
        f"selected_episode={best_episode} followup_touches={best_touches} "
        f"paddle_hits={best_summary['paddle_contacts']} "
        f"handle_contacts={best_summary['handle_contacts']} "
        f"reason={best_summary['termination_reason']}"
        + (f" seed={best_summary['seed']} source={args.results_csv}" if not args.live else "")
    )

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        previous_time = None
        for frame in best_frames:
            if not viewer.is_running():
                break
            start = time.time()
            if playback == "state":
                qpos, qvel, ctrl, sim_time = frame
                env.data.qpos[:] = qpos
                env.data.qvel[:] = qvel
                env.data.ctrl[:] = ctrl
            else:
                sim_time = float(frame["time"])
                arm_joints = frame.get("arm_joints", {})
                positions = arm_joints.get("joint_positions_rad", {})
                velocities = arm_joints.get("joint_velocities_rad_s", {})
                for joint_id, actuator_id in zip(env.joint_ids, env.actuator_ids):
                    joint_name = mujoco.mj_id2name(
                        env.model, mujoco.mjtObj.mjOBJ_JOINT, int(joint_id)
                    )
                    if joint_name in positions:
                        qpos_id = env.model.jnt_qposadr[joint_id]
                        qvel_id = env.model.jnt_dofadr[joint_id]
                        env.data.qpos[qpos_id] = positions[joint_name]
                        env.data.qvel[qvel_id] = velocities.get(joint_name, 0.0)
                        env.data.ctrl[actuator_id] = positions[joint_name]
                env.data.qpos[env.ball_qpos:env.ball_qpos + 3] = frame["ball_pos"]
                env.data.qvel[env.ball_qvel:env.ball_qvel + 3] = frame["ball_vel"]
            mujoco.mj_forward(env.model, env.data)
            viewer.sync()
            if playback == "trajectory" and previous_time is not None:
                step_time = (sim_time - previous_time) / max(args.speed, 0.01)
            else:
                step_time = env.model.opt.timestep * env.frame_skip / max(args.speed, 0.01)
            previous_time = sim_time
            time.sleep(max(0.0, step_time - (time.time() - start)))
    env.close()


if __name__ == "__main__":
    main()
