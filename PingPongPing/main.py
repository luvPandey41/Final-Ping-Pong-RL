"""Run the SO-ARM100 ping-pong MuJoCo environment."""

import time
from pathlib import Path

import mujoco
import mujoco.viewer

SCENE_PATH = Path(__file__).parent / "mujoco_menagerie/trs_so_arm100/pingpong_scene.xml"
READY_POSE = [-1.54, -3.32, 0.34, -0.0332, -1.93, -0.174]
INITIAL_BALL_POSITION = [0.437, 0.35, 0.04]
INITIAL_BALL_VELOCITY = [0.0, -8.0, 4.0, 0.0, 0.0, 0.0]
PLAYBACK_SPEED = 0.1  # Simulation runs at 10% of real time for visibility.


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)

    # Hold the arm at its ready pose. The sixth joint closes the gripper jaw.
    data.qpos[:len(READY_POSE)] = READY_POSE
    data.ctrl[:] = READY_POSE

    ball_joint = model.joint("ball_joint").id
    ball_qpos = model.jnt_qposadr[ball_joint]
    ball_dof = model.jnt_dofadr[ball_joint]
    data.qpos[ball_qpos:ball_qpos + 3] = INITIAL_BALL_POSITION
    data.qvel[ball_dof:ball_dof + 6] = INITIAL_BALL_VELOCITY
    mujoco.mj_forward(model, data)

    ball_geom = model.geom("ball_geom").id
    reported_contacts = set()
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            mujoco.mj_step(model, data)

            for i in range(data.ncon):
                contact = data.contact[i]
                if ball_geom not in (contact.geom1, contact.geom2):
                    continue
                other_geom = contact.geom2 if contact.geom1 == ball_geom else contact.geom1
                other_name = mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_GEOM, other_geom
                )
                if other_name and other_name not in reported_contacts:
                    reported_contacts.add(other_name)
                    print(
                        f"Ball contact: ball_geom <-> {other_name} "
                        f"at t={data.time:.3f}s"
                    )

            viewer.sync()
            frame_duration = model.opt.timestep / PLAYBACK_SPEED
            time.sleep(max(0.0, frame_duration - (time.time() - step_start)))


if __name__ == "__main__":
    main()
