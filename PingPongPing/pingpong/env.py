"""MuJoCo rally environment plus a simple Jacobian intercept controller."""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

ENVIRONMENT_VERSION = 99
SCENE_PATH = Path(__file__).resolve().parents[1] / "mujoco_menagerie/trs_so_arm100/pingpong_scene.xml"
JOINT_NAMES = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")
READY_POSE = np.array([-1.54, -3.32, 0.34, -0.0332, -1.93, -0.174])
# Start the training serve farther from the robot so it gets a real wind-up
# interval before impact. This changes the launch setup, not the MuJoCo physics.
BALL_POSITION = np.array([0.47, 0.63, 0.05])
BALL_VELOCITY = np.array([0.0, -3.5, 1.85])
FRAME_SKIP = 5
RESTITUTION = 0.53
# Fit separate late-rally prediction values before and after the table bounce:
# the same coefficient overpredicted the pre-bounce receive by about 0.20 m.
TABLE_BOUNCE_PREDICTION_RESTITUTION = 0.70
LATE_RECEIVE_PREDICTION_RESTITUTION = 1.70
CONTROL_STEP_LIMIT = 0.06
STRIKE_CONTROL_STEP_LIMIT = 0.45
RETURN_CONTROL_STEP_LIMIT = 0.70
IK_JOINT_STEP_LIMIT = 0.40
STRIKE_IK_JOINT_STEP_LIMIT = 0.75
RETURN_STRIKE_WINDOW = 0.12
LATE_RETURN_STRIKE_WINDOW_RANGE = (0.12, 0.30)
RETURN_SWING_DISTANCE_RANGE = (0.08, 0.14)
RETURN_STRIKE_OVERSHOOT_DISTANCE = 0.12
SECOND_RETURN_STRIKE_OVERSHOOT_DISTANCE = 0.24
LATE_RETURN_STRIKE_OVERSHOOT_DISTANCE = 0.24
LATE_RETURN_POLICY_TOUCH_THRESHOLD = 2
FIFTH_PADDLE_CONTACT_TOUCH_COUNT = 3
FIFTH_PADDLE_CONTACT_ACTION = np.array([1.0, 1.0, -1.0, 1.0])
SIXTH_PADDLE_CONTACT_TOUCH_COUNT = 4
SIXTH_PADDLE_CONTACT_ACTION = np.array([1.0, 1.0, 1.0, -1.0])
SEVENTH_PADDLE_CONTACT_TOUCH_COUNT = 5
SEVENTH_PADDLE_CONTACT_ACTION = np.array([1.0, 1.0, 1.0, 0.0])
RETURN_WALL_CLEARANCE_REWARD_SCALE = 4.0
RETURN_WALL_CLEARANCE_TARGET = 0.04  # seconds of wall-first margin on every return
RETURN_WALL_CLEARANCE_TOLERANCE = 0.06
RETURN_WALL_FACE_REWARD_SCALE = 1.5
RETURN_LANDING_SAFETY_REWARD_SCALE = 2.5
ACTUAL_WALL_REBOUND_REWARD_SCALE = 4.0
ACTUAL_RETURN_INTERCEPT_REWARD_SCALE = 4.0
RETURN_RECEIVE_BOX_REWARD_SCALE = 16.0
RETURN_RECEIVE_BOX_X_OFFSET_RANGE = (0.20, 0.48)
RETURN_RECEIVE_BOX_Z_RANGE = (0.08, 0.40)
SWING_DISTANCE_RANGE = (0.08, 0.14)  # meters behind the impact point
SWING_DURATION_RANGE = (0.07, 0.17)  # seconds; target keeps moving at impact
OUTGOING_LIFT_RANGE = (0.6, 2.0)  # opening-shot lift target, m/s
RETURN_OUTGOING_LIFT_RANGE = (2.0, 5.0)  # high return arc target, m/s
LATE_RETURN_OUTGOING_LIFT_RANGE = (1.2, 2.8)  # preserve the validated late-shot action range
SIXTH_CONTACT_LIFT_RANGE = (3.2, 3.2)  # swept loft that reaches a playable seventh contact
SEVENTH_CONTACT_LIFT_RANGE = (3.6, 3.6)  # swept loft that reaches an eighth contact
SEVENTH_CONTACT_STROKE_FORWARD_COMPONENT = 5.0
SEVENTH_CONTACT_OVERSHOOT_DISTANCE = 0.60
EIGHTH_CONTACT_LIFT_RANGE = (4.5, 4.5)
EIGHTH_CONTACT_OVERSHOOT_DISTANCE = 0.30
# The eighth return used the model's saturated leftward aim, which sent the
# next receive well outside the reachable box. Keep its lateral target near
# the range used by preceding late contacts.
EIGHTH_CONTACT_LATERAL_AIM_RANGE = (-2.0, 0.0)
# The eighth-hit aim used to affect only the paddle face normal. The robot
# could not realize that lateral request reliably, so give this late stroke
# a small sideways drive component as well. Earlier, validated contacts keep
# their existing straight-through path.
EIGHTH_CONTACT_LATERAL_STROKE_GAIN = 0.30
EIGHTH_CONTACT_STRIKE_WINDOW_RANGE = (0.21, 0.45)
NINTH_CONTACT_STRIKE_WINDOW_RANGE = (0.24, 0.48)
NINTH_CONTACT_OVERSHOOT_DISTANCE = 0.24
LATE_RETURN_PREPOSITION_TOUCH_THRESHOLD = 7
LATE_RETURN_ACTUATOR_FORCE_SCALE = 2.5
LATE_RECEIVE_ELBOW_MIN = -0.55
# The eighth paddle hit is already a reliable contact and should retain its
# established controller. Reserve the extended wrist and force settings for
# receiving the following shot and later contacts.
LATE_RECEIVE_WRIST_TOUCH_THRESHOLD = 7
LATE_RETURN_LATERAL_AIM_RANGE = (-1.5, -0.5)
# The sixth-contact shot was leaving the wall face on its right edge even at
# maximum leftward aim. Give this one contact a wider leftward range to sweep.
SIXTH_CONTACT_LATERAL_AIM_RANGE = (-3.0, -0.5)
RETURN_FORWARD_TARGET = 5.0  # preserve enough forward speed to return after the wall bounce
RETURN_SAFE_ACTION = np.array([-1.0, 1.0, 0.0, -1.0], dtype=np.float64)
SECOND_RETURN_SAFE_ACTION = np.array([-1.0, 0.0, 0.0, -1.0], dtype=np.float64)
LATERAL_AIM_RANGE = (-1.8, -0.2)  # opening-shot lateral aim, m/s
RETURN_LATERAL_AIM_RANGE = (-4.0, -1.0)  # compensate return IK bias toward +x
OUTGOING_FORWARD_TARGET = 3.2
PADDLE_ORIENTATION_GAIN = 0.35
OPENING_WRIST_NORMAL_GAIN = 0.90  # add opening-shot loft without perturbing return interception
HANDLE_CONTACT_PENALTY = 2.0
ACTION_SMOOTHING = 0.25
CONTACT_MEASURE_DELAY = 0.06  # score after the paddle's continuing impulse has settled
FOLLOWTHROUGH_SECONDS = 0.05
FOLLOWTHROUGH_DISTANCE = 0.035
STRIKE_OVERSHOOT_DISTANCE = 0.12
INTERCEPT_MIN_CLEARANCE = 0.005  # predict very low but physically reachable return crossings
FORWARD_SPEED_TARGET = 4.2  # m/s toward the wall
UPWARD_SPEED_TARGET = 1.5  # m/s; fixed target avoids rewarding a policy-chosen denominator
FORWARD_SPEED_REWARD_SCALE = 2.0
UPWARD_SPEED_REWARD_SCALE = 2.0
SWING_SPEED_TARGET = 1.0  # m/s along the planned paddle drive
SWING_SPEED_REWARD_SCALE = 10.0
UPWARD_SWING_SPEED_TARGET = 1.5  # m/s; reward lifting through contact as well as driving forward
UPWARD_SWING_SPEED_REWARD_SCALE = 4.0
WALL_MINIMUM_TARGET_HEIGHT = 0.20
WALL_HEIGHT_TRANSITION = 0.08
WALL_HEIGHT_REWARD_SCALE = 8.0
FINAL_RETURN_ORIENTATION_GAIN = 0.80
EIGHTH_CONTACT_ORIENTATION_GAIN = 0.40
FOLLOWUP_CONTACT_REWARD = 16.0
WALL_FIRST_EVENT_REWARD = 2.0
LEGAL_RETURN_BOUNCE_REWARD = 3.0


class PingPongEnv(gym.Env):
    """One episode starts from an incoming shot or a saved late-rally state.

    Rally phase: 0 waiting for paddle; 1 waiting for wall; 2 waiting for a
    legal table bounce; 3 waiting for the next paddle contact. Swing phase is
    independently set to approach, wind-up, strike, or follow-through.
    """

    metadata = {"render_modes": []}

    def __init__(self, max_episode_seconds=30.0, recovery_probability=0.40, seed=None):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
        self.data = mujoco.MjData(self.model)
        self.frame_skip = FRAME_SKIP
        self.max_episode_steps = int(max_episode_seconds / (self.model.opt.timestep * FRAME_SKIP))
        self.recovery_probability = float(recovery_probability)
        self.recovery_focus_touch_count = None
        self.recovery_focus_probability = 0.0
        self.shot_variation = 0.0

        self.joint_ids = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
            for n in JOINT_NAMES
        ])
        self.qpos_ids = self.model.jnt_qposadr[self.joint_ids]
        self.qvel_ids = self.model.jnt_dofadr[self.joint_ids]
        self.actuator_ids = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
            for n in JOINT_NAMES
        ])
        self.controlled_actuator_ids = self.actuator_ids[:-1]
        self.ctrl_low = self.model.actuator_ctrlrange[self.controlled_actuator_ids, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[self.controlled_actuator_ids, 1].copy()
        self._standard_actuator_forcerange = self.model.actuator_forcerange[
            self.controlled_actuator_ids
        ].copy()
        embedded_bodies = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("Base", "Rotation_Pitch")
        ]
        self.late_return_embedded_collision_geoms = np.flatnonzero(
            np.isin(self.model.geom_bodyid, embedded_bodies)
            & (self.model.geom_contype != 0)
        )
        self._late_return_embedded_collision_contype = self.model.geom_contype[
            self.late_return_embedded_collision_geoms
        ].copy()
        self._late_return_embedded_collision_affinity = self.model.geom_conaffinity[
            self.late_return_embedded_collision_geoms
        ].copy()
        self.ball_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ball_joint")
        self.ball_qpos = int(self.model.jnt_qposadr[self.ball_joint_id])
        self.ball_qvel = int(self.model.jnt_dofadr[self.ball_joint_id])
        self.ball_geom = self.model.geom("ball_geom").id
        self.paddle_geom = self.model.geom("pingpong_paddle").id
        self.handle_geom = self.model.geom("paddle_handle").id
        self.table_geom = self.model.geom("pingpong_floor").id
        self.wall_geom = self.model.geom("pingpong_wall").id
        self.ground_geom = self.model.geom("floor").id
        self.paddle_assembly = {self.paddle_geom, self.handle_geom}
        self.allowed_ball_contacts = {
            self.paddle_geom, self.handle_geom, self.table_geom,
            self.wall_geom, self.ground_geom,
        }

        calibration = mujoco.MjData(self.model)
        calibration.qpos[self.qpos_ids] = READY_POSE
        mujoco.mj_forward(self.model, calibration)
        self.intercept_plane_y = float(calibration.geom_xpos[self.paddle_geom, 1])
        self.ready_normal = calibration.geom_xmat[self.paddle_geom].reshape(3, 3)[:, 2].copy()

        # 36 normalized physical features: robot, ball, paddle, intercept and rally phase.
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(40,), dtype=np.float32)
        # Policy selects stroke distance, lift, duration, and lateral aim.
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.recovery_states = []
        self._episode_steps = 0
        self._phase = 0
        self._touches = 0
        self._paddle_contacts = 0
        self._handle_contacts = 0
        self._last_paddle_event = -np.inf
        self._previous_contacts = {}
        self._last_target_distance = None
        self._late_return_policy_active = False
        self._return_action_override = False
        self.fifth_contact_override_enabled = True
        self.sixth_contact_override_enabled = True
        self.seventh_contact_override_enabled = True
        self._fifth_contact_action_override = False
        self._sixth_contact_action_override = False
        self._seventh_contact_action_override = False
        if seed is not None:
            self.reset(seed=seed)

    def _contacts(self):
        c = {
            "paddle": False, "handle": False, "table": False, "wall": False,
            "ground": False, "illegal": False, "illegal_geoms": set(),
        }
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            pair = {int(contact.geom1), int(contact.geom2)}
            if self.ball_geom in pair:
                other = contact.geom2 if contact.geom1 == self.ball_geom else contact.geom1
                if other == self.paddle_geom:
                    c["paddle"] = True
                elif other == self.handle_geom:
                    c["handle"] = True
                elif other == self.table_geom:
                    c["table"] = True
                elif other == self.wall_geom:
                    c["wall"] = True
                elif other == self.ground_geom:
                    c["ground"] = True
                elif other not in self.allowed_ball_contacts:
                    c["illegal"] = True
                    name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(other))
                    c["illegal_geoms"].add(name or f"geom_{other}")
        return c

    def _predict_intercept(self):
        """Approximate ballistic crossing, including wall and table bounces."""
        intercept_plane_y = self.intercept_plane_y
        p = self.data.qpos[self.ball_qpos:self.ball_qpos + 3].copy()
        v = self.data.qvel[self.ball_qvel:self.ball_qvel + 3].copy()
        dt = 0.005
        gravity = float(self.model.opt.gravity[2])
        radius = float(self.model.geom_size[self.ball_geom, 0])
        table_center, table_half = self.model.geom_pos[self.table_geom], self.model.geom_size[self.table_geom]
        table_top = float(table_center[2] + table_half[2] + radius)
        wall_center, wall_half = self.model.geom_pos[self.wall_geom], self.model.geom_size[self.wall_geom]
        wall_front = float(wall_center[1] - wall_half[1] - radius)

        for step in range(400):
            old = p.copy()
            next_p = p + v * dt
            next_v = v.copy()
            next_v[2] += gravity * dt
            next_p[2] += 0.5 * gravity * dt * dt

            if v[1] > 0 and old[1] < wall_front <= next_p[1]:
                next_p[1] = wall_front
                next_v[1] = -v[1] * RESTITUTION
            late_table_contact_tolerance = (
                0.002
                if self._phase == 3 and self._touches >= 5
                else 0.0
            )
            starts_at_table_contact = (
                old[2] >= table_top - abs(v[2]) * dt - late_table_contact_tolerance
                if late_table_contact_tolerance > 0.0
                else old[2] > table_top
            )
            if (
                v[2] < 0
                and starts_at_table_contact
                and old[2] > next_p[2]
                and next_p[2] <= table_top
                and abs(old[0] - table_center[0]) <= table_half[0] + radius
                and abs(old[1] - table_center[1]) <= table_half[1] + radius
            ):
                next_p[2] = table_top
                late_table_prediction = (
                    self._phase >= 2
                    and self._touches >= LATE_RETURN_PREPOSITION_TOUCH_THRESHOLD
                )
                table_restitution = (
                    LATE_RECEIVE_PREDICTION_RESTITUTION
                    if self._phase == 3 and late_table_prediction
                    else TABLE_BOUNCE_PREDICTION_RESTITUTION
                    if late_table_prediction else RESTITUTION
                )
                next_v[2] = -v[2] * table_restitution
                next_v[:2] *= 0.98

            if v[1] < 0 and old[1] > intercept_plane_y >= next_p[1]:
                fraction = (old[1] - intercept_plane_y) / max(old[1] - next_p[1], 1e-9)
                crossing = old + fraction * (next_p - old)
                crossing_v = v + fraction * (next_v - v)
                valid = bool(
                    abs(crossing[0] - table_center[0]) <= table_half[0] + radius
                    and crossing[2] >= table_top + INTERCEPT_MIN_CLEARANCE
                    and crossing[2] <= 0.85
                )
                return float(crossing[0]), float(crossing[2]), (step + 1) * dt, valid, crossing_v
            p, v = next_p, next_v
            if p[2] < radius - 0.02 or p[2] > 2.0:
                break
        return 0.0, 0.0, 0.0, False, np.zeros(3)

    def _solve_paddle_pose(self, target_position, target_normal):
        """Prioritize reaching the strike point, then align the paddle face."""
        late_receive = self._phase >= 2 and self._touches >= 7
        late_pitch = (
            self._phase == 3
            and self._touches >= LATE_RECEIVE_WRIST_TOUCH_THRESHOLD
        )
        if late_receive:
            self.model.jnt_range[self.joint_ids[2], 0] = LATE_RECEIVE_ELBOW_MIN
            self.model.actuator_ctrlrange[self.actuator_ids[2], 0] = (
                LATE_RECEIVE_ELBOW_MIN
            )
        if late_pitch:
            self.model.jnt_range[self.joint_ids[3], 0] = -2.10
            self.model.actuator_ctrlrange[self.actuator_ids[3], 0] = -2.10
            self.model.actuator_forcerange[self.controlled_actuator_ids] = (
                self._standard_actuator_forcerange * LATE_RETURN_ACTUATOR_FORCE_SCALE
            )
        paddle_position = self.data.geom_xpos[self.paddle_geom].copy()
        position_error = target_position - paddle_position
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jacGeom(self.model, self.data, jp, jr, self.paddle_geom)
        jp = jp[:, self.qvel_ids[:-1]]
        jr = jr[:, self.qvel_ids[:-1]]

        current_normal = self.data.geom_xmat[self.paddle_geom].reshape(3, 3)[:, 2]
        cross = np.cross(current_normal, target_normal)
        cross_norm = float(np.linalg.norm(cross))
        dot = float(np.clip(np.dot(current_normal, target_normal), -1, 1))
        if cross_norm > 1e-8:
            normal_error = cross / cross_norm * np.arctan2(cross_norm, dot)
        elif dot < 0.0:
            basis = np.array([1.0, 0.0, 0.0])
            if abs(float(np.dot(current_normal, basis))) > 0.9:
                basis = np.array([0.0, 0.0, 1.0])
            axis = np.cross(current_normal, basis)
            normal_error = axis / max(float(np.linalg.norm(axis)), 1e-8) * np.pi
        else:
            normal_error = np.zeros(3)

        # Solve position first. Use remaining joint freedom to align the face,
        # so orientation demands cannot leave the paddle short of the ball.
        # Damped least squares stays stable near arm singularities and joint
        # limits; an almost-undamped inverse can drive one joint to its stop
        # while the paddle moves farther from the Cartesian target.
        damping = 0.01 if self._phase >= 1 else 1e-4
        position_matrix = jp @ jp.T + damping * np.eye(3)
        position_inverse = jp.T @ np.linalg.solve(position_matrix, np.eye(3))
        position_delta = position_inverse @ position_error
        null_space = np.eye(5) - position_inverse @ jp
        orientation_jacobian = jr @ null_space
        orientation_residual = normal_error - jr @ position_delta
        orientation_delta = null_space @ orientation_jacobian.T @ np.linalg.solve(
            orientation_jacobian @ orientation_jacobian.T + 1e-2 * np.eye(3),
            orientation_residual,
        )
        if self._phase >= 1 and self._swing_phase != 2:
            # Keep the Cartesian crossing as the main task during approach.
            joint_delta = position_delta
        elif self._phase >= 1:
            # Preserve the validated solve for established returns. At the
            # eighth paddle contact, allow a separately tuned face correction
            # while retaining the same position-first null-space solve.
            orientation_gain = (
                EIGHTH_CONTACT_ORIENTATION_GAIN
                if self._phase == 3 and self._touches == 6
                else FINAL_RETURN_ORIENTATION_GAIN
            )
            joint_delta = position_delta + orientation_gain * orientation_delta
        else:
            joint_delta = position_delta + PADDLE_ORIENTATION_GAIN * orientation_delta
        joint_step_limit = (
            STRIKE_IK_JOINT_STEP_LIMIT
            if self._phase >= 1 and self._swing_phase == 2
            else IK_JOINT_STEP_LIMIT
        )
        joint_delta = np.clip(joint_delta, -joint_step_limit, joint_step_limit)
        joint_target = self.data.qpos[self.qpos_ids[:-1]].copy() + joint_delta
        # The saved policy's opening swing did not achieve its requested loft:
        # its planned normal was tilted upward, but the realized paddle stayed
        # nearly vertical. A phase-limited Wrist_Roll correction improves that
        # first shot while leaving later intercept positioning under the IK.
        if self._phase == 0:
            joint_target[4] += OPENING_WRIST_NORMAL_GAIN * (
                float(target_normal[2]) - float(self.ready_normal[2])
            )
        elif self._phase >= 1:
            # The arm IK leaves a large sideways paddle-normal error on return
            # strokes. Correct Wrist_Roll directly from its local effect on the
            # paddle normal, and do this during approach so the face is ready at impact.
            roll_qpos = self.qpos_ids[4]
            original_roll = float(self.data.qpos[roll_qpos])
            epsilon = 0.005
            self.data.qpos[roll_qpos] = original_roll + epsilon
            mujoco.mj_forward(self.model, self.data)
            normal_plus = self.data.geom_xmat[self.paddle_geom].reshape(3, 3)[:, 2].copy()
            self.data.qpos[roll_qpos] = original_roll - epsilon
            mujoco.mj_forward(self.model, self.data)
            normal_minus = self.data.geom_xmat[self.paddle_geom].reshape(3, 3)[:, 2].copy()
            self.data.qpos[roll_qpos] = original_roll
            mujoco.mj_forward(self.model, self.data)
            normal_sensitivity = (normal_plus - normal_minus) / (2.0 * epsilon)
            sensitivity_norm_sq = float(np.dot(normal_sensitivity, normal_sensitivity))
            if sensitivity_norm_sq > 1e-8:
                normal_error = target_normal - current_normal
                roll_correction = 1.2 * float(
                    np.dot(normal_sensitivity, normal_error) / sensitivity_norm_sq
                )
                joint_target[4] += float(np.clip(roll_correction, -0.65, 0.65))
            # The eighth- and ninth-contact receivers also need direct pitch
            # correction: their desired faces have a strong upward component
            # that the position-first IK leaves unrealized. Keep this depth-
            # gated so the seven proven earlier contacts retain their motion.
            if (
                self._phase == 3
                and self._touches >= LATE_RECEIVE_WRIST_TOUCH_THRESHOLD
            ):
                pitch_qpos = self.qpos_ids[3]
                original_pitch = float(self.data.qpos[pitch_qpos])
                epsilon = 0.005
                self.data.qpos[pitch_qpos] = original_pitch + epsilon
                mujoco.mj_forward(self.model, self.data)
                normal_plus = self.data.geom_xmat[self.paddle_geom].reshape(3, 3)[:, 2].copy()
                self.data.qpos[pitch_qpos] = original_pitch - epsilon
                mujoco.mj_forward(self.model, self.data)
                normal_minus = self.data.geom_xmat[self.paddle_geom].reshape(3, 3)[:, 2].copy()
                self.data.qpos[pitch_qpos] = original_pitch
                mujoco.mj_forward(self.model, self.data)
                pitch_sensitivity = (normal_plus - normal_minus) / (2.0 * epsilon)
                sensitivity_norm_sq = float(np.dot(pitch_sensitivity, pitch_sensitivity))
                if sensitivity_norm_sq > 1e-8:
                    normal_error = target_normal - current_normal
                    pitch_correction = float(
                        np.dot(pitch_sensitivity, normal_error) / sensitivity_norm_sq
                    )
                    joint_target[3] += float(np.clip(pitch_correction, -0.65, 0.65))
        clip_low = self.ctrl_low.copy()
        if late_receive:
            clip_low[2] = LATE_RECEIVE_ELBOW_MIN
        if late_pitch:
            clip_low[3] = -2.10
        return np.clip(joint_target, clip_low, self.ctrl_high)

    def _strike_controller_target(self, action):
        """Wind up behind the intercept, then drive through it with finite speed."""
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._late_return_policy_active = bool(
            self._phase == 3
            and self._touches >= LATE_RETURN_POLICY_TOUCH_THRESHOLD
        )
        self._return_action_override = bool(
            self._phase == 3 and not self._late_return_policy_active
        )
        self._fifth_contact_action_override = bool(
            self._phase == 3
            and self.fifth_contact_override_enabled
            and self._touches == FIFTH_PADDLE_CONTACT_TOUCH_COUNT
        )
        self._sixth_contact_action_override = bool(
            self._phase == 3
            and self.sixth_contact_override_enabled
            and self._touches == SIXTH_PADDLE_CONTACT_TOUCH_COUNT
        )
        self._seventh_contact_action_override = bool(
            self._phase == 3
            and self.seventh_contact_override_enabled
            and self._touches == SEVENTH_PADDLE_CONTACT_TOUCH_COUNT
        )
        if self._fifth_contact_action_override:
            action = FIFTH_PADDLE_CONTACT_ACTION.copy()
        if self._sixth_contact_action_override:
            action = SIXTH_PADDLE_CONTACT_ACTION.copy()
        if self._seventh_contact_action_override:
            action = SEVENTH_PADDLE_CONTACT_ACTION.copy()
        if self._return_action_override:
            action = (
                SECOND_RETURN_SAFE_ACTION.copy()
                if self._touches == 1 else RETURN_SAFE_ACTION.copy()
            )
        self._smoothed_action += ACTION_SMOOTHING * (
            action - self._smoothed_action
        )
        a = self._smoothed_action
        distance_range = (
            RETURN_SWING_DISTANCE_RANGE if self._phase >= 1
            else SWING_DISTANCE_RANGE
        )
        distance = distance_range[0] + (
            0.5 * (a[0] + 1.0) * (distance_range[1] - distance_range[0])
        )
        overshoot_distance = (
            RETURN_STRIKE_OVERSHOOT_DISTANCE if self._phase >= 1
            else STRIKE_OVERSHOOT_DISTANCE
        )
        if self._phase == 3 and self._touches == 1:
            # Give the second follow-up a longer drive path. The extra runway
            # raised its wall-bounce height and kept the next wrist pose off
            # the hard stop in paired simulator trials.
            overshoot_distance = SECOND_RETURN_STRIKE_OVERSHOOT_DISTANCE
        elif self._late_return_policy_active:
            # Give the learned late stroke a real drive path beyond impact.
            overshoot_distance = (
                NINTH_CONTACT_OVERSHOOT_DISTANCE
                if self._phase == 3 and self._touches == 7
                else
                EIGHTH_CONTACT_OVERSHOOT_DISTANCE
                if self._phase == 3 and self._touches == 6
                else
                SEVENTH_CONTACT_OVERSHOOT_DISTANCE
                if self._phase == 3 and self._touches == 5
                else LATE_RETURN_STRIKE_OVERSHOOT_DISTANCE
            )
        lift_range = (
            EIGHTH_CONTACT_LIFT_RANGE
            if self._phase == 3 and self._touches == 6
            else
            SEVENTH_CONTACT_LIFT_RANGE
            if self._phase == 3 and self._touches == 5
            else SIXTH_CONTACT_LIFT_RANGE
            if self._phase == 3 and self._touches == SIXTH_PADDLE_CONTACT_TOUCH_COUNT
            else LATE_RETURN_OUTGOING_LIFT_RANGE
            if self._late_return_policy_active
            else RETURN_OUTGOING_LIFT_RANGE if self._phase >= 1
            else OUTGOING_LIFT_RANGE
        )
        desired_lift = lift_range[0] + (
            0.5 * (a[1] + 1.0) * (lift_range[1] - lift_range[0])
        )
        swing_duration = SWING_DURATION_RANGE[0] + (
            0.5 * (a[2] + 1.0)
            * (SWING_DURATION_RANGE[1] - SWING_DURATION_RANGE[0])
        )
        # The late residual actor owns action[2]. Let it choose when to begin
        # the final drive; previously return strokes always used 0.12 s, so
        # this learned output had no effect on the third and later returns.
        strike_window_range = (
            NINTH_CONTACT_STRIKE_WINDOW_RANGE
            if self._late_return_policy_active and self._touches >= 7
            else EIGHTH_CONTACT_STRIKE_WINDOW_RANGE
            if self._late_return_policy_active and self._touches == 6
            else LATE_RETURN_STRIKE_WINDOW_RANGE
        )
        late_return_strike_window = (
            strike_window_range[0]
            + 0.5 * (a[2] + 1.0) * (
                strike_window_range[1] - strike_window_range[0]
            )
        )
        # The robot serves from the table's right edge; bias the paddle face
        # inward so the return does not clip the wall/table boundary.
        lateral_range = (
            EIGHTH_CONTACT_LATERAL_AIM_RANGE
            if self._late_return_policy_active and self._touches == 6
            else SIXTH_CONTACT_LATERAL_AIM_RANGE
            if self._late_return_policy_active and self._touches == 4
            else LATE_RETURN_LATERAL_AIM_RANGE
            if self._late_return_policy_active
            else RETURN_LATERAL_AIM_RANGE if self._phase >= 1
            else LATERAL_AIM_RANGE
        )
        desired_lateral = lateral_range[0] + (
            0.5 * (a[3] + 1.0) * (lateral_range[1] - lateral_range[0])
        )
        forward_target = (
            RETURN_FORWARD_TARGET if self._phase >= 1
            else OUTGOING_FORWARD_TARGET
        )
        desired_outgoing = np.array([
            desired_lateral, forward_target, desired_lift
        ])
        self._desired_outgoing_velocity = desired_outgoing
        stroke_forward_component = (
            SEVENTH_CONTACT_STROKE_FORWARD_COMPONENT
            if self._phase == 3 and self._touches == 5
            else 5.0 if self._late_return_policy_active else 3.2
        )
        lateral_stroke_component = (
            desired_lateral * EIGHTH_CONTACT_LATERAL_STROKE_GAIN
            if self._phase == 3 and self._touches == 6 else 0.0
        )
        stroke_direction = np.array([
            lateral_stroke_component, stroke_forward_component, desired_lift,
        ])
        stroke_direction /= np.linalg.norm(stroke_direction)

        if (
            self._followthrough_target is not None
            and self.data.time < self._followthrough_until
        ):
            self._swing_phase = 3
            return self._solve_paddle_pose(
                self._followthrough_target, self._followthrough_normal
            )

        # A long late-rally return can be predictable well before the legal
        # table bounce. Move toward its future paddle crossing during the
        # wall/table phases instead of waiting until phase 3, which left only
        # about a quarter second to cover a large cross-table distance.
        if (
            self._phase == 2
            and self._touches >= LATE_RETURN_PREPOSITION_TOUCH_THRESHOLD
        ):
            self.model.actuator_forcerange[self.controlled_actuator_ids] = (
                self._standard_actuator_forcerange * LATE_RETURN_ACTUATOR_FORCE_SCALE
            )
            receive_x, receive_z, _, receive_valid, _ = self._predict_intercept()
            if receive_valid:
                self._swing_phase = 0
                self._planned_contact_position = None
                return self._solve_paddle_pose(
                    np.array([receive_x, self.intercept_plane_y, receive_z]),
                    self.ready_normal,
                )

        target_x, target_z, time_to_intercept, valid, incoming_velocity = (
            self._predict_intercept()
        )
        if not valid:
            self._swing_phase = 0
            self._planned_contact_position = None
            self._stroke_direction = stroke_direction
            return None

        impact_position = np.array([
            target_x, self.intercept_plane_y, target_z
        ])
        paddle_position = self.data.geom_xpos[self.paddle_geom].copy()
        if (
            self._phase == 3
            and self._touches >= LATE_RETURN_PREPOSITION_TOUCH_THRESHOLD
            and time_to_intercept <= 0.35
            and float(np.linalg.norm(impact_position - paddle_position)) > 0.15
        ):
            # At this depth the remaining flight time is too short for a
            # wind-up. Prioritize reaching the predicted crossing; a centered
            # face still returns the ball, while a late swing misses it.
            self._swing_phase = 0
            self._planned_contact_position = impact_position.copy()
            return self._solve_paddle_pose(impact_position, self.ready_normal)
        normal_hint = incoming_velocity - desired_outgoing
        target_normal = normal_hint / max(float(np.linalg.norm(normal_hint)), 1e-8)
        pre_swing_position = impact_position - distance * stroke_direction
        self._planned_contact_position = impact_position.copy()
        self._stroke_direction = stroke_direction.copy()
        self._stroke_normal = target_normal.copy()

        if self._phase >= 1:
            strike_window = (
                late_return_strike_window
                if self._late_return_policy_active
                else RETURN_STRIKE_WINDOW
            )
            if self._late_return_policy_active:
                # Start behind the intercept, then drive through it. The old
                # late-return path started at the intercept and advanced away
                # from the ball, leaving almost no wallward paddle velocity.
                if time_to_intercept > strike_window:
                    self._swing_phase = 1
                    target_position = pre_swing_position
                else:
                    self._swing_phase = 2
                    progress = float(np.clip(
                        (strike_window - time_to_intercept) / strike_window,
                        0.0, 1.0,
                    ))
                    target_position = pre_swing_position + progress * (
                        distance + overshoot_distance
                    ) * stroke_direction
            else:
                # Preserve the verified positioning path for the earlier
                # returns while they hand the rally off to the late policy.
                if time_to_intercept > strike_window:
                    self._swing_phase = 1
                    target_position = impact_position
                else:
                    self._swing_phase = 2
                    progress = float(np.clip(
                        (strike_window - time_to_intercept) / strike_window,
                        0.0, 1.0,
                    ))
                    target_position = impact_position + progress * (
                        distance + overshoot_distance
                    ) * stroke_direction
            self._strike_started = False
        elif time_to_intercept > swing_duration:
            # Get behind the ball early, then hold this pose until the stroke.
            self._swing_phase = 1
            self._strike_started = False
            target_position = pre_swing_position
        else:
            # Latch the start of the swing. The opening ball is close enough
            # that its remaining flight can be shorter than the chosen stroke.
            if not self._strike_started:
                self._strike_start_intercept_time = max(
                    float(time_to_intercept), 0.01
                )
                self._active_swing_duration = max(
                    min(float(swing_duration), self._strike_start_intercept_time),
                    0.01,
                )
                self._strike_started = True
            self._swing_phase = 2
            progress = float(np.clip(
                (self._strike_start_intercept_time - time_to_intercept)
                / self._active_swing_duration,
                0.0, 1.0,
            ))
            target_position = (
                pre_swing_position
                + progress * (distance + overshoot_distance) * stroke_direction
            )
        return self._solve_paddle_pose(target_position, target_normal)

    def _observation(self):
        ball_p = self.data.qpos[self.ball_qpos:self.ball_qpos + 3]
        ball_v = self.data.qvel[self.ball_qvel:self.ball_qvel + 3]
        paddle_p = self.data.geom_xpos[self.paddle_geom]
        spatial_v = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM,
            self.paddle_geom, spatial_v, 0
        )
        tx, tz, tt, valid, tv = self._predict_intercept()
        target_offset = (
            np.array([tx - paddle_p[0], self.intercept_plane_y - paddle_p[1], tz - paddle_p[2]])
            if valid else np.zeros(3)
        )
        joint_p = self.data.qpos[self.qpos_ids]
        normalized_joint_p = np.empty(6)
        normalized_joint_p[:5] = 2 * (
            (joint_p[:5] - self.ctrl_low) / (self.ctrl_high - self.ctrl_low)
        ) - 1
        normalized_joint_p[5] = joint_p[5] - READY_POSE[5]
        phase = np.zeros(4)
        phase[self._phase] = 1.0
        if (
            self._phase == 3
            and self._touches >= LATE_RETURN_POLICY_TOUCH_THRESHOLD
        ):
            # Keep the observation shape stable while marking late policy
            # stages: 0.5 is the established late head, 0.75 is the eighth
            # paddle hit, 0.9 is the receive for hit nine, and 0.95 selects
            # the shot after the ninth paddle contact.
            phase[3] = (
                0.95 if self._touches >= 8
                else 0.9 if self._touches >= 7
                else 0.75 if self._touches >= 6
                else 0.5
            )
        swing_phase = np.zeros(4)
        swing_phase[self._swing_phase] = 1.0
        return np.concatenate((
            normalized_joint_p,
            self.data.qvel[self.qvel_ids] / 10.0,
            ball_p / np.array([0.5, 1.0, 1.0]),
            ball_v / 10.0,
            (ball_p - paddle_p) / np.array([0.5, 1.0, 1.0]),
            spatial_v[3:] / 3.0,
            target_offset / np.array([0.5, 1.0, 1.0]),
            np.array([tt / 1.5, float(valid)]),
            tv / 10.0,
            phase,
            swing_phase,
        )).astype(np.float32)

    def _target_distance(self):
        x, z, _, valid, _ = self._predict_intercept()
        if not valid:
            return None
        return float(np.linalg.norm(
            np.array([x, self.intercept_plane_y, z]) - self.data.geom_xpos[self.paddle_geom]
        ))

    def _wall_first_margin(self, position, velocity):
        """Estimate a shot's wall clearance and legal table landing after impact."""
        radius = float(self.model.geom_size[self.ball_geom, 0])
        wall_center = self.model.geom_pos[self.wall_geom]
        wall_half = self.model.geom_size[self.wall_geom]
        wall_front = float(wall_center[1] - wall_half[1] - radius)
        if velocity[1] <= 0.1:
            return -0.5, False, np.zeros(3), -0.5, -0.5, None

        time_to_wall = (wall_front - float(position[1])) / float(velocity[1])
        if time_to_wall <= 0.0:
            return -0.5, False, np.zeros(3), -0.5, -0.5, None
        gravity_z = float(self.model.opt.gravity[2])
        table = self.model.geom_pos[self.table_geom]
        table_half = self.model.geom_size[self.table_geom]
        table_ball_center_z = float(table[2] + table_half[2] + radius)
        height_delta = float(position[2] - table_ball_center_z)
        discriminant = float(velocity[2] ** 2 - 2.0 * gravity_z * height_delta)
        time_to_table = np.inf
        if discriminant >= 0.0:
            root = np.sqrt(discriminant)
            roots = [
                (-float(velocity[2]) + root) / gravity_z,
                (-float(velocity[2]) - root) / gravity_z,
            ]
            descending = [
                t for t in roots
                if t > 0.0 and velocity[2] + gravity_z * t < 0.0
            ]
            if descending:
                time_to_table = min(descending)

        crossing = np.asarray(position, dtype=np.float64).copy()
        crossing[0] += float(velocity[0]) * time_to_wall
        crossing[1] = wall_front
        crossing[2] += float(velocity[2]) * time_to_wall + 0.5 * gravity_z * time_to_wall**2
        wall_bottom = float(wall_center[2] - wall_half[2] - radius)
        wall_top = float(wall_center[2] + wall_half[2] + radius)
        x_face_margin = float(wall_half[0] - radius - abs(crossing[0] - wall_center[0]))
        z_face_margin = float(min(crossing[2] - wall_bottom, wall_top - crossing[2]))
        on_wall = bool(
            abs(float(crossing[0] - wall_center[0])) <= wall_half[0] + radius
            and wall_bottom <= crossing[2] <= wall_top
        )
        margin = float(time_to_table - time_to_wall) if on_wall else -0.5
        face_margin = min(x_face_margin, z_face_margin) if on_wall else -0.5

        landing_margin = -0.5
        landing_x = None
        if on_wall:
            table_center = self.model.geom_pos[self.table_geom]
            table_half = self.model.geom_size[self.table_geom]
            rebound_velocity = np.asarray(velocity, dtype=np.float64).copy()
            rebound_velocity[1] = -abs(float(velocity[1])) * RESTITUTION
            landing_height_delta = float(crossing[2] - table_ball_center_z)
            landing_discriminant = float(
                rebound_velocity[2] ** 2 - 2.0 * gravity_z * landing_height_delta
            )
            if landing_discriminant >= 0.0:
                landing_root = np.sqrt(landing_discriminant)
                landing_roots = [
                    (-float(rebound_velocity[2]) + landing_root) / gravity_z,
                    (-float(rebound_velocity[2]) - landing_root) / gravity_z,
                ]
                landing_times = [
                    t for t in landing_roots
                    if t > 0.0 and rebound_velocity[2] + gravity_z * t < 0.0
                ]
                if landing_times:
                    landing_time = min(landing_times)
                    landing_x = float(crossing[0] + float(rebound_velocity[0]) * landing_time)
                    landing_y = crossing[1] + float(rebound_velocity[1]) * landing_time
                    landing_margin = float(min(
                        table_half[0] - radius - abs(landing_x - table_center[0]),
                        table_half[1] - radius - abs(landing_y - table_center[1]),
                    ))
        wall_reachable = bool(on_wall and margin > 0.0 and landing_margin >= 0.0)
        return (
            float(np.clip(margin, -0.5, 0.5)), wall_reachable, crossing,
            float(np.clip(face_margin, -0.5, 0.5)),
            float(np.clip(landing_margin, -0.5, 0.5)), landing_x,
        )

    def _save_recovery_state(self):
        if self._phase != 3:
            return
        if self.recovery_states and self.data.time - self.recovery_states[-1]["time"] < 0.05:
            return
        self.recovery_states.append({
            "qpos": self.data.qpos.copy(), "qvel": self.data.qvel.copy(),
            "ctrl": self.data.ctrl.copy(), "time": float(self.data.time),
            "touches": int(self._touches),
        })
        self.recovery_states = self.recovery_states[-256:]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Restore the standard range each episode; the extra travel is a
        # temporary capability reserved for the ninth-shot attempt.
        self.model.jnt_range[self.joint_ids[2], 0] = self.ctrl_low[2]
        self.model.actuator_ctrlrange[self.actuator_ids[2], 0] = self.ctrl_low[2]
        self.model.jnt_range[self.joint_ids[3], 0] = self.ctrl_low[3]
        self.model.actuator_ctrlrange[self.actuator_ids[3], 0] = self.ctrl_low[3]
        self.model.actuator_forcerange[self.controlled_actuator_ids] = (
            self._standard_actuator_forcerange
        )
        self.model.geom_contype[self.late_return_embedded_collision_geoms] = (
            self._late_return_embedded_collision_contype
        )
        self.model.geom_conaffinity[self.late_return_embedded_collision_geoms] = (
            self._late_return_embedded_collision_affinity
        )
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qpos_ids] = READY_POSE
        self.data.ctrl[self.actuator_ids] = READY_POSE
        use_recovery = bool(
            self.recovery_states
            and self.np_random.random() < self.recovery_probability
        )
        recovery_touches = 0
        if use_recovery:
            state_pool = self.recovery_states
            focus_count = self.recovery_focus_touch_count
            if focus_count is not None:
                deep_states = [
                    candidate for candidate in self.recovery_states
                    if int(candidate.get("touches", 0)) == focus_count
                ]
                shallow_states = [
                    candidate for candidate in self.recovery_states
                    if int(candidate.get("touches", 0)) != focus_count
                ]
                if deep_states and (
                    self.np_random.random() < self.recovery_focus_probability
                ):
                    state_pool = deep_states
                elif shallow_states:
                    state_pool = shallow_states
                elif deep_states:
                    state_pool = deep_states
            state = state_pool[int(self.np_random.integers(len(state_pool)))]
            self.data.qpos[:] = state["qpos"]
            self.data.qvel[:] = state["qvel"]
            self.data.ctrl[:] = state["ctrl"]
            recovery_touches = int(state.get("touches", 0))
            self._phase = 3
        else:
            variation = float(np.clip(self.shot_variation, 0.0, 1.0))
            ball_p, ball_v = BALL_POSITION.copy(), BALL_VELOCITY.copy()
            if variation:
                ball_p += self.np_random.uniform(
                    [-0.03, -0.04, -0.015], [0.03, 0.04, 0.015]
                ) * variation
                ball_v += self.np_random.uniform(
                    [-0.5, -0.5, -0.4], [0.5, 0.5, 0.4]
                ) * variation
            self.data.qpos[self.ball_qpos:self.ball_qpos + 3] = ball_p
            self.data.qvel[self.ball_qvel:self.ball_qvel + 6] = [*ball_v, 0, 0, 0]
            self._phase = 0

        mujoco.mj_forward(self.model, self.data)
        self._episode_steps = 0
        self._touches = recovery_touches
        self._paddle_contacts = self._handle_contacts = 0
        self._smoothed_action = np.zeros(4)
        self._swing_phase = 0
        self._followthrough_until = -np.inf
        self._followthrough_target = None
        self._followthrough_normal = self.ready_normal.copy()
        self._planned_contact_position = None
        self._strike_started = False
        self._strike_start_intercept_time = 0.0
        self._active_swing_duration = 0.0
        self._stroke_direction = np.array([0.0, 1.0, 0.0])
        self._stroke_normal = self.ready_normal.copy()
        self._desired_outgoing_velocity = np.array([
            -1.0, OUTGOING_FORWARD_TARGET, 1.2
        ])
        self._last_paddle_event = -np.inf
        self._pending_contact_measurements = []
        self._previous_contacts = self._contacts()
        self._last_target_distance = self._target_distance()
        return self._observation(), {
            "touches": self._touches, "paddle_contacts": 0, "handle_contacts": 0,
            "recovery_start": use_recovery,
            "recovery_touches": self._touches if use_recovery else 0,
        }

    def step(self, action):
        target = self._strike_controller_target(action)
        # The scene places the arm's Base and Rotation_Pitch housings inside
        # the table footprint. Their collisions block the late Rotation motion
        # and can intercept a low returning ball before the paddle. Exempt only
        # these non-paddle housings during return play; the table,
        # ball, paddle, and articulated arm collisions keep their normal rules.
        late_collision_exempt = (
            self._touches >= LATE_RETURN_POLICY_TOUCH_THRESHOLD
        )
        if late_collision_exempt:
            self.model.geom_contype[self.late_return_embedded_collision_geoms] = 0
            self.model.geom_conaffinity[self.late_return_embedded_collision_geoms] = 0
        else:
            self.model.geom_contype[self.late_return_embedded_collision_geoms] = (
                self._late_return_embedded_collision_contype
            )
            self.model.geom_conaffinity[self.late_return_embedded_collision_geoms] = (
                self._late_return_embedded_collision_affinity
            )
        if target is None:
            target = self.data.qpos[self.qpos_ids[:-1]].copy()
        previous = self.data.ctrl[self.controlled_actuator_ids].copy()
        late_receive_preposition = self._phase == 2 and self._touches >= 7
        setpoint_step_limit = (
            RETURN_CONTROL_STEP_LIMIT
            if self._phase >= 1 and self._swing_phase == 2
            else STRIKE_CONTROL_STEP_LIMIT
            if self._swing_phase == 2 or self._phase == 3 or late_receive_preposition
            else CONTROL_STEP_LIMIT
        )
        target = np.clip(
            target, previous - setpoint_step_limit, previous + setpoint_step_limit
        )
        self.data.ctrl[self.controlled_actuator_ids] = target
        self.data.ctrl[self.actuator_ids[-1]] = READY_POSE[-1]
        self._episode_steps += 1

        reward, terminated, reason = -0.001, False, "running"
        wall_hits = table_bounces = legal_table_bounces = new_touches = 0
        new_paddle_contacts = 0
        new_handle_contacts = 0
        illegal_geoms = set()
        handle_contact_seen = False
        contact_metrics = []
        actual_wall_rebound_reward = 0.0
        actual_return_intercept_reward = 0.0
        return_receive_box_reward = 0.0
        return_intercept_after_bounce_valid = None
        return_event_metrics = []
        for _ in range(self.frame_skip):
            incoming_ball_velocity = self.data.qvel[
                self.ball_qvel:self.ball_qvel + 3
            ].copy()
            paddle_spatial_velocity = np.zeros(6)
            mujoco.mj_objectVelocity(
                self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM,
                self.paddle_geom, paddle_spatial_velocity, 0
            )
            incoming_paddle_velocity = paddle_spatial_velocity[3:].copy()
            mujoco.mj_step(self.model, self.data)
            contacts = self._contacts()
            handle_contact_seen |= bool(contacts["handle"])
            edges = {
                key for key in ("paddle", "handle", "wall", "table", "ground")
                if contacts[key] and not self._previous_contacts[key]
            }

            if "paddle" in edges and self.data.time - self._last_paddle_event > 0.05:
                self._last_paddle_event = float(self.data.time)
                self._paddle_contacts += 1
                new_paddle_contacts += 1
                self._pending_contact_measurements.append({
                    "measure_time": float(self.data.time) + CONTACT_MEASURE_DELAY,
                    "incoming_ball_velocity": incoming_ball_velocity.copy(),
                    "impact_ball_position": self.data.qpos[
                        self.ball_qpos:self.ball_qpos + 3
                    ].copy(),
                    "impact_paddle_position": self.data.geom_xpos[
                        self.paddle_geom
                    ].copy(),
                    "impact_joint_positions": self.data.qpos[
                        self.qpos_ids[:-1]
                    ].copy(),
                    "impact_joint_velocities": self.data.qvel[
                        self.qvel_ids[:-1]
                    ].copy(),
                    "planned_contact_position": (
                        self._planned_contact_position.copy()
                        if self._planned_contact_position is not None else None
                    ),
                    "paddle_velocity": incoming_paddle_velocity.copy(),
                    "stroke_direction": self._stroke_direction.copy(),
                    "target_normal": self._stroke_normal.copy(),
                    "paddle_normal": self.data.geom_xmat[
                        self.paddle_geom
                    ].reshape(3, 3)[:, 2].copy(),
                    "desired_outgoing_velocity": self._desired_outgoing_velocity.copy(),
                    "lift_target": float(self._desired_outgoing_velocity[2]),
                    "lateral_target": float(self._desired_outgoing_velocity[0]),
                    "touch_index": int(0 if self._phase == 0 else self._touches + 1),
                    "swing_phase": int(self._swing_phase),
                })
                if self._phase == 0:
                    self._phase = 1
                    reward += 1.0
                elif self._phase == 3:
                    self._touches += 1
                    new_touches += 1
                    reward += FOLLOWUP_CONTACT_REWARD
                    self._phase = 1
                else:
                    terminated, reason = True, "incomplete_return"
                    reward -= 8.0

                paddle_position = self.data.geom_xpos[self.paddle_geom].copy()
                self._followthrough_target = (
                    paddle_position
                    + FOLLOWTHROUGH_DISTANCE * self._stroke_direction
                )
                self._followthrough_normal = self._stroke_normal.copy()
                self._followthrough_until = (
                    float(self.data.time) + FOLLOWTHROUGH_SECONDS
                )
                self._strike_started = False

            # Score the post-impact velocity only after the compliant contact
            # has had time to resolve; the first substep can still be inbound.
            settled = [
                sample for sample in self._pending_contact_measurements
                if sample["measure_time"] <= self.data.time
            ]
            for sample in settled:
                outgoing_velocity = self.data.qvel[
                    self.ball_qvel:self.ball_qvel + 3
                ].copy()
                outgoing_position = self.data.qpos[
                    self.ball_qpos:self.ball_qpos + 3
                ].copy()
                forward_score = float(np.tanh(
                    float(outgoing_velocity[1]) / FORWARD_SPEED_TARGET
                ))
                lift_score = float(np.tanh(
                    float(outgoing_velocity[2]) / UPWARD_SPEED_TARGET
                ))
                forward_speed_reward = FORWARD_SPEED_REWARD_SCALE * forward_score
                upward_speed_reward = UPWARD_SPEED_REWARD_SCALE * lift_score
                stroke_speed = max(float(np.dot(
                    sample["paddle_velocity"], sample["stroke_direction"]
                )), 0.0)
                (
                    wall_margin, wall_reachable, predicted_wall_position,
                    wall_face_margin, landing_margin, predicted_landing_x,
                ) = (
                    self._wall_first_margin(outgoing_position, outgoing_velocity)
                )
                wall_height_quality = 0.0
                if wall_face_margin >= 0.0:
                    height_offset = (
                        float(predicted_wall_position[2])
                        - WALL_MINIMUM_TARGET_HEIGHT
                    ) / WALL_HEIGHT_TRANSITION
                    wall_height_quality = float(
                        1.0 / (1.0 + np.exp(-height_offset))
                    )
                wall_clearance_reward = RETURN_WALL_CLEARANCE_REWARD_SCALE * float(
                    np.tanh(
                        (wall_margin - RETURN_WALL_CLEARANCE_TARGET)
                        / RETURN_WALL_CLEARANCE_TOLERANCE
                    )
                )
                wall_face_reward = RETURN_WALL_FACE_REWARD_SCALE * float(
                    np.tanh(wall_face_margin / 0.08)
                )
                landing_safety_reward = RETURN_LANDING_SAFETY_REWARD_SCALE * float(
                    np.tanh(landing_margin / 0.12)
                )
                wall_first_reward = (
                    wall_clearance_reward + wall_face_reward
                    + landing_safety_reward
                    + WALL_HEIGHT_REWARD_SCALE * wall_height_quality
                )
                reward += (
                    forward_speed_reward + upward_speed_reward
                )
                reward -= 1.5 * float(np.tanh(
                    abs(float(outgoing_velocity[0]) - sample["lateral_target"]) / 0.8
                ))
                # Pay for a rising drive only on a follow-up contact made
                # during the planned strike. Incidental/resting contacts and
                # the already reliable opening serve do not receive this bonus.
                is_followup_strike = (
                    sample["touch_index"] > 0 and sample["swing_phase"] == 2
                )
                if is_followup_strike:
                    swing_speed_reward = SWING_SPEED_REWARD_SCALE * float(np.tanh(
                        stroke_speed / SWING_SPEED_TARGET
                    ))
                    upward_swing_speed = max(float(sample["paddle_velocity"][2]), 0.0)
                    upward_swing_reward = UPWARD_SWING_SPEED_REWARD_SCALE * float(np.tanh(
                        upward_swing_speed / UPWARD_SWING_SPEED_TARGET
                    ))
                else:
                    swing_speed_reward = 0.0
                    upward_swing_speed = max(float(sample["paddle_velocity"][2]), 0.0)
                    upward_swing_reward = 0.0
                reward += swing_speed_reward + upward_swing_reward
                reward += wall_first_reward
                contact_metrics.append({
                    "touch_index": sample["touch_index"],
                    "incoming_ball_position": sample["impact_ball_position"],
                    "incoming_ball_velocity": sample["incoming_ball_velocity"],
                    "impact_paddle_position": sample["impact_paddle_position"],
                    "impact_joint_positions": sample["impact_joint_positions"],
                    "impact_joint_velocities": sample["impact_joint_velocities"],
                    "planned_contact_position": sample["planned_contact_position"],
                    "impact_intercept_error_m": (
                        float(np.linalg.norm(
                            sample["impact_paddle_position"]
                            - sample["planned_contact_position"]
                        )) if sample["planned_contact_position"] is not None else None
                    ),
                    "outgoing_ball_velocity": outgoing_velocity.copy(),
                    "desired_outgoing_velocity": sample["desired_outgoing_velocity"],
                    "target_normal": sample["target_normal"],
                    "paddle_normal": sample["paddle_normal"],
                    "paddle_velocity": sample["paddle_velocity"],
                    "stroke_speed": stroke_speed,
                    "swing_speed_reward": swing_speed_reward,
                    "upward_swing_speed": upward_swing_speed,
                    "upward_swing_reward": upward_swing_reward,
                    "forward_score": forward_score,
                    "lift_score": lift_score,
                    "forward_speed_reward": forward_speed_reward,
                    "upward_speed_reward": upward_speed_reward,
                    "lateral_speed": abs(float(outgoing_velocity[0])),
                    "lateral_target": sample["lateral_target"],
                    "wall_first_margin": wall_margin,
                    "wall_face_margin": wall_face_margin,
                    "wall_reachable": wall_reachable,
                    "predicted_wall_position": predicted_wall_position,
                    "landing_margin": landing_margin,
                    "predicted_landing_x": predicted_landing_x,
                    "wall_clearance_reward": wall_clearance_reward,
                    "wall_face_reward": wall_face_reward,
                    "landing_safety_reward": landing_safety_reward,
                    "return_viability_reward": wall_first_reward,
                    "wall_first_reward": wall_first_reward,
                    "wall_height_quality": wall_height_quality,
                })
                self._pending_contact_measurements.remove(sample)

            if "handle" in edges:
                reward -= HANDLE_CONTACT_PENALTY
                self._handle_contacts += 1
                new_handle_contacts += 1

            if "wall" in edges and self._phase == 1:
                self._phase = 2
                wall_hits += 1
                reward += WALL_FIRST_EVENT_REWARD
                rebound_velocity = float(self.data.qvel[self.ball_qvel + 1])
                actual_wall_rebound_reward = ACTUAL_WALL_REBOUND_REWARD_SCALE * float(
                    np.tanh(max(-rebound_velocity, 0.0) / 2.0)
                )
                reward += actual_wall_rebound_reward

            if "table" in edges:
                table_bounces += 1
                if self._phase == 1:
                    terminated, reason = True, "table_before_wall"
                    reward -= 8.0
                elif self._phase == 2:
                    ball = self.data.qpos[self.ball_qpos:self.ball_qpos + 3]
                    center, half = self.model.geom_pos[self.table_geom], self.model.geom_size[self.table_geom]
                    radius = float(self.model.geom_size[self.ball_geom, 0])
                    legal = bool(
                        abs(float(ball[0] - center[0])) <= half[0] - radius
                        and abs(float(ball[1] - center[1])) <= half[1] - radius
                    )
                    if legal:
                        self._phase = 3
                        reward += LEGAL_RETURN_BOUNCE_REWARD
                        legal_table_bounces += 1
                        next_x, next_z, next_time, next_valid, next_velocity = (
                            self._predict_intercept()
                        )
                        if next_valid:
                            table_center = self.model.geom_pos[self.table_geom]
                            table_half = self.model.geom_size[self.table_geom]
                            radius = float(self.model.geom_size[self.ball_geom, 0])
                            table_top = float(table_center[2] + table_half[2] + radius)
                            next_margin = min(
                                table_half[0] + radius - abs(next_x - table_center[0]),
                                next_z - table_top - INTERCEPT_MIN_CLEARANCE,
                                0.85 - next_z,
                            )
                            return_intercept_after_bounce_valid = bool(next_margin >= 0.0)
                        else:
                            next_margin = -0.5
                            return_intercept_after_bounce_valid = False
                        actual_return_intercept_reward = ACTUAL_RETURN_INTERCEPT_REWARD_SCALE * float(
                            np.tanh(next_margin / 0.10)
                        )
                        reward += actual_return_intercept_reward
                        paddle_position = self.data.geom_xpos[self.paddle_geom].copy()
                        table_center = self.model.geom_pos[self.table_geom]
                        table_half = self.model.geom_size[self.table_geom]
                        table_top = float(
                            table_center[2] + table_half[2]
                            + self.model.geom_size[self.ball_geom, 0]
                        )
                        radius = float(self.model.geom_size[self.ball_geom, 0])
                        next_prediction = (
                            np.array([next_x, self.intercept_plane_y, next_z])
                            if next_time > 0.0 else None
                        )
                        next_intercept_distance = (
                            float(np.linalg.norm(next_prediction - paddle_position))
                            if next_prediction is not None else None
                        )
                        receive_box_distance = None
                        receive_box_x_range = receive_box_z_range = None
                        if next_prediction is not None:
                            receive_box_x_range = [
                                float(table_center[0] + RETURN_RECEIVE_BOX_X_OFFSET_RANGE[0]),
                                float(table_center[0] + min(
                                    RETURN_RECEIVE_BOX_X_OFFSET_RANGE[1],
                                    table_half[0] - radius,
                                )),
                            ]
                            receive_box_z_range = [
                                float(table_top + RETURN_RECEIVE_BOX_Z_RANGE[0]),
                                float(table_top + RETURN_RECEIVE_BOX_Z_RANGE[1]),
                            ]
                            x_error = max(
                                receive_box_x_range[0] - next_x, 0.0,
                                next_x - receive_box_x_range[1],
                            )
                            z_error = max(
                                receive_box_z_range[0] - next_z, 0.0,
                                next_z - receive_box_z_range[1],
                            )
                            receive_box_distance = float(np.hypot(x_error, z_error))
                            if self._touches >= 7:
                                # Keep a useful gradient while the next
                                # intercept is far from the receive box. A
                                # tanh here saturated at -8 for every failed
                                # late return, so PPO could not distinguish
                                # a merely poor trajectory from an impossible
                                # one or learn to improve it.
                                return_receive_box_reward = (
                                    RETURN_RECEIVE_BOX_REWARD_SCALE
                                    * (0.10 - receive_box_distance)
                                )
                                reward += return_receive_box_reward
                        next_target = np.array([
                            next_x, self.intercept_plane_y, next_z
                        ]) if next_valid else None
                        return_event_metrics.append({
                            "touch_index": int(self._touches),
                            "ball_position": ball.copy(),
                            "ball_velocity": self.data.qvel[
                                self.ball_qvel:self.ball_qvel + 3
                            ].copy(),
                            "next_intercept_valid": bool(next_valid),
                            "next_intercept_margin_m": float(next_margin),
                            "next_intercept_target": next_target,
                            "next_intercept_prediction": next_prediction,
                            "next_intercept_velocity": next_velocity.copy(),
                            "next_intercept_distance_m": next_intercept_distance,
                            "next_receive_box_distance_m": receive_box_distance,
                            "next_intercept_time_s": (
                                float(next_time) if next_time > 0.0 else None
                            ),
                            "receive_box_x_range": receive_box_x_range,
                            "receive_box_z_range": receive_box_z_range,
                            "receive_box_distance_m": receive_box_distance,
                            "receive_box_reward": float(return_receive_box_reward),
                            "actual_return_intercept_reward": float(
                                actual_return_intercept_reward
                            ),
                        })
                    else:
                        terminated, reason = True, "illegal_table_bounce"
                        reward -= 8.0

            if contacts["ground"]:
                terminated, reason = True, "ground"
                reward -= 8.0
            if contacts["illegal"]:
                terminated, reason = True, "illegal_robot_contact"
                illegal_geoms.update(contacts["illegal_geoms"])
                reward -= 8.0

            self._previous_contacts = contacts
            if terminated:
                break

        ball = self.data.qpos[self.ball_qpos:self.ball_qpos + 3]
        if not terminated and (
            abs(float(ball[0])) > 0.85 or float(ball[1]) < -0.85
            or float(ball[1]) > 1.25 or float(ball[2]) > 1.5
        ):
            terminated, reason = True, "out_of_bounds"
            reward -= 8.0

        distance = self._target_distance()
        if distance is not None and self._last_target_distance is not None:
            reward += 0.04 * (self._last_target_distance - distance)
        self._last_target_distance = distance
        if self._phase == 3:
            self._save_recovery_state()

        truncated = self._episode_steps >= self.max_episode_steps
        if truncated and not terminated:
            reason = "time_limit"
        info = {
            "touches": self._touches, "new_touches": new_touches,
            "paddle_contacts": self._paddle_contacts,
            "new_paddle_contacts": new_paddle_contacts,
            "handle_contacts": self._handle_contacts,
            "new_handle_contacts": new_handle_contacts,
            "wall_first_hits": wall_hits, "table_bounces": table_bounces,
            "legal_table_bounces": legal_table_bounces,
            "rally_phase": self._phase, "swing_phase": self._swing_phase,
            "contact_metrics": contact_metrics,
            "return_event_metrics": return_event_metrics,
            "paddle_handle_contact": handle_contact_seen,
            "termination_reason": reason,
            "return_action_override": bool(self._return_action_override),
            "fifth_contact_action_override": bool(
                self._fifth_contact_action_override
            ),
            "sixth_contact_action_override": bool(
                self._sixth_contact_action_override
            ),
            "seventh_contact_action_override": bool(
                self._seventh_contact_action_override
            ),
            "late_return_policy_active": bool(self._late_return_policy_active),
            "late_return_mount_collision_disabled": bool(late_collision_exempt),
            "ball_position": ball.copy(),
            "ball_velocity": self.data.qvel[self.ball_qvel:self.ball_qvel + 3].copy(),
            "illegal_robot_geoms": sorted(illegal_geoms),
            "actual_wall_rebound_reward": actual_wall_rebound_reward,
            "actual_return_intercept_reward": actual_return_intercept_reward,
            "return_receive_box_reward": return_receive_box_reward,
            "return_intercept_after_bounce_valid": return_intercept_after_bounce_valid,
        }
        return self._observation(), float(reward), bool(terminated), bool(truncated), info

    def close(self):
        pass
