# PingPongPing

A standalone MuJoCo ping-pong simulation with the SO-ARM100 robot, paddle, ball, table, and wall. It includes the model geometry and physical contact settings. This project contains no PPO or reinforcement-learning code.

## Requirements

Python 3. Install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

On macOS, launch the passive MuJoCo viewer with:

```bash
mjpython main.py
```

On Linux or Windows, use:

```bash
python main.py
```

The arm starts in its ready pose and the ball launches toward the paddle. The scene physics, including gravity, table and wall collisions, ball mass, robot joints, actuators, and paddle contact, are configured in `mujoco_menagerie/trs_so_arm100/pingpong_scene.xml` and `so_arm100.xml`. The demo runs at 10% speed and prints each distinct ball contact.

The SO-ARM100 model files are distributed under the included `mujoco_menagerie/LICENSE`.
