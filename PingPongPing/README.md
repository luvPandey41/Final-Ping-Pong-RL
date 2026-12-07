# PingPongPing

A small MuJoCo project for training a robot to sustain ping-pong rallies.

The XML model is the source of truth for robot, paddle, ball, table, wall,
and contacts. A small PyTorch PPO actor-critic chooses swing distance, loft, and stroke
duration. A Jacobian-based controller moves behind the predicted impact, then
drives through it with a nonzero target velocity. Rally reward uses measured
outgoing ball velocity plus actual wall-first, legal table, and follow-up paddle events.

## Setup

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

## Train

~~~bash
.venv/bin/python train.py --steps 2000000
~~~

Each --steps value is an additional training budget. Matching environment versions resume normally; an older checkpoint with the same observation/action sizes warm-starts its weights with a new optimizer and step counter, preserving the original as models/policy.pre_env_vX.pt. Use --fresh only when you intentionally want to discard the saved policy weights.
The opening ball starts just outside the handle's path, and the policy chooses stroke distance, lift, duration, and lateral aim. The paddle/ball contact is less damped than before so the trained swing can return the incoming ball with enough speed; the rest of the scene physics are unchanged. The strike now drives farther through impact and the controller plans low return crossings close to table height. Version 18 adds a wrist-roll correction only during the opening shot to make the realized paddle normal closer to the requested loft; later return positioning keeps the existing IK unchanged. Version 19 adds a return-specific tracking mode: after the legal bounce, the controller continuously targets the predicted crossing directly and allows faster joint repositioning, so the policy’s learned wind-up arc cannot pull the paddle away from the intercept. Version 20 gives return tracking priority over paddle-face orientation, preventing the orientation solver from steering the arm away from a reachable crossing. Version 21 begins this direct tracking immediately after the opening hit and uses a more damped IK solve near joint limits, giving the arm more time to get into range without chasing the learned swing path. Version 22 adds a short final drive through the predicted contact to preserve paddle speed after the tracking phase. Version 23 allows modest paddle-face alignment during that final return stroke to improve the outgoing shot while preserving position-first tracking on approach. Version 24 raises that final-stroke alignment gain to 0.80 so the paddle face follows the requested launch direction more closely. Version 25 adds a contact-gated swing-speed reward based on paddle velocity projected onto the planned drive direction; it gives a stronger learning signal for accelerating through the ball and is reported in the contact metrics. Version 26 strengthens that signal and adds a separate contact-gated reward for upward paddle speed, so training explicitly values a fast rising strike as well as a forward drive. Version 27 restricts those bonuses to valid follow-up contacts during the strike phase; opening contacts and incidental paddle touches cannot collect swing-speed reward. Version 28 gives the return stroke a longer acceleration window and allows a larger joint setpoint step during the final strike, while leaving the MuJoCo actuator and ball physics unchanged. Version 29 restores the original strike timing and adds a bounded, locally calibrated wrist-roll correction during return tracking to align the paddle face with the requested launch direction. Version 30 trains actor updates only from post-opening rally phases, so later-shot rewards cannot directly change the learned opening behavior; critic training still uses all phases. Version 31 also anchors the opening actor outputs to the preserved policy during optimization, limiting drift from shared actor and critic layers. Version 32 corrects the wall-first reach flag so a shot only counts when it reaches the wall before the table, and assigns a higher return lift range. Version 34 provides a return-only lateral aim range to compensate for the observed rightward return bias. Version 35 uses a validated fixed action during phase 3 and a 5 m/s forward target; the opening shot still uses the policy and its original aim/lift ranges. PPO actor updates skip phase 3 because the environment overrides that action, while value learning still sees every phase. Version 36 allows opening-actor updates under a teacher anchor and introduces only 0.05 serve variation after reliable three-touch rallies. A shaped contact reward estimates wall clearance, landing legality, and wall-hit height so returns that are too low receive less credit. Settled paddle contacts also earn separate upward-speed and forward-speed rewards against fixed targets (1.5 m/s up and 4.2 m/s toward the wall), and the preferred wall-hit height is 0.38 m. A follow-up hit is worth less on its own than a wall-first shot plus a legal return bounce, so PPO is rewarded for continuing the rally instead of collecting isolated contacts. When an older checkpoint has matching observation/action sizes, training warm-starts its actor and critic weights but resets the optimizer and step counter for the updated environment; it preserves the old file as a versioned backup. Training reports handle contacts, actual wall hits, legal table bounces, and settled contact speeds. `evaluate.py --trace-episodes 3 --csv results.csv` prints event timelines and saves sampled ball/paddle trajectories for each episode. `view_policy.py` prints paddle and handle contacts (including the opening hit), wall hits, and table bounces. Once at least three valid return cycles
are reached in 70% of the latest 50 regular episodes, small launch variation
is introduced. Saved late-rally states are sampled to practice follow-up hits.

## Evaluate

~~~bash
.venv/bin/python evaluate.py --episodes 100 --seconds 60 --csv results.csv
.venv/bin/python evaluate.py --episodes 100 --seconds 60 --shot-variation 0.25
.venv/bin/python evaluate.py --episodes 100 --trace-episodes 0 --compare-checkpoint models/baseline.pt
~~~

The evaluator reports success rates at each rally stage, episode failure diagnoses,
intercept validity and closest paddle-to-intercept distance by phase, action values
and saturation, and contact quality separately for the opening and later hits.
Traced episodes include a short ball/paddle/intercept timeline; `--trace-seconds`
and `--sample-period` control its length and detail. CSV output contains the failure
stage, diagnosis, contact records, event timeline, and sampled trajectory. Use
`--compare-checkpoint` to evaluate a baseline on the same episode seeds and get
paired changes in mean touches and the rates reaching 1, 3, and 5 touches.

## Watch

On macOS, launch the viewer with:

~~~bash
.venv/bin/mjpython view_policy.py --checkpoint models/policy.pt
~~~


Version 37 adds a longer 0.24 m through-contact drive only on the second follow-up return. In fixed-seed evaluation it raised that shot's mean predicted wall height from 0.369 m to 0.454 m, preserved three follow-up contacts in all 100 episodes, and left the subsequent Wrist_Pitch away from its hard stop. `evaluate.py` also records per-contact joint angles, actuator tracking error, joint-limit margins, and near-limit joints in its events, trajectories, and CSV output. The first return remains unchanged because larger lift and aim changes caused an extra table bounce or lost the next contact.

Version 42 keeps the fixed action for the first follow-up and uses a lower-loft fixed action on the second follow-up. Across the same 100 seeds, this raised the second shot's forward speed from 1.69 to 2.49 m/s while keeping its predicted wall height at 0.453 m; it preserved all 100 three-return episodes. The third return remains policy-controlled through its separate residual actor, with the original actor, shared trunk, and action noise frozen. That late hit receives a smooth forward-speed reward. A 500k-step v42 fine-tune produced one four-return episode during training but still evaluated at exactly three returns on all 100 fixed seeds. The better experimental checkpoint is `models/policy.final_return_v41.pt`: under v42 it averaged a stronger final outgoing shot ([0.60, 0.87, 1.57] m/s) than the v42-trained checkpoint ([-0.18, 0.83, 0.72] m/s), but neither reached the wall reliably. Keep `models/policy.rally3_baseline.pt` as the known-good three-return policy. `view_policy.py` accepts the new residual-actor checkpoints and older checkpoints with the same observation layout.

Version 43 gives the late-return actor control of its final strike window (0.12–0.30 s) and reports conditional touch-to-next-touch rates. Version 44 narrows the late shot's lift target and strengthens its forward-speed reward, but its 200k-step checkpoint did not improve the late shot. Version 45 corrects the late-only stroke path so it starts behind the predicted intercept and moves through it; earlier validated returns keep their prior controller. After 200k targeted steps, `models/policy.final_return_v45.pt` preserved all three follow-up touches on the same 100 evaluation seeds and raised the fourth contact's mean forward velocity from 1.01 to 1.34 m/s versus v41. The fourth shot still had 0% predicted wall reach and no fourth return, so v45 remains experimental; `models/policy.final_return_v41.pt` remains the current comparison candidate. The evaluator now prints how many episodes reach each touch and the conditional rate of making the next one, plus paired reach-rate changes through touch 5.

Version 50 addresses a MuJoCo scene collision that was blocking the late stroke: the arm's `Base` and `Rotation_Pitch` housings overlap the table footprint and can constrain the Rotation joint or block the returning ball. Their collision masks are disabled only after two follow-up contacts and restored on reset; ball, paddle, table, and articulated-arm contacts are unchanged. The evaluator reports how many steps used this late-rally exemption, joint velocities, and mean paddle velocity by touch. A 200k-step fine-tune is saved as `models/policy.final_return_v50.pt`. On the same 100 seeds, v50 preserved the first three follow-up returns; its fourth paddle contact had mean wallward paddle velocity 0.73 m/s and outgoing wallward ball speed 2.21 m/s, with 100% predicted wall reach. It did not make a fifth paddle contact, and the paired v41 evaluation also averaged three follow-up touches, so v50 has not yet improved rally length. Keep v41 as the stable comparison and v50 experimental. The next bottleneck is getting the wall/table-bounced ball back into the paddle's reachable strike zone before it makes repeated shallow table bounces.


Late-rally outgoing lift targets now span 1.2–2.8 m/s (centered at 2.0 m/s) to encourage stronger return arcs. Training progress summaries are buffered and printed when each 100-episode threshold is reached.





Version 54 adds a larger reward for each paddle contact from the fourth follow-up onward, when the learned late-return action is active. This gives PPO a direct continuation signal for sustaining the rally past the current three-return plateau.


Version 59 removes touch-index reward tiers and the fixed right-side landing target. Every paddle contact now receives the same continuation reward and the same smooth viability score for wall-first clearance, wall-face margin, and legal table landing margin. Training and evaluation still break metrics down by contact index for diagnosis, while also reporting a pooled follow-up summary.

Version 60 strengthens the same wall-height objective for every contact. It rewards a useful, safely reachable wall crossing even when the table landing is marginal, while wall-first clearance and safe landing margins remain separate shared terms.

Version 61 preserves the follow-up count in saved late-rally recovery states. Recovery training therefore uses the intended rally depth and controller mode while keeping the reward shared across contacts.

Version 62 delays contact reward measurements until 60 ms after paddle contact so they reflect the ball velocity after the paddle's continuing impulse settles.

Version 63 adds shared rewards from realized rally events: rebound speed at the wall and a reachable next intercept after a legal table bounce. This scores the actual bounce sequence instead of relying only on the paddle-contact prediction.

Version 64 keeps the validated late-return action range and changes the shared wall-height reward from a narrow peak at one height to a smooth reward that increases toward a minimum useful crossing height, then saturates. `evaluate.py` also reports projected wall height for face crossings even when the ball reaches the table first. A 200k-step reward-only fine-tune and a 200k-step strongly anchored fine-tune each averaged three follow-up touches on 100 fixed seeds, versus four for `models/policy.pt`; neither candidate is promoted. A separate lift-range increase also reduced the baseline to three touches and was reverted. Keep `models/policy.pt` as the best checkpoint. The fifth shot projects to about -0.013 m at the wall, with a -0.018 s wall-first margin, so it still needs more vertical clearance to reach the wall before the table.


Version 65 adds full impact diagnostics (incoming ball and paddle positions/velocities, joint state, planned intercept error, outgoing velocity, predicted wall crossing and landing) and reports the next intercept validity, distance, and time by rally depth. The trainer can oversample saved recovery states before the fifth paddle hit and update the residual actor only at that exact depth, anchoring earlier behavior to the warm-start policy. The corrected 300k-step focused run still averaged three follow-up touches on 100 fixed seeds, compared with four for `models/policy.pt`; it did not produce a fifth return and is not promoted. The best checkpoint remains `models/policy.pt`.


Version 66 added a fixed fifth-paddle-contact action, selected on 20 fixed seeds and validated on 100. Version 67 preserves that behavior and adds a swept sixth-contact action. The original late lateral range produced no wall returns across 20 seeds; widening the sixth-contact aim range and using normalized action `[1, 1, 1, -1]` reached six follow-up touches (seven paddle hits) in all 100 fixed-seed evaluation episodes. The seventh paddle contact is too low for the controller to plan a strike, and every episode ends before an eighth paddle hit. `models/policy.v67.seventh-touch.pt` is the new checkpoint; `models/policy.v66.five-touch.pt` and the original v57 checkpoint remain preserved.


Version 78 adds a separately trainable receiver head after eight follow-up hits, a continuous late-return distance reward, and a small sideways drive so the eighth-hit aim changes the actual paddle path. A focused 500k-step fine-tune trained that head from depth-7 recovery states. Sweeping the eighth-hit stroke found a more playable return with a 4.5 m/s lift target, 0.30 m follow-through, and 0.60 lateral stroke gain. With those settings, `models/policy.v79.ninth-hit-receiver.pt` reached nine paddle hits in all 100 fixed-seed episodes (mean follow-up touches 8); it did not reach a tenth hit. The ninth hit's outgoing mean velocity was approximately `[-2.61, 3.26, -0.83]` m/s and was not wall-reachable, so the rally still ends immediately afterward. Keep `models/policy.v67.seventh-touch.pt` as the preserved stable comparison and treat v79 as an experimental progress checkpoint. The current next task is to make the ninth-hit stroke climb and return to the wall without losing the reliable eighth-to-ninth contact.

Version 85 experiments with predicting the late return during the wall/table phase and prepositioning for it. The predictor uses the measured table rebound for depth-7 returns. The trainer also now updates the residual actor selected by the configured touch count; previously, training at touch count 6 froze the `deep_actor` that actually controls that shot. A 500k-step corrected run is saved as `models/policy.v83.eighth-return-trained.pt`. On 50 fixed seeds it matched the v81 baseline exactly: seven follow-up touches on every episode, with no eighth follow-up. The final contact's predicted receive point averaged x=-0.265 m, about 0.47 m outside the configured receive box. Do not promote v83; keep it as an experiment. The next issue is to make the eighth-hit return land in the arm's reachable zone or increase lateral reach without changing the earlier successful contacts.

Version 86 applies a locally measured Wrist_Pitch correction only from the eighth follow-up contact onward, keeping the earlier seven-contact motion unchanged. On 12 fixed seeds with `models/policy.v79.ninth-hit-receiver.pt`, all episodes retained eight paddle hits and a wall-first legal return. The next predicted receive x moved from about -0.265 m to -0.182 m. This is a useful shift, but the receive point remains outside the arm's reachable zone and no ninth follow-up was achieved; continue tuning the late receiver before treating this as a rally-length improvement.

Version 87 extends the late wrist range and uses 2.5x actuator force from the eighth contact onward. A 50-seed evaluation retained eight paddle hits, wall-first returns, and legal table bounces in every episode, with no handle contacts. On the first 12 matched seeds, the next receive prediction moved from x=-0.182 m, z=0.062 m to x=-0.146 m, z=0.096 m, and the arm-to-ball distance fell from 0.453 m to 0.388 m. A 3x force scale caused out-of-bounds endings; 2.75x made the next intercept invalid, so neither is used. The 500k-step checkpoint `models/policy.v87.eighth-receiver-tuned.pt` did not improve the paired 50-seed result over v79 and is not promoted. Keep `models/policy.v79.ninth-hit-receiver.pt` as the policy; version 87 improves the controller geometry but still does not produce a ninth follow-up. Evaluation: `results/v86_eighth_receive_final_50.csv`; policy comparison: `results/v87_tuned_vs_v79_50.csv`.
