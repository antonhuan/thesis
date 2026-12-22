# Thesis: Dual-System VLM + VLA Control on SO-101

A dual-system robot control stack for the SO-101 arm. A vision-language model (Qwen3-VL-8B) turns a high-level instruction such as "put everything on the tray except the banana" into sub-tasks, and a fine-tuned vision-language-action policy (Pi0.5) executes them through [lerobot](https://github.com/huggingface/lerobot) async inference. The VLM also supervises execution: it checks that the arm is grasping the right object, judges each sub-task, and evaluates the finished task.

Policies can also be run in simulation with [LeIsaac](https://github.com/LightwheelAI/leisaac) (Isaac Sim).

## How it works

```text
high-level instruction
      |
      v
VLM: identify objects, then decompose     ->  queue of sub-tasks
      |
      v
VLA: one episode per sub-task
      |   VLM monitor: at the grasp, is this the right object?  STOP ends the episode
      v
VLM: did the sub-task succeed?            ->  retry on failure
      |
      v
VLM: is the whole instruction satisfied?  ->  if not, plan another round for what is left
```

- **Monitor:** freezes the arm when the gripper closes, identifies what it is reaching for from the front and wrist views, and compares that with the sub-task. After a STOP the sub-task is retried once; a second STOP skips it.
- **Final evaluation:** compares the scene before and after the task. The VLM locates the objects and extracts what the instruction requires; code makes the comparison.

## Results

48 preference trials on the real robot, with the same prompts and object layouts in each condition. The **baseline** sends the raw instruction straight to the VLA; in the **human oracle** a person replaces the VLM and types the sub-tasks.

![Task success on preference prompts](lerobot_so101/data/preference_eval_system_trials/fig_pref_category.png)

| Category | Baseline (VLA only) | Full system | Human oracle |
| --- | --- | --- | --- |
| Omission | 0/12 | 11/12 | 10/12 |
| Sequencing | 0/10 | 5/10 | 7/10 |
| Conditional | 2/12 | 8/12 | 12/12 |
| Quantity | 8/14 | 12/14 | 13/14 |
| **Overall** | **10/48 (21%)** | **36/48 (75%)** | **42/48 (88%)** |

Error bars are 95% Wilson intervals. Regenerate the figure with `python plot_pref_category.py`.

## Repository layout

| Path | Description |
| --- | --- |
| `lerobot_so101/` | Real-robot container; `data/` holds all the scripts and is mounted at `/workspace` |
| `leisaac/`, `base_leisaac/` | Dockerized LeIsaac simulation environments |
| `policy_server/` | Dockerized lerobot policy server (SmolVLA, used with LeIsaac) |
| `eval/`, `eval_logs/` | LIBERO benchmark scripts (SmolVLA, X-VLA) and their results |
| `assets/` | Robot and scene assets for simulation |

Main scripts in `lerobot_so101/data/`:

| Script | Purpose |
| --- | --- |
| `vlm_robot_orchestrator.py` | The full VLM + VLA system, driven from the terminal |
| `orchestrator_gui.py` | The full system, driven from a browser |
| `robot_client_loop.py`, `client_loop_gui.py` | VLA only (terminal and browser): type an instruction, run an episode |
| `fast_policy_server.py` | lerobot policy server with faster Pi0.5 loading |
| `vlm.py`, `vlm_core.py` | VLM prompts and decomposition REPL; model loading and generation |
| `vlm_monitor_live.py` | The grasp monitor, plus a REPL for testing it on the robot |

Raw recordings (`runs/`, episode frames, logs) are git-ignored; only code, result summaries and selected figures are tracked.

---

## Setup

You need an SO-101 follower arm (and a leader arm for teleoperation), an overhead Intel RealSense camera (`front`), a USB wrist camera (`wrist`), and an NVIDIA GPU with the NVIDIA Container Toolkit.

1. In `lerobot_so101/docker-compose.yml`, change the `/data/lerobot_outputs` and `/data/hf_cache` mounts to folders on your machine. If your user ID is not 1002, also set the `USER_UID` and `USER_GID` build arguments.
2. Set up [X11 access](#troubleshooting) if you want the Rerun viewer.
3. Build and start the container, then open a shell in it:

```bash
cd lerobot_so101
export HF_TOKEN=...   # for private or gated Hugging Face models
docker compose up -d --build
docker exec -it lerobot-so101 bash
```

All real-robot commands below run inside this container, from `/workspace`. They use these shared flags, so define them once per shell and adjust the ports, camera index and serial number to your hardware:

```bash
CAMERAS="{ wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, front: {type: intelrealsense, serial_number_or_name: 342222071104, width: 640, height: 480, fps: 30}}"

ROBOT=(
    --robot.type=so101_follower
    --robot.port=/dev/ttyACM0
    --robot.id=kumquat_follower
    --robot.cameras="$CAMERAS"
)

TELEOP=(
    --teleop.type=so101_leader
    --teleop.port=/dev/ttyACM1
    --teleop.id=Kumquat_leader
)

POLICY=(
    --task=idle
    --server_address=127.0.0.1:8080
    --policy_type=pi05
    --pretrained_name_or_path=ant0nh/pi05_500_30k
    --policy_device=cuda
    --actions_per_chunk=50
    --chunk_size_threshold=0.95
)
```

The IDs select the arms' calibration files and are case-sensitive. The ports can swap when the arms are reconnected.

---

## Running the robot

### 1. Start the policy server

Keep this running in its own shell:

```bash
python fast_policy_server.py --host=127.0.0.1 --port=8080
```

This is lerobot's `policy_server` with the same flags. It skips Pi0.5's redundant random weight initialisation, cutting model load from about 185 s to 15 s. The upstream version also works: `python -m lerobot.async_inference.policy_server --host=127.0.0.1 --port=8080`.

### 2. Run the full system

In the browser, at <http://localhost:7860>:

```bash
python orchestrator_gui.py "${ROBOT[@]}" "${POLICY[@]}"
```

Or in the terminal:

```bash
python vlm_robot_orchestrator.py "${ROBOT[@]}" "${POLICY[@]}" --save_frames=true
```

In the terminal, type an instruction at the prompt, `q` + Enter to abort a running task, or `quit` to exit. Runs are saved under `runs/`. The browser version saves nothing unless you pass `--no_logging=false`.

> **Warning:** the web page moves the robot. It listens on localhost only; pass `--gui_host=0.0.0.0` only on a trusted network.

Useful options, with their defaults:

| Flag | Default | Effect |
| --- | --- | --- |
| `--vlm_model` | `Qwen/Qwen3-VL-8B-Instruct` | VLM used for planning, monitoring and evaluation |
| `--enable_vlm_monitor` | `true` | Check the object at each grasp |
| `--evaluate_subtasks` | `true` | Judge every sub-task after its episode |
| `--max_retries` | `1` | Extra attempts for a failed sub-task |
| `--max_replans` | `0` | Replans after a sub-task runs out of retries |
| `--max_final_retries` | `1` | Extra rounds when the final evaluation fails |
| `--vlm_eval_num_frames` | `16` | Frames in the sub-task evaluation clip |
| `--episode_duration` | `100` | Episode timeout in seconds, including monitor pauses |

### VLA only

Send instructions directly to the policy, without the VLM:

```bash
python robot_client_loop.py "${ROBOT[@]}" "${POLICY[@]}" --episode_duration=50
```

`client_loop_gui.py` takes the same flags and serves a page at <http://localhost:7861>.

### Rollout with real-time chunking

```bash
lerobot-rollout "${ROBOT[@]}" \
    --strategy.type=base \
    --policy.path=ant0nh/pi05_130 \
    --inference.type=rtc \
    --inference.rtc.execution_horizon=10 \
    --inference.rtc.max_guidance_weight=10.0 \
    --task="pick up the orange" \
    --duration=60
```

> **Note:** Pi models expect `left_wrist_0_rgb` and `base_0_rgb` as the default camera names.

---

## Data collection and training

### Teleoperation

```bash
lerobot-teleoperate "${ROBOT[@]}" "${TELEOP[@]}" --display_data=true
```

### Recording episodes

```bash
lerobot-record "${ROBOT[@]}" "${TELEOP[@]}" \
    --display_data=true \
    --dataset.repo_id=<user>/<dataset> \
    --dataset.num_episodes=50 \
    --dataset.single_task="put the toy on the tray" \
    --dataset.streaming_encoding=true \
    --dataset.encoder_threads=2 \
    --dataset.episode_time_s=20 \
    --dataset.reset_time_s=15
```

### Merging datasets

```bash
lerobot-edit-dataset \
    --new_repo_id <user>/<merged_dataset> \
    --operation.type merge \
    --operation.repo_ids "['<user>/<dataset_a>', '<user>/<dataset_b>']"
```

### Fine-tuning Pi0.5

```bash
lerobot-train \
    --dataset.repo_id=<user>/<dataset> \
    --policy.type=pi05 \
    --output_dir=./outputs/pi05 \
    --job_name=pi05_training \
    --policy.repo_id=<user>/<policy> \
    --policy.pretrained_path=lerobot/pi05_base \
    --policy.compile_model=true \
    --policy.gradient_checkpointing=true \
    --wandb.enable=true \
    --policy.dtype=bfloat16 \
    --policy.freeze_vision_encoder=false \
    --policy.train_expert_only=false \
    --steps=25000 \
    --policy.device=cuda \
    --batch_size=32 \
    --save_freq=25000
```

---

## Evaluation

### Preference evaluation on the robot

These need the policy server running. You label each trial after it finishes, and relaunching with the same results folder resumes where you stopped.

| Condition | Script | Results |
| --- | --- | --- |
| Baseline (VLA only) | `vla_preference_eval_live.py` | `preference_eval_trials/` |
| Full system | `vlm_preference_eval_live.py` | `preference_eval_system_trials/` |
| Human oracle | `vla_preference_oracle_live.py` | `preference_eval_oracle_trials/` |

```bash
python vlm_preference_eval_live.py "${ROBOT[@]}" "${POLICY[@]}" --results_dir=<new_folder>
```

### Testing VLM components offline

These replay saved images and episodes, so they need no robot. Most depend on the git-ignored recordings. Each script's docstring lists its options.

| Script | Tests |
| --- | --- |
| `vlm_decompose_test.py` | Decomposing instructions into sub-tasks |
| `vlm_monitor_test.py` | Detecting that the arm is going for the wrong object |
| `vlm_subtask_eval_test.py` | Judging sub-task success |
| `vlm_final_eval_test.py` | Judging the whole task from the final scene |

```bash
python vlm_final_eval_test.py --initial --orchestrator --sample 200
```

### Analysing the VLA

| Script | Purpose |
| --- | --- |
| `vla_preference_baseline.py` | Where preference instructions land in Pi0.5's embedding space |
| `vla_embedding_comp.py` | Compare the embeddings of two instructions on a live frame |
| `vla_denoise_consistency.py` | Action consistency across noise seeds, as a sign of whether a prompt is recognised |
| `parse_vla_failure_oscillation.py` | Find oscillating episodes in recorded actions |

---

## Simulation (LeIsaac)

Start the simulation container (`leisaac/`) and the SmolVLA policy server (`policy_server/`) with `docker compose up -d --build` in each folder. The commands below run from the LeIsaac checkout inside the simulation container.

### SmolVLA via lerobot policy server

```bash
python scripts/evaluation/policy_inference.py \
    --task=LeIsaac-SO101-PickOrange-v0 \
    --policy_type=lerobot-smolvla \
    --policy_host=localhost \
    --policy_port=8080 \
    --policy_timeout_ms=5000 \
    --policy_language_instruction='Pick up an orange' \
    --policy_checkpoint_path=edge-inference/smolvla-so101-pick-orange \
    --policy_action_horizon=50 \
    --device=cuda \
    --enable_cameras
```

Use `--policy_checkpoint_path=lerobot/smolvla_base` to evaluate the base (non-finetuned) SmolVLA model.

### Openpi

Serve a Pi0.5 checkpoint with openpi:

```bash
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_so101_pick_orange \
  --policy.dir=/app/checkpoints/pi05_pnp_orange/20000
```

Run inference against it from LeIsaac:

```bash
python scripts/evaluation/policy_inference.py \
    --task=LeIsaac-SO101-PickOrange-v0 \
    --policy_type=openpi \
    --policy_host=10.0.0.1 \
    --policy_port=8000 \
    --policy_timeout_ms=5000 \
    --policy_language_instruction='Pick the orange to the plate' \
    --device=cuda \
    --enable_cameras
```

---

## Troubleshooting

**Rerun / X11 auth inside Docker** — grant the container access to the host display:

```bash
XAUTH=/tmp/.docker.xauth
xauth nlist $DISPLAY | sed -e 's/^..../ffff/' | xauth -f $XAUTH nmerge -
chmod 777 $XAUTH
```
