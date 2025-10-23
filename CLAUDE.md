# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

PipelineRL is a scalable asynchronous reinforcement learning framework for training LLM agents with in-flight weight updates. The system maximizes GPU utilization while keeping data on-policy by continuously updating inference server weights without halting sampling.

## Common Commands

### Environment Setup
```bash
# Create virtual environment using uv
uv venv --python 3.11 --seed
source .venv/bin/activate

# Install torch first (required for flash-attn build)
uv pip install torch==2.6.0

# Install remaining dependencies
uv pip install -e . --no-build-isolation
```

**Note**: Building `flash-attn` requires CUDA toolkit and may take several minutes to compile.

### Running Experiments
```bash
# Activate environment
source .venv/bin/activate

# Basic run with 8 GPUs
python -m pipelinerl.launch output_dir=results/base1

# Run with 4 GPUs
python -m pipelinerl.launch --config-name base_4gpu output_dir=results/base1

# Use Redis instead of filesystem for data streaming
python -m pipelinerl.launch streams=redis output_dir=results/base1

# Run specific domain (e.g., guessing, math, counting)
python -m pipelinerl.launch config_name=guessing output_dir=results/guessing
```

### Configuration
- All configs are in `conf/` directory using Hydra
- Main config: [conf/base.yaml](conf/base.yaml)
- Domain configs: [conf/math.yaml](conf/math.yaml), [conf/guessing.yaml](conf/guessing.yaml), [conf/chartqa.yaml](conf/chartqa.yaml), etc.
- Override parameters: `python -m pipelinerl.launch key=value`

## Architecture

PipelineRL implements an asynchronous RL pipeline with 6 core components:

### 1. Orchestrator ([pipelinerl/launch.py](pipelinerl/launch.py))
- **Main entrypoint**: `python -m pipelinerl.launch`
- Parses Hydra config and initializes the training pipeline
- Builds **WorldMap** ([pipelinerl/world.py](pipelinerl/world.py)) for multi-node job placement:
  - Reads `WORLD_SIZE`, `RANK`, `MASTER_ADDR` environment variables
  - Allocates GPUs to actor, preprocessor, and trainer pools based on `cfg.world.*_fraction`
- Launches subprocesses for all components via `launch_jobs()`

### 2. Inference Servers
Two types of vLLM-based servers:
- **Actor LLMs**: Generate policy rollouts via custom vLLM workers
  - Entry: [pipelinerl/entrypoints/run_vllm0.py](pipelinerl/entrypoints/run_vllm0.py) or [pipelinerl/entrypoints/run_vllm1.py](pipelinerl/entrypoints/run_vllm1.py)
  - Custom worker classes in [pipelinerl/vllm0.py](pipelinerl/vllm0.py) and [pipelinerl/vllm1.py](pipelinerl/vllm1.py)
  - Extends vLLM `Worker` to support:
    - `init_actor_update_group()`: NCCL process-group setup for weight broadcasting
    - `receive_weight_update()`: Pause inference, receive new weights via NCCL, reload model
  - Exposes `POST /v1/chat/completion` and `POST /receive_weight_update`
- **Reference LLMs**: Compute reference log-probs for KL penalties (standard vLLM server)

### 3. Actor Processes ([pipelinerl/actor.py](pipelinerl/actor.py))
- Entry: [pipelinerl/entrypoints/run_actor.py](pipelinerl/entrypoints/run_actor.py)
- **Initialization**:
  - Load train/test datasets via domain-specific `load_problems` functions
  - Wait for inference servers and verifier to be ready
  - Initialize `TrainerState` and wait for first model version
- **Rollout Scheduling** (`ActorLoop` + `rollout_maker_entrypoint`):
  - Spawns multiple worker processes with uvloop-based asyncio
  - Each worker calls domain-specific `generate_rollout` function (e.g., `generate_math_rollout`)
  - Workers pull problems from `problem_queue`, generate `cfg.attempts` concurrent rollouts per GRPO group
  - Returns `RolloutResult` objects (training texts, log-probs, rewards, latencies) via `result_queue`
- **Data Collection & Stats**:
  - Main loop writes samples to `actor` stream (filesystem or Redis)
  - Aggregates metrics (rewards, token counts, success rates) via `SlidingWindowAggregator`
  - Publishes to `stats` stream and WANDB
- **Backpressure**: Controlled by `cfg.finetune.max_lag` and `cfg.finetune.weight_update_interval` for on-policy freshness

### 4. Preprocessor ([pipelinerl/preprocess.py](pipelinerl/preprocess.py))
- Entry: [pipelinerl/entrypoints/run_preprocess.py](pipelinerl/entrypoints/run_preprocess.py)
- Reads raw actor traces from input stream (`actor`)
- Uses `ProcessPoolExecutor` to:
  - Tokenize and preprocess sequences
  - Optionally attach reference log-probs from reference LLMs
- Writes processed micro-batches to `training_data` stream

### 5. Trainer ([pipelinerl/finetune_loop.py](pipelinerl/finetune_loop.py))
- Entry: [pipelinerl/entrypoints/run_finetune.py](pipelinerl/entrypoints/run_finetune.py)
- **Data Loading**:
  - Background threads read from preprocessed stream and collate into PyTorch tensors
  - Supports fixed or dynamic batch sizing
- **Training Loop**:
  - Pulls batch → computes policy gradient via `rl_step()` ([pipelinerl/finetune/rl/utils.py](pipelinerl/finetune/rl/utils.py))
  - Supports REINFORCE, PPO, and actor-critic algorithms
  - Optional KL penalty against reference model
  - `optimizer.step()` → `lr_scheduler.step()`
- **Weight Broadcasting**:
  - On rank 0: `WeightUpdateManager.send_weight_update()` gathers parameters
  - Sends `WeightUpdateRequest` to Actor LLMs via HTTP
  - Broadcasts tensors via NCCL to all actor inference workers
  - Writes `WeightUpdateSuccess` to update stream
- **Accelerators**: Supports DeepSpeed, FSDP, or vanilla Accelerate
  - DeepSpeed configs: [conf/deepspeed/](conf/deepspeed/)
  - Accelerate configs: [conf/accelerate/](conf/accelerate/)

### 6. Verifier (Optional)
- Entry: [pipelinerl/entrypoints/run_environment.py](pipelinerl/entrypoints/run_environment.py)
- FastAPI server for checking outputs (e.g., math problem verification)
- Endpoints: `POST /` (verify), `GET /health` (readiness)

### Streams & Communication

**Streams Backend** ([pipelinerl/streams.py](pipelinerl/streams.py)):
- Two backends: filesystem (default) or Redis
- `SingleStreamSpec`: single stream (e.g., `actor`, `stats`)
- `StreamRangeSpec`: partitioned stream (e.g., `training_data`)
- JSON-line protocol for inter-process messaging

**Key Streams**:
- `problem_queue` (multiprocessing.Queue): raw problems for rollout workers
- `result_queue` (multiprocessing.Queue): completed `RolloutResult` objects
- `actor` stream: raw rollout samples (Actor → Preprocessor)
- `training_data` stream: processed training batches (Preprocessor → Trainer)
- `stats` stream: aggregated metrics (Actor → WANDB/monitoring)
- `actor_test`, `stats_test`: streams for evaluation loops

## Adding New Domains

To train an agent on a new task, implement two functions:

1. **`load_problems(dataset_names: list[str]) -> list[dict]`**
   - Returns list of problems with `answer` and `dataset` keys
   - Example: [pipelinerl/domains/guessing/guessing.py](pipelinerl/domains/guessing/guessing.py)

2. **`async generate_rollout(cfg, llm, problem, session) -> RolloutResult`**
   - Takes a problem and generates agent trajectory
   - Returns `RolloutResult` with:
     - `training_texts`: list of `TrainingText` (token IDs, log-probs, rewards)
     - `metrics`: `BaseMetrics` (reward, success, etc.)
     - `latency`: rollout duration in seconds
     - `dataset_name`: for grouping metrics
   - Example: [pipelinerl/domains/math/rollouts.py](pipelinerl/domains/math/rollouts.py)

3. **Create Hydra config** pointing to your functions:
   ```yaml
   defaults:
     - base
     - _self_

   actor:
     rollout_policy: your_module.generate_your_rollout
   dataset_loader: your_module.load_problems
   train_dataset_names: [train]
   test_dataset_names: [test]
   ```

See [pipelinerl/domains/](pipelinerl/domains/) for examples: `math`, `guessing`, `counting`, `chartqa`.

## Key Configuration Parameters

**Model & Training** ([conf/finetune/base.yaml](conf/finetune/base.yaml)):
- `model_path`: HuggingFace model ID (e.g., `Qwen/Qwen2.5-7B`)
- `learning_rate`: default `1e-6`
- `train_batch_size`: per-device batch size
- `gradient_accumulation_passes`: accumulation steps (default 1024)
- `seq_length`: max sequence length (default 12000)
- `max_train_steps`: total training steps

**RL Algorithm** ([conf/finetune/base.yaml](conf/finetune/base.yaml)):
- `rl.policy_loss`: `reinforce`, `ppo`, or use `actor_critic` config
- `rl.kl_coef`: KL penalty coefficient (requires preprocessor)
- `rl.use_advantages`: whether to use advantage estimation
- `attempts`: number of rollouts per problem for GRPO

**Resource Allocation** ([conf/base.yaml](conf/base.yaml)):
- `world.actor_fraction`: GPUs for actor LLMs
- `world.preprocessor_fraction`: GPUs for reference LLMs (0 if no KL)
- `world.finetune_fraction`: GPUs for training
- `vllm_config.vllm_kwargs.tensor-parallel-size`: TP for vLLM
- `vllm_config.vllm_kwargs.pipeline-parallel-size`: PP for vLLM

**Evaluation**:
- `eval_every_n_versions`: how often to run test loop (default 78000, very infrequent)
- Test metrics written to `stats_test` stream

## Important Implementation Details

### vLLM Extensions
- Custom vLLM workers support weight updates without restarting servers
- Two implementations: `vllm0.py` (for vLLM v0.x) and `vllm1.py` (for vLLM v1.x)
- Workers use NCCL process groups for efficient weight broadcasting
- Configured via `vllm_config.use_v1` in config

### Multi-Node Setup
- Set `WORLD_SIZE`, `RANK`, `MASTER_ADDR` environment variables
- WorldMap automatically constructs hostnames for each rank
- Jobs are distributed based on GPU fractions in config

### Logging
- Each component writes logs to `{output_dir}/{component_name}_{idx}/`
- Stdout/stderr captured per subprocess
- Aggregated stats go to WANDB (if enabled)

### Checkpointing
- Model checkpoints saved every `save_checkpoint_steps` (default 100)
- Saved to `{output_dir}/finetune/checkpoints/`
- Use `force_restart: true` to ignore existing checkpoints

### DeepSpeed vs FSDP
- **DeepSpeed**: default, set `use_deepspeed: true` and `deepspeed_config: deepspeed_stage3_bf16`
- **FSDP**: set `use_deepspeed: false` and `use_fsdp: true`
- Configs in [conf/accelerate/](conf/accelerate/) and [conf/deepspeed/](conf/deepspeed/)
