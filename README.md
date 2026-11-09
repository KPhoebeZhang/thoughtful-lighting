# Thoughtful Lighting

A research project on a "thoughtful lamp": a single smart lamp driven by a small language model (SLM).
The user rates each lighting decision with a thumbs-up or thumbs-down and can optionally give a correction.
That feedback is collected and used to fine-tune the SLM over time, so the lamp adapts to one household's preferences.
Training runs on Virginia Tech's ARC cluster (Slurm + GPUs).
Code is edited on Windows and Mac machines, synced through this GitHub repo, and cloned onto ARC (Linux).

## Repo layout

- `src/` – project code
- `scripts/` – standalone scripts (e.g. `hello_gpu.py`)
- `slurm/` – Slurm job scripts (`*.sbatch`)
- `configs/` – experiment and model configs
- `docs/` – notes and results

## Phase 0 checklist

- [ ] Clone this repo onto ARC
- [ ] Create the conda env at `~/envs/falcon-l40s-slm` (`module load Miniforge3`, then install PyTorch with CUDA + `transformers`)
- [ ] Create the log folder: `mkdir -p /projects/llmsforpercom/phoebez/logs`
- [ ] Create the HF cache folder: `mkdir -p /projects/llmsforpercom/phoebez/hf_cache`
- [ ] Pick a chat model under `/common/data/models/` and set `MODEL_PATH` in `slurm/hello_gpu.sbatch`
- [ ] From the repo root, submit: `sbatch slurm/hello_gpu.sbatch`
- [ ] Check `/projects/llmsforpercom/phoebez/logs/hello_<jobid>.log`:
  - [ ] `nvidia-smi` shows an L40S
  - [ ] `torch.cuda.is_available()` is `True`
  - [ ] Note whether the compute node can reach huggingface.co and github.com
  - [ ] The model printed a sensible reply
- [ ] Record the results (torch/CUDA versions, model used, internet access) in `docs/`

## Phase 1 checklist

- [ ] `src/state_model.py`: define states, settings, sensors, snapshot/action schemas, validation, and weighted random sampling

## Phase 2 checklist

- [ ] `src/lamp.py`: SimulatedLamp, parse_action_text, handle_command, DummyBrain, --demo
- [ ] `tests/test_lamp.py`: unit tests for lamp simulation
