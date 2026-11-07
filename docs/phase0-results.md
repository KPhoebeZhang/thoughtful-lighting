# Phase 0 Results

## Environment

| Item | Value |
|------|-------|
| Cluster | Virginia Tech ARC |
| Conda env | `~/envs/falcon-l40s-slm` (Miniforge3, Python 3.12) |
| GPU partition | `l40s_normal_q` (NVIDIA L40S) |
| torch | 2.15.0+cu132 |
| transformers | 5.22.1 |
| peft | 0.21.2 |
| trl | 1.17.1 |
| datasets | 5.1.0 |
| accelerate | 1.15.0 |

## Model

`/common/data/models/meta--Llama-3.2-3B-Instruct` loaded on an L40S and returned a sensible lighting reply in an interactive session.

## Internet access from compute node

Both checks performed with `curl -sI`:

| Host | Result |
|------|--------|
| huggingface.co | HTTP/2 200 |
| github.com | HTTP/2 200 |

Internet is reachable from compute nodes.

## Batch job status

`slurm/hello_gpu.sbatch` was **not** run end-to-end via `sbatch`. The queue wait estimate was approximately 2 days, so the smoke test was done interactively instead (see command below). To run as a batch job later, add email notifications to the sbatch header:

```
#SBATCH --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
```

## Interactive session command

```bash
interact -A llmsforpercom -t 1:00:00 -p l40s_normal_q -n 1 --gres=gpu:1 --mem=16G
```

## Warnings observed (non-fatal)

- `torch_dtype` is deprecated in `AutoModelForCausalLM.from_pretrained`; use `dtype` instead. Fixed in `scripts/hello_gpu.py`.
- Tokenizer warning: `clean_up_tokenization_spaces` not set explicitly; harmless.
