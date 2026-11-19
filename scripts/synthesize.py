#!/usr/bin/env python3
"""CLI driver: synthesize teacher-generated training data for the thoughtful lamp.

Usage:
  Dry run (Mac, no GPU):
    python scripts/synthesize.py --dry-run --n 20 --seed 42 --out data/synthesis.jsonl

  Real run (ARC, GPU required):
    python scripts/synthesize.py --model-path /path/to/Qwen2.5-14B-Instruct \
        --n 500 --seed 42 --out data/synthesis.jsonl
"""

import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from state_model import random_snapshot
from synthesis import (
    _QA_MARKER,
    TRAIN_STYLES,
    HELD_OUT_STYLES,
    STYLES,
    build_records,
)

# ---------------------------------------------------------------------------
# Scripted responses for --dry-run
# ---------------------------------------------------------------------------

_DUMMY_COMMANDS = [
    '{"command": "Please turn on the lamp for reading."}',
    '{"command": "It\'s getting dark outside, light it up."}',
    '{"command": "Set a soft glow for movie night."}',
    '{"command": "Turn off the lamp, heading to bed."}',
    '{"command": "Dim the lights, I\'m trying to relax."}',
    '{"command": "Full brightness please, I\'m cooking."}',
]

# Separate QA fixtures for on- and off-state so dry-run output is not misleading.
# DummyTeacher detects state by checking "  state: off" in the prompt (from _describe_state).
# Answers are intentionally vague so the verifier returns "unchecked" (not "fail").
_DUMMY_QA_ON = json.dumps([
    {"question": "What state is the lamp in?",
     "answer": "The lamp is on."},
    {"question": "What is the brightness setting?",
     "answer": "The brightness is a value in the valid range of 1-100."},
    {"question": "What is the color setting?",
     "answer": "The color is an r, g, b triplet with each channel in 0-255."},
    {"question": "What time of day is it?",
     "answer": "The hour value indicates the time of day on a 0-23 scale."},
    {"question": "Is someone home?",
     "answer": "The someone_home field indicates whether a person is present."},
    {"question": "Is the brightness more than half of the maximum?",
     "answer": "Half of the maximum is 50; the answer depends on the specific value shown."},
    {"question": "Which channel is dominant?",
     "answer": "Comparing the r, g, and b values shows which channel is largest."},
])

_DUMMY_QA_OFF = json.dumps([
    {"question": "What state is the lamp in?",
     "answer": "The lamp is off."},
    {"question": "What time of day is it?",
     "answer": "The hour value indicates the time of day on a 0-23 scale."},
    {"question": "Is someone home?",
     "answer": "The someone_home field indicates whether a person is present."},
    {"question": "Is the hour in the first half of the day?",
     "answer": "Hours 0 through 11 are in the first half of the 0-23 range."},
    {"question": "Does the lamp have any active output settings?",
     "answer": "The lamp is off and has no active output settings right now."},
])


class DummyTeacher:
    """Scripted teacher for --dry-run; uses _QA_MARKER to route responses.

    QA responses are state-aware: checks for '  state: off' in the prompt
    (the two-space prefix comes from _describe_state) to pick the right fixture.
    """

    def __init__(self):
        self._cmd_index = 0

    def __call__(self, prompt, max_new_tokens=128):
        if _QA_MARKER in prompt:
            return _DUMMY_QA_OFF if "  state: off" in prompt else _DUMMY_QA_ON
        resp = _DUMMY_COMMANDS[self._cmd_index % len(_DUMMY_COMMANDS)]
        self._cmd_index += 1
        return resp


# ---------------------------------------------------------------------------
# Real teacher (GPU, transformers)
# ---------------------------------------------------------------------------

def make_teacher(model_path):
    """Load Qwen2.5-14B-Instruct and return a teacher callable.

    Torch and transformers are imported here so --dry-run never touches them.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        sys.exit("ERROR: no CUDA GPU found; the real teacher requires a GPU")

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
    ).to("cuda")
    model.eval()
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    def teacher(prompt, max_new_tokens=128):
        messages = [{"role": "user", "content": prompt}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(
            formatted, return_tensors="pt", add_special_tokens=False
        ).to("cuda")
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                pad_token_id=pad_id,
            )
        new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
        return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    return teacher


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Synthesize training data for the thoughtful lamp."
    )
    parser.add_argument("--n", type=int, default=10,
                        help="number of snapshots to process (default 10)")
    parser.add_argument("--seed", type=int, default=0,
                        help="random seed for snapshot generation (default 0)")
    parser.add_argument("--out", default="data/synthesis.jsonl",
                        help="output JSONL file path (default data/synthesis.jsonl)")
    parser.add_argument("--model-path",
                        help="path to local HF model directory (required unless --dry-run)")
    parser.add_argument("--dry-run", action="store_true",
                        help="use DummyTeacher with scripted responses; skip model load")
    parser.add_argument("--diversity-threshold", type=float, default=0.5,
                        help="Jaccard similarity threshold for duplicate detection (default 0.5)")
    parser.add_argument("--max-retries", type=int, default=3,
                        help="max attempts per snapshot to find a diverse command (default 3)")
    parser.add_argument("--styles", choices=("train", "held_out", "all"), default="train",
                        help="which style pool to draw from (default train)")
    parser.add_argument("--run-name",
                        help="run identifier for record_id (default: output filename stem)")
    args = parser.parse_args()

    if not args.dry_run and not args.model_path:
        parser.error("--model-path is required unless --dry-run is set")

    run_id = args.run_name or os.path.splitext(os.path.basename(args.out))[0]

    if args.styles == "train":
        available_styles = list(TRAIN_STYLES)
    elif args.styles == "held_out":
        available_styles = list(HELD_OUT_STYLES)
    else:
        available_styles = list(STYLES)

    if args.dry_run:
        teacher = DummyTeacher()
        teacher_name = "dummy"
    else:
        import torch
        # Seed torch before loading the model.
        # Note: sampling (do_sample=True) is not reproducible even with a fixed seed
        # due to non-deterministic GPU ops; this seed only fixes the snapshot sequence.
        torch.manual_seed(args.seed)
        teacher = make_teacher(args.model_path)
        teacher_name = os.path.basename(args.model_path.rstrip("/\\"))

    rng        = random.Random(args.seed)
    style_rng  = random.Random(args.seed ^ 0x5A5A5A5A)
    qa_rng     = random.Random(args.seed ^ 0xA5A5A5A5)

    seen_commands = []
    kept_actions = 0
    kept_explanations = 0
    failures_by_reason = collections.Counter()
    style_counts = collections.Counter()
    verify_counts = collections.Counter()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    with open(args.out, "w") as f:
        for i in range(args.n):
            snapshot = random_snapshot(rng)
            style = style_rng.choice(available_styles)
            records, fails = build_records(
                snapshot,
                teacher,
                seen_commands,
                max_retries=args.max_retries,
                teacher_name=teacher_name,
                seed=args.seed,
                snapshot_index=i,
                diversity_threshold=args.diversity_threshold,
                style=style,
                qa_rng=qa_rng,
                run_id=run_id,
            )
            for rec in records:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if rec["type"] == "action":
                    seen_commands.append(rec["command"])
                    kept_actions += 1
                    style_counts[rec["style"]] += 1
                elif rec["type"] == "explanation":
                    kept_explanations += 1
                    verify_counts[rec["verified"]] += 1
            for fail in fails:
                failures_by_reason[f"{fail['stage']}: {fail['reason']}"] += 1
                if fail["stage"] == "verify_qa":
                    verify_counts["fail"] += 1

    total_failures = sum(failures_by_reason.values())
    print(f"Kept: {kept_actions} action records, {kept_explanations} explanation records")
    print(f"Failures: {total_failures}")
    for reason, count in failures_by_reason.most_common():
        print(f"  {count:4d}  {reason}")
    print(f"Verifier: ok={verify_counts['ok']}  unchecked={verify_counts['unchecked']}  fail={verify_counts['fail']}")
    print(f"Styles ({args.styles}):")
    for name, count in style_counts.most_common():
        split = "held_out" if any(s["name"] == name for s in HELD_OUT_STYLES) else "train"
        print(f"  {count:4d}  {name} ({split})")


if __name__ == "__main__":
    main()
