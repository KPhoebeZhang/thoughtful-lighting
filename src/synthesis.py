"""Knowledge synthesis helpers for the thoughtful lamp project.

Implements the teacher-driven data generation described in
Thoughtful Things, Section III.C (King et al., 2024).

Standard library only — no model code lives here.
"""

import json
import string

from state_model import SENSORS, validate_action

# Marker string embedded in build_explanation_prompt.
# DummyTeacher (in scripts/synthesize.py) imports this to detect
# which kind of response to return without inspecting arbitrary words.
_QA_MARKER = "JSON array of question-and-answer pairs"

# ---------------------------------------------------------------------------
# Tunable constants
# ---------------------------------------------------------------------------

# Brightness bands: (max_value_inclusive, plain-language label).
# Valid brightness range: 1-100.
BRIGHTNESS_BANDS = (
    (20,  "very dim"),
    (40,  "dim"),
    (60,  "medium"),
    (80,  "bright"),
    (100, "very bright"),
)

# Hour-of-day labels: (max_hour_inclusive, plain-language label).
# Valid hour range: 0-23.
HOUR_LABELS = (
    (5,  "late night"),
    (11, "morning"),
    (17, "afternoon"),
    (21, "evening"),
    (23, "night"),
)

# Normalized stay-put phrases (lowercase, no punctuation, single spaces).
# reject_stay_put_command checks these as whole-word sequences using
# space-padding so "as is" does not match "has issues".
_STAY_PUT_PHRASES = (
    "as is",
    "as it is",
    "unchanged",
    "no change",
    "no changes",
    "current settings",
    "current state",
    "current brightness",
    "current color",
    "same settings",
    "same state",
    "same brightness",
    "keep it the same",
    "keep the same",
    "keep the current",
    "maintain the current",
    "maintain the same",
    "leave it as",
    "leave unchanged",
)


# ---------------------------------------------------------------------------
# Snapshot / action helpers
# ---------------------------------------------------------------------------

def action_from_snapshot(snapshot):
    """Strip sensor fields; result is a valid action dict for this snapshot."""
    return {k: v for k, v in snapshot.items() if k not in SENSORS}


# ---------------------------------------------------------------------------
# Diversity check
# ---------------------------------------------------------------------------

def _normalize(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def is_duplicate(command, seen, threshold=0.5):
    """Return (True, reason) if command is too similar to any entry in seen.

    Checks normalized exact match first, then Jaccard on word-sets.
    May be upgraded to embedding-based similarity in a later phase.
    """
    norm = _normalize(command)
    for s in seen:
        if norm == _normalize(s):
            return True, "exact duplicate after normalization"
    words = set(norm.split())
    for s in seen:
        s_words = set(_normalize(s).split())
        union = words | s_words
        if not union:
            continue
        score = len(words & s_words) / len(union)
        if score >= threshold:
            return True, f"Jaccard {score:.2f} >= {threshold}"
    return False, ""


# ---------------------------------------------------------------------------
# Stay-put filter
# ---------------------------------------------------------------------------

def reject_stay_put_command(command):
    """Return (True, reason) if command is a stay-put / no-op instruction.

    Checks _STAY_PUT_PHRASES as whole-word sequences by space-padding both
    the normalized command and each phrase, so "as is" does not match
    "has issues" and "no change" does not match "piano changes".
    """
    padded = " " + _normalize(command) + " "
    for phrase in _STAY_PUT_PHRASES:
        if f" {phrase} " in padded:
            return True, f"stay-put phrase: '{phrase}'"
    return False, ""


# ---------------------------------------------------------------------------
# Label helpers (private — use the module-level constants to adjust)
# ---------------------------------------------------------------------------

def _brightness_label(b):
    for max_val, label in BRIGHTNESS_BANDS:
        if b <= max_val:
            return label
    return BRIGHTNESS_BANDS[-1][1]


def _hour_label(h):
    for max_h, label in HOUR_LABELS:
        if h <= max_h:
            return label
    return HOUR_LABELS[-1][1]


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _describe_state(snapshot, device_name):
    """Build a compact state block with valid ranges and plain-language labels."""
    lines = [f"Device: {device_name}"]
    lines.append(f"  state: {snapshot['state']}")
    if snapshot["state"] == "on":
        b = snapshot["brightness"]
        lines.append(
            f"  brightness: {b} ({_brightness_label(b)}; valid range: 1-100)"
        )
        c = snapshot["color"]
        lines.append(
            f"  color: r={c['r']}, g={c['g']}, b={c['b']} (each in range 0-255)"
        )
    h = snapshot["hour"]
    lines.append(f"  hour: {h} ({_hour_label(h)}; valid range: 0-23)")
    lines.append(f"  someone_home: {str(snapshot['someone_home']).lower()}")
    return "\n".join(lines)


def build_action_prompt(snapshot, device_name="smart lamp"):
    desc = _describe_state(snapshot, device_name)
    h_label = _hour_label(snapshot["hour"])
    home = str(snapshot["someone_home"]).lower()
    return (
        f"You are helping to train a {device_name} assistant.\n\n"
        f"The lamp's TARGET state (what the user wants it to CHANGE TO) is:\n{desc}\n\n"
        f"The lamp may currently be off or at completely different settings. "
        f"Imagine a brief, natural situation during the {h_label} (hour {snapshot['hour']}) "
        f"with someone home: {home}, where the user asks the lamp to change to this target "
        f"state. Write ONE short command the user might say. Describe the desired result "
        f"using natural language (brightness feel, color mood, on/off) and the time and "
        f"occupancy context. Do NOT quote raw numbers.\n\n"
        f"IMPORTANT: Do NOT use 'keep', 'maintain', 'leave it', 'as is', 'unchanged', "
        f"'same', or 'current' — the user is requesting a change to the lamp, not asking "
        f"to preserve existing settings.\n\n"
        f'Respond with JSON only:\n{{"command": "your command here"}}'
    )


def build_action_retry_prompt(snapshot, previous_command, device_name="smart lamp",
                               rejection_reason="too similar to an existing command"):
    desc = _describe_state(snapshot, device_name)
    h_label = _hour_label(snapshot["hour"])
    home = str(snapshot["someone_home"]).lower()
    return (
        f"You are helping to train a {device_name} assistant.\n\n"
        f"The lamp's TARGET state (what the user wants it to CHANGE TO) is:\n{desc}\n\n"
        f'The previous command "{previous_command}" was rejected because: '
        f"{rejection_reason}. Please write a DIFFERENT command that describes the "
        f"desired outcome naturally. Think of a different scenario during the "
        f"{h_label} (hour {snapshot['hour']}) with someone home: {home}.\n\n"
        f"IMPORTANT: Do NOT use 'keep', 'maintain', 'leave it', 'as is', 'unchanged', "
        f"'same', or 'current' — the user is requesting a change to the lamp.\n\n"
        f'Respond with JSON only:\n{{"command": "your command here"}}'
    )


def build_explanation_prompt(snapshot, device_name="smart lamp"):
    desc = _describe_state(snapshot, device_name)
    fields = ["state (what state is the lamp in: on or off)"]
    if snapshot["state"] == "on":
        fields.append("brightness (what is the brightness; valid range 1-100)")
        fields.append("color (what is the color as r, g, b values; each in range 0-255)")
    fields.append("hour (what time of day is it; valid range 0-23)")
    fields.append("someone_home (is someone home; true or false)")
    field_list = "\n".join(f"- {f}" for f in fields)

    # Reasoning examples are state-aware so "brightness" and "0-255" do not
    # appear in the off-state prompt (they are absent from _describe_state too).
    reasoning_lines = [
        "Additionally, write at least 2 reasoning questions whose answers can be "
        "verified from the values above. Use question types such as:",
    ]
    if snapshot["state"] == "on":
        reasoning_lines += [
            "- 'Which color channel (r, g, or b) has the highest value?' "
            "(answer: compare the three r, g, b values)",
            "- 'Is the brightness more than half of the maximum?' "
            "(answer: compare brightness to 50, half of 100)",
        ]
    reasoning_lines += [
        "- 'Is the hour in the first half of the day?' "
        "(answer: compare hour to 12)",
        "- 'Is someone home?' "
        "(answer: state the value and what it implies for lamp usage)",
        "All answers must be grounded only in the values shown above.",
    ]
    reasoning_instruction = "\n".join(reasoning_lines)

    return (
        f"You are helping to train a {device_name} assistant.\n\n"
        f"The lamp is in this state:\n{desc}\n\n"
        f"Write one question-and-answer pair for each of the following fields, "
        f"grounded in the exact values shown above:\n{field_list}\n\n"
        f"{reasoning_instruction}\n\n"
        f"Respond with a {_QA_MARKER}:\n"
        f'[{{"question": "...", "answer": "..."}}, ...]'
    )


# ---------------------------------------------------------------------------
# JSON extraction helpers
# ---------------------------------------------------------------------------

def _find_matching_close(text, start, open_ch, close_ch):
    """Return index of the matching close bracket starting from text[start].

    Handles nesting, string literals, and backslash escapes.
    Returns None if no matching bracket is found.
    """
    depth = 0
    in_string = False
    skip_next = False
    for i in range(start, len(text)):
        ch = text[i]
        if skip_next:
            skip_next = False
            continue
        if ch == "\\" and in_string:
            skip_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return None


def _find_all_blocks(text, open_ch, close_ch):
    """Return all balanced bracket blocks (as raw strings) in left-to-right order."""
    blocks = []
    i = 0
    while i < len(text):
        if text[i] == open_ch:
            end = _find_matching_close(text, i, open_ch, close_ch)
            if end is not None:
                blocks.append(text[i : end + 1])
                i = end + 1
            else:
                i += 1
        else:
            i += 1
    return blocks


# ---------------------------------------------------------------------------
# Output parsers
# ---------------------------------------------------------------------------

def parse_teacher_command(text):
    """Return (command_str, "") or (None, reason).

    Tries each {...} block in the text in order; moves on if parsing or
    validation fails so chatter before the JSON is tolerated.
    """
    for candidate in _find_all_blocks(text, "{", "}"):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict):
            continue
        cmd = parsed.get("command")
        if isinstance(cmd, str) and cmd.strip():
            return cmd.strip(), ""
    return None, "no valid JSON object with non-empty 'command' string found"


def parse_teacher_qa(text):
    """Return (list_of_pairs, "") or ([], reason).

    Tries each [...] block in the text in order. Each element must be a dict
    with non-empty string 'question' and 'answer'. Partial lists (fewer pairs
    than expected) are accepted; the caller records qa_count.
    """
    for candidate in _find_all_blocks(text, "[", "]"):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, list) or len(parsed) == 0:
            continue
        if all(
            isinstance(e, dict)
            and isinstance(e.get("question"), str)
            and e["question"].strip()
            and isinstance(e.get("answer"), str)
            and e["answer"].strip()
            for e in parsed
        ):
            return parsed, ""
    return [], "no valid JSON array with question/answer pairs found"


# ---------------------------------------------------------------------------
# Record builder
# ---------------------------------------------------------------------------

def build_records(
    snapshot,
    teacher,
    seen_commands=None,
    max_retries=3,
    teacher_name="unknown",
    seed=None,
    snapshot_index=None,
    diversity_threshold=0.5,
):
    """Build action and explanation records for one snapshot.

    teacher must be callable as teacher(prompt: str, max_new_tokens: int) -> str.

    Returns (records, failures) where both are lists of dicts.
    failures entries have keys 'stage' and 'reason'.
    Action and explanation records are treated as a pair: if no usable
    command is found after max_retries, explanation is skipped too.
    """
    if seen_commands is None:
        seen_commands = []
    records = []
    failures = []

    meta = {
        "teacher": teacher_name,
        "seed": seed,
        "snapshot_index": snapshot_index,
        "snapshot": snapshot,
    }

    # --- Command / action ---
    command = None
    last_valid_cmd = None
    last_rejection_reason = "too similar to an existing command"

    for _ in range(max_retries):
        if last_valid_cmd is None:
            prompt = build_action_prompt(snapshot)
        else:
            prompt = build_action_retry_prompt(
                snapshot, last_valid_cmd, rejection_reason=last_rejection_reason
            )

        raw = teacher(prompt, 128)
        cmd, parse_reason = parse_teacher_command(raw)
        if cmd is None:
            failures.append({"stage": "parse_command", "reason": parse_reason})
            continue

        stay, stay_reason = reject_stay_put_command(cmd)
        if stay:
            failures.append({"stage": "stay_put", "reason": stay_reason})
            last_valid_cmd = cmd
            last_rejection_reason = (
                "describes the current state rather than a desired outcome"
            )
            continue

        dup, dup_reason = is_duplicate(cmd, seen_commands, diversity_threshold)
        if dup:
            failures.append({"stage": "diversity", "reason": dup_reason})
            last_valid_cmd = cmd
            last_rejection_reason = "too similar to an existing command"
            continue

        command = cmd
        break

    if command is None:
        return records, failures

    action = action_from_snapshot(snapshot)
    ok, reason = validate_action(action, snapshot)
    if not ok:
        # Should not happen for snapshots from random_snapshot, but guard anyway.
        failures.append({"stage": "validate_action", "reason": reason})
        return records, failures

    records.append({**meta, "type": "action", "command": command, "action": action})

    # --- Explanation / Q&A ---
    qa_raw = teacher(build_explanation_prompt(snapshot), 512)
    qa_list, qa_reason = parse_teacher_qa(qa_raw)
    if not qa_list:
        failures.append({"stage": "parse_qa", "reason": qa_reason})
        return records, failures

    for pair in qa_list:
        records.append(
            {
                **meta,
                "type": "explanation",
                "question": pair["question"],
                "answer": pair["answer"],
                "qa_count": len(qa_list),
            }
        )

    return records, failures
