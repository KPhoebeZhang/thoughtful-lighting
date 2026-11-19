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

# ---------------------------------------------------------------------------
# Speaking styles
# ---------------------------------------------------------------------------

# Each style is a dict with "name" and "instruction".
# Instructions describe HOW the user talks; no example phrases or persona names.
STYLES = (
    {
        "name": "terse",
        "instruction": "One or two words; no filler; get straight to the point.",
    },
    {
        "name": "casual_chatty",
        "instruction": (
            "Conversational; include a brief observation or reason in a natural run-on way."
        ),
    },
    {
        "name": "polite",
        "instruction": (
            "Courteous and complete; use a polite opener or closer."
        ),
    },
    {
        "name": "mood_only",
        "instruction": (
            "Describe how the room should feel; do not mention the lamp or its settings directly."
        ),
    },
    {
        "name": "activity_based",
        "instruction": (
            "Frame the request around what you are about to do or just finished."
        ),
    },
    {
        "name": "sleepy",
        "instruction": "Low-energy; words may trail off slightly; vague or unfocused.",
    },
    {
        "name": "playful",
        "instruction": "Light-hearted; a slight whim or twist; short and a bit quirky.",
    },
    {
        "name": "indirect_observation",
        "instruction": (
            "State a problem or observation about the room instead of giving a direct order."
        ),
    },
)

TRAIN_STYLES = STYLES[:6]
HELD_OUT_STYLES = STYLES[6:]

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

# Normalized sensor-leak phrases (lowercase, no punctuation, single spaces).
# reject_sensor_leak_command checks these as whole-word sequences.
# Apostrophes are stripped by _normalize, so write them in normalized form.
# Natural first-person phrasing ("im heading out", "im home") is NOT listed.
_SENSOR_LEAK_PHRASES = (
    "someone is home",
    "someone is in the house",
    "no one is home",
    "nobody is home",
    "no ones home",
    "nobodys home",
    "someones home",
    "no one home",
    "nobody home",
    "is someone home",
    "house is empty",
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


def reject_sensor_leak_command(command):
    """Return (True, reason) if command states sensor values literally.

    Checks _SENSOR_LEAK_PHRASES as whole-word sequences by space-padding.
    Natural first-person phrasing ("I'm heading out", "I'm home") is not
    listed and therefore passes.
    """
    padded = " " + _normalize(command) + " "
    for phrase in _SENSOR_LEAK_PHRASES:
        if f" {phrase} " in padded:
            return True, f"sensor-leak phrase: '{phrase}'"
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


def build_action_prompt(snapshot, style=None, device_name="smart lamp"):
    desc = _describe_state(snapshot, device_name)
    h_label = _hour_label(snapshot["hour"])
    style_line = (
        f"\nStyle: {style['instruction']}" if style else ""
    )
    return (
        f"You are helping to train a {device_name} assistant.\n\n"
        f"The lamp's TARGET state (what the user wants it to CHANGE TO) is:\n{desc}\n\n"
        f"The lamp may currently be off or at completely different settings. "
        f"Imagine a brief, natural situation during the {h_label}, where the user asks "
        f"the lamp to change to this target state. Write ONE short command the user might "
        f"say. Describe the desired result using natural language (brightness feel, color "
        f"mood, on/off). You may naturally hint at the time of day or whether anyone is "
        f"home, but never state sensor values literally. Do NOT quote raw numbers.\n\n"
        f"IMPORTANT: Do NOT use 'keep', 'maintain', 'leave it', 'as is', 'unchanged', "
        f"'same', or 'current' — the user is requesting a change to the lamp, not asking "
        f"to preserve existing settings.{style_line}\n\n"
        f'Respond with JSON only:\n{{"command": "your command here"}}'
    )


def build_action_retry_prompt(snapshot, previous_command, style=None,
                               device_name="smart lamp",
                               rejection_reason="too similar to an existing command"):
    desc = _describe_state(snapshot, device_name)
    h_label = _hour_label(snapshot["hour"])
    style_line = (
        f"\nStyle: {style['instruction']}" if style else ""
    )
    return (
        f"You are helping to train a {device_name} assistant.\n\n"
        f"The lamp's TARGET state (what the user wants it to CHANGE TO) is:\n{desc}\n\n"
        f'The previous command "{previous_command}" was rejected because: '
        f"{rejection_reason}. Please write a DIFFERENT command that describes the "
        f"desired outcome naturally. Think of a different scenario during the {h_label}.\n\n"
        f"IMPORTANT: Do NOT use 'keep', 'maintain', 'leave it', 'as is', 'unchanged', "
        f"'same', or 'current' — the user is requesting a change to the lamp. Never state "
        f"sensor values literally.{style_line}\n\n"
        f'Respond with JSON only:\n{{"command": "your command here"}}'
    )


# Question type pool for build_explanation_prompt.
# Each entry: (name, description, on_only).
# on_only=True means the type only applies when the lamp is on.
_QA_TYPE_POOL = (
    (
        "dominant_channel",
        "which of the three r/g/b channels has the largest numeric value",
        True,
    ),
    (
        "brightness_midpoint",
        "whether the brightness value is above or below 50 (the midpoint of the 1-100 range)",
        True,
    ),
    (
        "brightness_range_proximity",
        "how close the brightness value is to the minimum (1) or maximum (100) of its range",
        True,
    ),
    (
        "hour_first_half",
        "whether the hour falls in the first half of the day (hours 0-11) or the second half (hours 12-23)",
        False,
    ),
    (
        "hour_boundary_18",
        "whether the hour is before or after 18 (early evening)",
        False,
    ),
    (
        "lamp_has_color_or_brightness",
        "whether the lamp currently has any active output settings (it is off)",
        False,
    ),
)

# Default slice used when no RNG is supplied (deterministic, for tests).
_QA_TYPE_DEFAULTS_ON = ("dominant_channel", "brightness_midpoint", "hour_first_half")
_QA_TYPE_DEFAULTS_OFF = ("hour_first_half", "lamp_has_color_or_brightness")


def build_explanation_prompt(snapshot, rng=None, device_name="smart lamp"):
    desc = _describe_state(snapshot, device_name)
    fields = ["state (what state is the lamp in: on or off)"]
    if snapshot["state"] == "on":
        fields.append("brightness (what is the brightness; valid range 1-100)")
        fields.append("color (what is the color as r, g, b values; each in range 0-255)")
    fields.append("hour (what time of day is it; valid range 0-23)")
    fields.append("someone_home (is someone home; true or false)")
    field_list = "\n".join(f"- {f}" for f in fields)

    is_on = snapshot["state"] == "on"
    applicable = [t for t in _QA_TYPE_POOL if not t[2] or is_on]

    if rng is not None:
        n = min(3, len(applicable))
        chosen = rng.sample(applicable, n)
    else:
        default_names = _QA_TYPE_DEFAULTS_ON if is_on else _QA_TYPE_DEFAULTS_OFF
        chosen = [t for t in applicable if t[0] in default_names]

    type_lines = "\n".join(f"- {t[1]}" for t in chosen)
    reasoning_instruction = (
        "Additionally, write at least 2 reasoning questions whose answers can be "
        "verified from the values above. For each question, pick one of these types "
        "and vary the phrasing across questions: some specific and precise, some "
        "descriptive and loose, some fully underspecified.\n"
        f"{type_lines}\n"
        "Answers must be grounded only in the values shown; do not speculate about "
        "anything not visible in those values."
    )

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
# Answer verifier
# ---------------------------------------------------------------------------

# Channel name sets used by verify_explanation.
_CHANNEL_NAMES = {
    "red": "r", "green": "g", "blue": "b",
    " r ": "r", " g ": "g", " b ": "b",
    "(r)": "r", "(g)": "g", "(b)": "b",
    "(r=": "r", "(g=": "g", "(b=": "b",
}
_CHANNEL_TOKENS = {"r", "g", "b", "red", "green", "blue"}

_DOMINANCE_WORDS = {"highest", "largest", "strongest", "dominant", "most", "greatest", "biggest"}
_CHANNEL_WORDS = {"channel", "colour", "color"}

_BRIGHTNESS_HALF_WORDS = {"half", "midpoint"}
_BRIGHTNESS_CONTEXT = {"brightness", "maximum", "max"}

_MORE_WORDS = {"more", "above", "over", "greater", "higher", "exceed", "exceeds", "exceeded"}
_LESS_WORDS = {"less", "below", "under", "lower", "not more", "not above", "not over"}

_FIRST_HALF_PHRASES = {"first half"}
_SECOND_HALF_PHRASES = {"second half"}


def _question_tokens(question):
    q = question.lower()
    q = q.translate(str.maketrans("", "", string.punctuation))
    return set(q.split())


def _is_dominance_question(question):
    tokens = _question_tokens(question)
    return bool(tokens & _DOMINANCE_WORDS) and bool(tokens & _CHANNEL_WORDS)


def _is_brightness_half_question(question):
    tokens = _question_tokens(question)
    return bool(tokens & _BRIGHTNESS_HALF_WORDS) and bool(tokens & _BRIGHTNESS_CONTEXT)


def _is_hour_half_question(question):
    q_lower = question.lower()
    return "first half" in q_lower or "second half" in q_lower


def _dominant_channel(snapshot):
    """Return the single dominant channel letter ('r','g','b') or None on tie."""
    c = snapshot.get("color", {})
    r, g, b = c.get("r", 0), c.get("g", 0), c.get("b", 0)
    top = max(r, g, b)
    winners = [name for name, val in (("r", r), ("g", g), ("b", b)) if val == top]
    return winners[0] if len(winners) == 1 else None


def _answer_named_channels(answer):
    """Return the set of channel letters explicitly named as the answer subject.

    Detects full color names ("red", "green", "blue") and parenthesized short
    forms ("(r)", "(g)", "(b)", "(r=", "(g=", "(b=").  Bare single letters like
    "b values" are intentionally NOT detected — they are too ambiguous to be a
    confident claim about a dominant channel.
    """
    a = answer.lower()
    found = set()
    for token in ("red", "green", "blue"):
        if token in a:
            found.add(token[0])
    for short in ("(r)", "(g)", "(b)", "(r=", "(g=", "(b="):
        if short in a:
            found.add(short[1])
    return found


def verify_explanation(snapshot, question, answer):
    """Return (status, reason) where status is 'ok', 'fail', or 'unchecked'.

    Only returns 'fail' when the answer explicitly contradicts the snapshot.
    Conservative: ambiguous, partial, or multi-channel answers are 'unchecked'.
    """
    if _is_dominance_question(question):
        dominant = _dominant_channel(snapshot)
        if dominant is None:
            return "unchecked", "tie in snapshot channels"
        named = _answer_named_channels(answer)
        if len(named) != 1:
            return "unchecked", f"answer names {len(named)} channels"
        sole = next(iter(named))
        if sole == dominant:
            return "ok", f"correct dominant channel: {dominant}"
        return "fail", f"answer says '{sole}' but dominant is '{dominant}'"

    if _is_brightness_half_question(question):
        b = snapshot.get("brightness")
        if b is None:
            return "unchecked", "no brightness in snapshot"
        actual_above = b > 50
        a_lower = answer.lower()
        # Leading yes/no takes priority; avoids false contradiction on "No, … not more than".
        if a_lower.startswith("yes"):
            answer_above = True
        elif a_lower.startswith("no,") or a_lower.startswith("no ") or a_lower == "no":
            answer_above = False
        else:
            neg_phrases = ("not more", "not above", "not over", "not greater", "less than",
                           "below", "under", "lower")
            pos_phrases = ("more than", "greater than", "above 50", "over 50", "higher than")
            says_neg = any(p in a_lower for p in neg_phrases)
            says_pos = any(p in a_lower for p in pos_phrases)
            if says_neg and not says_pos:
                answer_above = False
            elif says_pos and not says_neg:
                answer_above = True
            else:
                return "unchecked", "polarity unclear"
        if answer_above == actual_above:
            return "ok", f"brightness {b} vs 50 matches answer polarity"
        return "fail", f"brightness {b} {'>' if actual_above else '<='} 50 but answer says {'above' if answer_above else 'below'}"

    if _is_hour_half_question(question):
        h = snapshot.get("hour")
        if h is None:
            return "unchecked", "no hour in snapshot"
        actual_first = h < 12
        q_lower = question.lower()
        a_lower = answer.lower()
        # Determine what the question is asking about.
        asking_first = "first half" in q_lower
        asking_second = "second half" in q_lower
        if asking_first == asking_second:
            return "unchecked", "question direction unclear"
        # Read polarity from answer: "yes" / "no" or first/second half mentions.
        a_tokens = _question_tokens(a_lower)
        says_yes = a_lower.startswith("yes") or ("not" not in a_lower and "first half" in a_lower)
        says_no = a_lower.startswith("no,") or a_lower.startswith("no ") or "not in the first half" in a_lower
        if says_yes and says_no:
            return "unchecked", "contradictory polarity in answer"
        if not says_yes and not says_no:
            return "unchecked", "polarity unclear"
        # What does the answer claim about whether hour is in the first half?
        if asking_first:
            claimed_first = says_yes
        else:
            claimed_first = says_no  # question asks about second half; "yes" → second half → not first
        if claimed_first == actual_first:
            return "ok", f"hour {h} {'< 12' if actual_first else '>= 12'} matches answer"
        return "fail", f"hour {h} {'< 12' if actual_first else '>= 12'} but answer claims {'first' if claimed_first else 'second'} half"

    return "unchecked", "question type not recognized"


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
    style=None,
    qa_rng=None,
    run_id="run",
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
    sid = "noseed" if seed is None else seed
    idx = "none" if snapshot_index is None else snapshot_index

    meta = {
        "teacher": teacher_name,
        "seed": seed,
        "run_id": run_id,
        "snapshot_index": snapshot_index,
        "snapshot": snapshot,
    }

    style_name = style["name"] if style else None
    style_split = None
    if style is not None:
        style_split = "held_out" if style in HELD_OUT_STYLES else "train"

    # --- Command / action ---
    command = None
    last_valid_cmd = None
    last_rejection_reason = "too similar to an existing command"

    for _ in range(max_retries):
        if last_valid_cmd is None:
            prompt = build_action_prompt(snapshot, style=style)
        else:
            prompt = build_action_retry_prompt(
                snapshot, last_valid_cmd, style=style,
                rejection_reason=last_rejection_reason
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

        leak, leak_reason = reject_sensor_leak_command(cmd)
        if leak:
            failures.append({"stage": "sensor_leak", "reason": leak_reason})
            last_valid_cmd = cmd
            last_rejection_reason = (
                "mentions sensor values literally; use natural phrasing instead"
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

    records.append({
        **meta,
        "record_id": f"{run_id}:{idx}:act:0",
        "type": "action",
        "style": style_name,
        "style_split": style_split,
        "command": command,
        "action": action,
    })

    # --- Explanation / Q&A ---
    qa_raw = teacher(build_explanation_prompt(snapshot, rng=qa_rng), 512)
    qa_list, qa_reason = parse_teacher_qa(qa_raw)
    if not qa_list:
        failures.append({"stage": "parse_qa", "reason": qa_reason})
        return records, failures

    exp_counter = 0
    for pair in qa_list:
        v_status, v_reason = verify_explanation(snapshot, pair["question"], pair["answer"])
        if v_status == "fail":
            failures.append({"stage": "verify_qa", "reason": v_reason})
            continue
        records.append({
            **meta,
            "record_id": f"{run_id}:{idx}:exp:{exp_counter}",
            "type": "explanation",
            "question": pair["question"],
            "answer": pair["answer"],
            "qa_count": len(qa_list),
            "verified": v_status,
        })
        exp_counter += 1

    return records, failures
