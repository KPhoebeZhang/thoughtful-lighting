"""State model for the thoughtful lamp (King et al., 2024, Section 4.1, Table 3)."""

import argparse
import json
import random

STATES = ["off", "on"]
SENSORS = ["hour", "someone_home"]  # immutable context present in every state

# Flat settings per state (color is one entry here; r/g/b each count toward weight).
_STATE_SETTINGS = {
    "off": [],
    "on": ["brightness", "color"],
}

# Individual settings that count toward the paper's weight formula.
# on: brightness=1, r=1, g=1, b=1 → 4
_SETTING_COUNT = {"off": 0, "on": 4}


# ---------------------------------------------------------------------------
# Type guards
# ---------------------------------------------------------------------------

def _is_int(v):
    """True only for plain int, not bool (bool is a subclass of int in Python)."""
    return type(v) is int


def _is_bool(v):
    return type(v) is bool


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_color(color):
    if not isinstance(color, dict):
        return False, "color must be a dict"
    expected = {"r", "g", "b"}
    if set(color.keys()) != expected:
        return False, f"color must have exactly keys r, g, b; got {sorted(color.keys())}"
    for ch in ("r", "g", "b"):
        v = color[ch]
        if not _is_int(v):
            return False, f"color.{ch} must be int (not bool), got {type(v).__name__}"
        if not (0 <= v <= 255):
            return False, f"color.{ch} must be in 0-255, got {v}"
    return True, ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate_snapshot(s):
    """Return (ok, reason).

    Rejects unknown fields, missing fields, out-of-range values, wrong types
    (bool is not a valid int), and invalid nested color dicts.
    """
    if not isinstance(s, dict):
        return False, "snapshot must be a dict"

    state = s.get("state")
    if state not in STATES:
        return False, f"state must be one of {STATES}, got {state!r}"

    expected = {"state"} | set(SENSORS) | set(_STATE_SETTINGS[state])
    actual = set(s.keys())
    missing = expected - actual
    extra = actual - expected
    if missing:
        return False, f"missing fields: {sorted(missing)}"
    if extra:
        return False, f"unknown fields: {sorted(extra)}"

    if not _is_int(s["hour"]):
        return False, f"hour must be int (not bool), got {type(s['hour']).__name__}"
    if not (0 <= s["hour"] <= 23):
        return False, f"hour must be in 0-23, got {s['hour']}"

    if not _is_bool(s["someone_home"]):
        return False, f"someone_home must be bool, got {type(s['someone_home']).__name__}"

    if state == "on":
        if not _is_int(s["brightness"]):
            return False, f"brightness must be int (not bool), got {type(s['brightness']).__name__}"
        if not (1 <= s["brightness"] <= 100):
            return False, f"brightness must be in 1-100, got {s['brightness']}"
        ok, reason = _validate_color(s["color"])
        if not ok:
            return False, reason

    return True, ""


def validate_action(a, current_snapshot):
    """Return (ok, reason).

    Rejects actions that contain sensor fields, have unknown or missing fields,
    carry out-of-range values, or use wrong types.

    current_snapshot is accepted for interface consistency and does not affect
    validation: every state can transition to every state, so the current state
    imposes no constraint on the action's target state.
    """
    if not isinstance(a, dict):
        return False, "action must be a dict"

    for sensor in SENSORS:
        if sensor in a:
            return False, f"sensor {sensor!r} must not appear in an action"

    state = a.get("state")
    if state not in STATES:
        return False, f"state must be one of {STATES}, got {state!r}"

    expected = {"state"} | set(_STATE_SETTINGS[state])
    actual = set(a.keys())
    missing = expected - actual
    extra = actual - expected
    if missing:
        return False, f"missing fields: {sorted(missing)}"
    if extra:
        return False, f"unknown fields: {sorted(extra)}"

    if state == "on":
        if not _is_int(a["brightness"]):
            return False, f"brightness must be int (not bool), got {type(a['brightness']).__name__}"
        if not (1 <= a["brightness"] <= 100):
            return False, f"brightness must be in 1-100, got {a['brightness']}"
        ok, reason = _validate_color(a["color"])
        if not ok:
            return False, reason

    return True, ""


def random_snapshot(rng):
    """Return a random valid snapshot.

    State probabilities follow the paper's formula (num_settings + num_sensors + 1),
    normalized: off = 3/10, on = 7/10.
    """
    state = rng.choices(STATES, weights=[3, 7])[0]
    hour = rng.randint(0, 23)
    someone_home = rng.choice([True, False])

    snapshot = {"state": state, "hour": hour, "someone_home": someone_home}
    if state == "on":
        snapshot["brightness"] = rng.randint(1, 100)
        snapshot["color"] = {
            "r": rng.randint(0, 255),
            "g": rng.randint(0, 255),
            "b": rng.randint(0, 255),
        }
    return snapshot


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Print random lamp snapshots as JSON.")
    parser.add_argument("--n", type=int, default=1, help="number of snapshots")
    parser.add_argument("--seed", type=int, default=None, help="random seed")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    for _ in range(args.n):
        print(json.dumps(random_snapshot(rng)))


if __name__ == "__main__":
    main()
