"""Simulated lamp for the thoughtful lamp project (King et al., 2024, Section 3.6)."""

import argparse
import copy
import json
import os
import uuid

from state_model import SENSORS, validate_action, validate_snapshot

_OPEN_TOKEN = "[SETTINGS]"
_CLOSE_TOKEN = "[/SETTINGS]"


def parse_action_text(text):
    """Return (dict, "") on success or (None, reason) on any failure.

    Finds [SETTINGS] first, then looks for [/SETTINGS] only after it.
    """
    start = text.find(_OPEN_TOKEN)
    if start == -1:
        return None, "missing [SETTINGS] token"
    after_open = start + len(_OPEN_TOKEN)
    end = text.find(_CLOSE_TOKEN, after_open)
    if end == -1:
        return None, "missing [/SETTINGS] token"
    try:
        parsed = json.loads(text[after_open:end])
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc}"
    if not isinstance(parsed, dict):
        return None, f"JSON is not a dict, got {type(parsed).__name__}"
    return parsed, ""


def _ensure_parent(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


class SimulatedLamp:
    def __init__(self, log_path=None, state_file=None):
        self._snapshot = {"state": "off", "hour": 12, "someone_home": True}
        self._log_path = log_path
        self._state_file = state_file
        if log_path:
            _ensure_parent(log_path)
        if state_file:
            _ensure_parent(state_file)
        self._write_state_file()

    def get_snapshot(self):
        return copy.deepcopy(self._snapshot)

    def set_sensors(self, hour=None, someone_home=None):
        trial = copy.deepcopy(self._snapshot)
        if hour is not None:
            trial["hour"] = hour
        if someone_home is not None:
            trial["someone_home"] = someone_home
        ok, reason = validate_snapshot(trial)
        if not ok:
            raise ValueError(reason)
        self._snapshot = trial
        self._write_state_file()

    def apply_action(self, action):
        ok, reason = validate_action(action, self._snapshot)
        if not ok:
            return False, reason
        # Build new snapshot: current sensors + action fields (not the old state fields).
        # This ensures on→off drops brightness/color and off→on adds them cleanly.
        new_snapshot = {sensor: self._snapshot[sensor] for sensor in SENSORS}
        new_snapshot.update(copy.deepcopy(action))
        ok, reason = validate_snapshot(new_snapshot)
        if not ok:
            return False, reason
        self._snapshot = new_snapshot
        self._write_state_file()
        return True, ""

    def _write_state_file(self):
        if not self._state_file:
            return
        tmp = self._state_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self._snapshot, f)
        os.replace(tmp, self._state_file)

    def _log(self, record):
        if not self._log_path:
            return
        with open(self._log_path, "a") as f:
            f.write(json.dumps(record) + "\n")


class DummyBrain:
    def __init__(self, responses):
        self._responses = list(responses)
        self._index = 0

    def __call__(self, command, snapshot):
        if self._index >= len(self._responses):
            raise IndexError("DummyBrain exhausted")
        resp = self._responses[self._index]
        self._index += 1
        return resp


def handle_command(lamp, brain, command, verbose=False):
    snapshot_before = lamp.get_snapshot()
    model_text = brain(command, snapshot_before)
    parsed_action, reason = parse_action_text(model_text)
    if parsed_action is not None:
        valid, reason = lamp.apply_action(parsed_action)
    else:
        valid = False
    record = {
        "id": uuid.uuid4().hex,
        "command": command,
        "snapshot_before": snapshot_before,
        "model_text": model_text,
        "parsed_action": parsed_action,
        "valid": valid,
        "reason": reason,
        "snapshot_after": lamp.get_snapshot(),
        "rating": None,
        "correction": None,
    }
    lamp._log(record)
    if verbose:
        print(json.dumps(record, indent=2))
    return record


def main():
    parser = argparse.ArgumentParser(description="Simulated lamp.")
    parser.add_argument("--demo", action="store_true", help="run a scripted demo session")
    args = parser.parse_args()
    if not args.demo:
        parser.print_help()
        return

    responses = [
        ('The room looks dim. '
         '[SETTINGS]{"state": "on", "brightness": 70, '
         '"color": {"r": 255, "g": 200, "b": 100}}[/SETTINGS]'),
        'Going warmer. [SETTINGS]{bad json here[/SETTINGS]',
        'No change needed.',
    ]
    brain = DummyBrain(responses)
    lamp = SimulatedLamp()
    commands = [
        "It's getting dark, please turn on the lamp.",
        "Make it warmer.",
        "What do you think?",
    ]
    for cmd in commands:
        handle_command(lamp, brain, cmd, verbose=True)


if __name__ == "__main__":
    main()
