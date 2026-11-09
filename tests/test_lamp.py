"""Unit tests for src/lamp.py.

Run from the project root:
    python -m unittest tests/test_lamp.py
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"),
)

from lamp import DummyBrain, SimulatedLamp, handle_command, parse_action_text
from state_model import validate_snapshot

_ON_ACTION = {
    "state": "on",
    "brightness": 50,
    "color": {"r": 255, "g": 128, "b": 0},
}
_OFF_ACTION = {"state": "off"}


# ---------------------------------------------------------------------------
# parse_action_text
# ---------------------------------------------------------------------------

class TestParseActionText(unittest.TestCase):

    def test_valid_dict(self):
        text = 'Here. [SETTINGS]{"state": "off"}[/SETTINGS] done.'
        action, reason = parse_action_text(text)
        self.assertEqual(action, {"state": "off"})
        self.assertEqual(reason, "")

    def test_no_tokens(self):
        action, reason = parse_action_text("Turn the light on.")
        self.assertIsNone(action)
        self.assertIn("SETTINGS", reason)

    def test_broken_json(self):
        action, reason = parse_action_text("[SETTINGS]{bad json[/SETTINGS]")
        self.assertIsNone(action)
        self.assertIn("JSON", reason)

    def test_json_list(self):
        action, reason = parse_action_text("[SETTINGS][1, 2, 3][/SETTINGS]")
        self.assertIsNone(action)
        self.assertIn("dict", reason)

    def test_closing_before_opening(self):
        # [/SETTINGS] appears before [SETTINGS] — should not match
        action, reason = parse_action_text('[/SETTINGS]{"state":"off"}[SETTINGS]')
        self.assertIsNone(action)
        self.assertIn("SETTINGS", reason)

    def test_missing_closing_token(self):
        action, reason = parse_action_text('[SETTINGS]{"state": "off"}')
        self.assertIsNone(action)
        self.assertIn("/SETTINGS", reason)


# ---------------------------------------------------------------------------
# SimulatedLamp — apply_action
# ---------------------------------------------------------------------------

class TestApplyAction(unittest.TestCase):

    def test_valid_on_action(self):
        lamp = SimulatedLamp()
        ok, reason = lamp.apply_action(_ON_ACTION)
        self.assertTrue(ok, reason)
        snap = lamp.get_snapshot()
        self.assertEqual(snap["state"], "on")
        self.assertEqual(snap["brightness"], 50)
        self.assertEqual(snap["color"], {"r": 255, "g": 128, "b": 0})

    def test_off_to_on(self):
        lamp = SimulatedLamp()
        self.assertEqual(lamp.get_snapshot()["state"], "off")
        lamp.apply_action(_ON_ACTION)
        self.assertEqual(lamp.get_snapshot()["state"], "on")

    def test_on_to_off_drops_fields(self):
        lamp = SimulatedLamp()
        lamp.apply_action(_ON_ACTION)
        ok, reason = lamp.apply_action(_OFF_ACTION)
        self.assertTrue(ok, reason)
        snap = lamp.get_snapshot()
        self.assertEqual(snap["state"], "off")
        self.assertNotIn("brightness", snap)
        self.assertNotIn("color", snap)
        ok2, reason2 = validate_snapshot(snap)
        self.assertTrue(ok2, reason2)

    def test_on_to_on_replaces_values(self):
        lamp = SimulatedLamp()
        lamp.apply_action(_ON_ACTION)
        new_action = {"state": "on", "brightness": 80, "color": {"r": 0, "g": 255, "b": 0}}
        lamp.apply_action(new_action)
        snap = lamp.get_snapshot()
        self.assertEqual(snap["brightness"], 80)
        self.assertEqual(snap["color"], {"r": 0, "g": 255, "b": 0})

    def test_sensors_preserved_across_transitions(self):
        lamp = SimulatedLamp()
        lamp.set_sensors(hour=20, someone_home=False)
        lamp.apply_action(_ON_ACTION)
        snap = lamp.get_snapshot()
        self.assertEqual(snap["hour"], 20)
        self.assertIs(snap["someone_home"], False)
        lamp.apply_action(_OFF_ACTION)
        snap = lamp.get_snapshot()
        self.assertEqual(snap["hour"], 20)
        self.assertIs(snap["someone_home"], False)

    def test_invalid_brightness_unchanged(self):
        lamp = SimulatedLamp()
        snap_before = lamp.get_snapshot()
        bad = {"state": "on", "brightness": 200, "color": {"r": 0, "g": 0, "b": 0}}
        ok, _ = lamp.apply_action(bad)
        self.assertFalse(ok)
        self.assertEqual(lamp.get_snapshot(), snap_before)

    def test_extra_field_unchanged(self):
        lamp = SimulatedLamp()
        snap_before = lamp.get_snapshot()
        ok, _ = lamp.apply_action({"state": "off", "mode": "auto"})
        self.assertFalse(ok)
        self.assertEqual(lamp.get_snapshot(), snap_before)

    def test_sensor_field_rejected(self):
        lamp = SimulatedLamp()
        snap_before = lamp.get_snapshot()
        ok, _ = lamp.apply_action({"state": "off", "hour": 10})
        self.assertFalse(ok)
        self.assertEqual(lamp.get_snapshot(), snap_before)

    def test_action_dict_mutation_does_not_affect_lamp(self):
        # Caller mutating their action after apply_action must not corrupt the snapshot.
        lamp = SimulatedLamp()
        action = {"state": "on", "brightness": 50, "color": {"r": 1, "g": 2, "b": 3}}
        lamp.apply_action(action)
        action["color"]["r"] = 999
        self.assertEqual(lamp.get_snapshot()["color"]["r"], 1)


# ---------------------------------------------------------------------------
# SimulatedLamp — set_sensors
# ---------------------------------------------------------------------------

class TestSetSensors(unittest.TestCase):

    def test_set_sensors_bool_hour(self):
        lamp = SimulatedLamp()
        with self.assertRaises(ValueError):
            lamp.set_sensors(hour=True)

    def test_set_sensors_hour_24(self):
        lamp = SimulatedLamp()
        with self.assertRaises(ValueError):
            lamp.set_sensors(hour=24)

    def test_set_sensors_string_someone_home(self):
        lamp = SimulatedLamp()
        with self.assertRaises(ValueError):
            lamp.set_sensors(someone_home="yes")

    def test_set_sensors_valid(self):
        lamp = SimulatedLamp()
        lamp.set_sensors(hour=8, someone_home=False)
        snap = lamp.get_snapshot()
        self.assertEqual(snap["hour"], 8)
        self.assertIs(snap["someone_home"], False)


# ---------------------------------------------------------------------------
# SimulatedLamp — state_file
# ---------------------------------------------------------------------------

class TestStateFile(unittest.TestCase):

    def test_state_file_written_on_init_and_action(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "lamp_state.json")
            lamp = SimulatedLamp(state_file=path)
            self.assertTrue(os.path.exists(path))
            with open(path) as f:
                data = json.load(f)
            self.assertEqual(data["state"], "off")
            lamp.apply_action(_ON_ACTION)
            with open(path) as f:
                data = json.load(f)
            self.assertEqual(data["state"], "on")

    def test_state_file_parent_created(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "subdir", "lamp_state.json")
            lamp = SimulatedLamp(state_file=path)
            self.assertTrue(os.path.exists(path))


# ---------------------------------------------------------------------------
# handle_command
# ---------------------------------------------------------------------------

class TestHandleCommand(unittest.TestCase):

    def test_record_keys_and_nulls(self):
        lamp = SimulatedLamp()
        brain = DummyBrain(['[SETTINGS]{"state": "off"}[/SETTINGS]'])
        record = handle_command(lamp, brain, "dim the lights")
        for key in ("id", "command", "snapshot_before", "model_text",
                    "parsed_action", "valid", "reason", "snapshot_after",
                    "rating", "correction"):
            self.assertIn(key, record)
        self.assertIsNone(record["rating"])
        self.assertIsNone(record["correction"])

    def test_jsonl_logging(self):
        with tempfile.TemporaryDirectory() as d:
            log_path = os.path.join(d, "log.jsonl")
            lamp = SimulatedLamp(log_path=log_path)
            brain = DummyBrain(['[SETTINGS]{"state": "off"}[/SETTINGS]'])
            handle_command(lamp, brain, "off please")
            with open(log_path) as f:
                lines = [line for line in f.read().splitlines() if line.strip()]
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertIn("id", rec)

    def test_log_parent_created(self):
        with tempfile.TemporaryDirectory() as d:
            log_path = os.path.join(d, "runs", "log.jsonl")
            lamp = SimulatedLamp(log_path=log_path)
            brain = DummyBrain(['no tokens here'])
            handle_command(lamp, brain, "hello")
            self.assertTrue(os.path.exists(log_path))


if __name__ == "__main__":
    unittest.main()
