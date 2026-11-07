"""Unit tests for src/state_model.py.

Run from the project root:
    python -m unittest tests/test_state_model.py
"""

import os
import random
import sys
import unittest

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"),
)

from state_model import random_snapshot, validate_action, validate_snapshot

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_VALID_ON_SNAP = {
    "state": "on",
    "hour": 22,
    "someone_home": True,
    "brightness": 55,
    "color": {"r": 64, "g": 234, "b": 1},
}

_VALID_OFF_SNAP = {
    "state": "off",
    "hour": 8,
    "someone_home": False,
}

_VALID_ON_ACTION = {
    "state": "on",
    "brightness": 55,
    "color": {"r": 64, "g": 234, "b": 1},
}

_VALID_OFF_ACTION = {"state": "off"}


# ---------------------------------------------------------------------------
# validate_snapshot
# ---------------------------------------------------------------------------

class TestValidateSnapshot(unittest.TestCase):

    def test_valid_off(self):
        ok, reason = validate_snapshot(_VALID_OFF_SNAP)
        self.assertTrue(ok, reason)

    def test_valid_on(self):
        ok, reason = validate_snapshot(_VALID_ON_SNAP)
        self.assertTrue(ok, reason)

    def test_unknown_field(self):
        ok, _ = validate_snapshot({**_VALID_ON_SNAP, "room": "living"})
        self.assertFalse(ok)

    def test_missing_field(self):
        s = {k: v for k, v in _VALID_ON_SNAP.items() if k != "hour"}
        ok, _ = validate_snapshot(s)
        self.assertFalse(ok)

    def test_brightness_out_of_range(self):
        ok, _ = validate_snapshot({**_VALID_ON_SNAP, "brightness": 101})
        self.assertFalse(ok)

    def test_hour_bool_rejected(self):
        # True is a bool; hour requires a plain int
        ok, _ = validate_snapshot({**_VALID_ON_SNAP, "hour": True})
        self.assertFalse(ok)

    def test_color_component_out_of_range(self):
        ok, _ = validate_snapshot({**_VALID_ON_SNAP, "color": {"r": 300, "g": 0, "b": 0}})
        self.assertFalse(ok)

    def test_color_wrong_keys(self):
        ok, _ = validate_snapshot({**_VALID_ON_SNAP, "color": {"r": 0, "g": 0}})
        self.assertFalse(ok)

    def test_someone_home_int_1(self):
        # 1 is truthy but not a bool
        ok, _ = validate_snapshot({**_VALID_ON_SNAP, "someone_home": 1})
        self.assertFalse(ok)

    def test_someone_home_int_0(self):
        # 0 is falsy but not a bool
        ok, _ = validate_snapshot({**_VALID_OFF_SNAP, "someone_home": 0})
        self.assertFalse(ok)

    def test_someone_home_string(self):
        ok, _ = validate_snapshot({**_VALID_ON_SNAP, "someone_home": "yes"})
        self.assertFalse(ok)

    def test_unknown_state(self):
        ok, _ = validate_snapshot({**_VALID_ON_SNAP, "state": "dim"})
        self.assertFalse(ok)


# ---------------------------------------------------------------------------
# validate_action
# ---------------------------------------------------------------------------

class TestValidateAction(unittest.TestCase):

    def test_valid_off_to_off(self):
        ok, reason = validate_action(_VALID_OFF_ACTION, _VALID_OFF_SNAP)
        self.assertTrue(ok, reason)

    def test_valid_off_to_on(self):
        ok, reason = validate_action(_VALID_ON_ACTION, _VALID_OFF_SNAP)
        self.assertTrue(ok, reason)

    def test_valid_on_to_off(self):
        ok, reason = validate_action(_VALID_OFF_ACTION, _VALID_ON_SNAP)
        self.assertTrue(ok, reason)

    def test_sensor_hour_in_action(self):
        ok, _ = validate_action({**_VALID_ON_ACTION, "hour": 10}, _VALID_ON_SNAP)
        self.assertFalse(ok)

    def test_sensor_someone_home_in_action(self):
        ok, _ = validate_action({**_VALID_OFF_ACTION, "someone_home": True}, _VALID_OFF_SNAP)
        self.assertFalse(ok)

    def test_missing_brightness(self):
        a = {"state": "on", "color": {"r": 0, "g": 0, "b": 0}}
        ok, _ = validate_action(a, _VALID_OFF_SNAP)
        self.assertFalse(ok)

    def test_brightness_bool_rejected(self):
        ok, _ = validate_action({**_VALID_ON_ACTION, "brightness": True}, _VALID_ON_SNAP)
        self.assertFalse(ok)

    def test_off_action_with_brightness(self):
        ok, _ = validate_action({"state": "off", "brightness": 50}, _VALID_ON_SNAP)
        self.assertFalse(ok)

    def test_off_action_with_color(self):
        a = {"state": "off", "color": {"r": 0, "g": 0, "b": 0}}
        ok, _ = validate_action(a, _VALID_ON_SNAP)
        self.assertFalse(ok)

    def test_no_state_field(self):
        a = {"brightness": 50, "color": {"r": 0, "g": 0, "b": 0}}
        ok, _ = validate_action(a, _VALID_ON_SNAP)
        self.assertFalse(ok)


# ---------------------------------------------------------------------------
# random_snapshot
# ---------------------------------------------------------------------------

class TestRandomSnapshot(unittest.TestCase):

    def test_weighting(self):
        rng = random.Random(99)
        states = [random_snapshot(rng)["state"] for _ in range(10_000)]
        on_fraction = states.count("on") / len(states)
        self.assertGreater(on_fraction, 0.65)
        self.assertLess(on_fraction, 0.75)

    def test_seed_reproducibility(self):
        s1 = random_snapshot(random.Random(42))
        s2 = random_snapshot(random.Random(42))
        self.assertEqual(s1, s2)

    def test_all_generated_snapshots_valid(self):
        rng = random.Random(7)
        for _ in range(500):
            s = random_snapshot(rng)
            ok, reason = validate_snapshot(s)
            self.assertTrue(ok, f"invalid snapshot {s!r}: {reason}")


if __name__ == "__main__":
    unittest.main()
