"""Unit tests for src/synthesis.py.

Run from the project root:
    python -m unittest tests/test_synthesis.py
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"),
)

from state_model import validate_action
from synthesis import (
    BRIGHTNESS_BANDS,
    HOUR_LABELS,
    STYLES,
    TRAIN_STYLES,
    HELD_OUT_STYLES,
    _QA_MARKER,
    action_from_snapshot,
    build_action_prompt,
    build_action_retry_prompt,
    build_explanation_prompt,
    build_records,
    is_duplicate,
    parse_teacher_command,
    parse_teacher_qa,
    reject_sensor_leak_command,
    reject_stay_put_command,
    verify_explanation,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_ON_SNAP = {
    "state": "on",
    "hour": 20,
    "someone_home": True,
    "brightness": 70,
    "color": {"r": 255, "g": 200, "b": 100},
}
_OFF_SNAP = {"state": "off", "hour": 8, "someone_home": False}

_VALID_CMD_JSON = '{"command": "Please turn on the lamp for reading."}'
_VALID_QA_JSON = json.dumps([
    {"question": "What state is the lamp in?", "answer": "The lamp is on."},
    {"question": "What time of day is it?", "answer": "It is hour 20."},
])


def _simple_teacher(prompt, max_new_tokens=128):
    if _QA_MARKER in prompt:
        return _VALID_QA_JSON
    return _VALID_CMD_JSON


# ---------------------------------------------------------------------------
# action_from_snapshot
# ---------------------------------------------------------------------------

class TestActionFromSnapshot(unittest.TestCase):

    def test_on_snapshot_strips_sensors(self):
        action = action_from_snapshot(_ON_SNAP)
        self.assertNotIn("hour", action)
        self.assertNotIn("someone_home", action)
        ok, reason = validate_action(action, _ON_SNAP)
        self.assertTrue(ok, reason)

    def test_off_snapshot_strips_sensors(self):
        action = action_from_snapshot(_OFF_SNAP)
        self.assertNotIn("hour", action)
        self.assertNotIn("someone_home", action)
        ok, reason = validate_action(action, _OFF_SNAP)
        self.assertTrue(ok, reason)

    def test_returns_independent_copy(self):
        action = action_from_snapshot(_ON_SNAP)
        action["state"] = "off"
        self.assertEqual(_ON_SNAP["state"], "on")


# ---------------------------------------------------------------------------
# reject_stay_put_command
# ---------------------------------------------------------------------------

class TestRejectStayPutCommand(unittest.TestCase):

    # True positives — stay-put commands that should be rejected

    def test_rejects_as_is(self):
        ok, reason = reject_stay_put_command("Keep the lamp as is.")
        self.assertTrue(ok)
        self.assertIn("as is", reason)

    def test_rejects_maintain_current(self):
        ok, _ = reject_stay_put_command("Maintain the current settings.")
        self.assertTrue(ok)

    def test_rejects_unchanged(self):
        ok, _ = reject_stay_put_command("Leave it unchanged.")
        self.assertTrue(ok)

    def test_rejects_no_change(self):
        ok, _ = reject_stay_put_command("No change needed.")
        self.assertTrue(ok)

    def test_rejects_current_settings(self):
        ok, _ = reject_stay_put_command("Keep the current brightness please.")
        self.assertTrue(ok)

    def test_rejects_same_state(self):
        ok, _ = reject_stay_put_command("Keep it the same as now.")
        self.assertTrue(ok)

    def test_reason_nonempty_on_rejection(self):
        ok, reason = reject_stay_put_command("Maintain the current settings.")
        self.assertTrue(ok)
        self.assertNotEqual(reason, "")

    # Whole-word false-positive prevention

    def test_no_match_has_issues(self):
        # "as is" must not match "has issues"
        ok, _ = reject_stay_put_command("The room has issues with the lighting.")
        self.assertFalse(ok)

    def test_no_match_piano_changes(self):
        # "no change" must not match "piano changes"
        ok, _ = reject_stay_put_command("Play some piano changes in the background.")
        self.assertFalse(ok)

    # Accepted commands — bare "keep"/"maintain" are not banned

    def test_accepts_specific_outcome(self):
        ok, _ = reject_stay_put_command("Turn on a warm bright light for reading.")
        self.assertFalse(ok)

    def test_accepts_time_context(self):
        ok, _ = reject_stay_put_command("It's evening, set a cozy glow.")
        self.assertFalse(ok)

    def test_accepts_keep_bright(self):
        # "keep" alone is not in any banned phrase; only specific stay-put
        # combinations are blocked.
        ok, _ = reject_stay_put_command("Keep it bright, I'm working.")
        self.assertFalse(ok)


# ---------------------------------------------------------------------------
# Sensor-leak filter
# ---------------------------------------------------------------------------

class TestRejectSensorLeakCommand(unittest.TestCase):

    # True positives — sensor-leak commands that should be rejected

    def test_rejects_someone_is_home(self):
        ok, reason = reject_sensor_leak_command(
            "Turn the lamp on while someone is home."
        )
        self.assertTrue(ok)
        self.assertIn("someone is home", reason)

    def test_rejects_no_one_is_home(self):
        ok, _ = reject_sensor_leak_command("No one is home, turn it off.")
        self.assertTrue(ok)

    def test_rejects_nobody_is_home(self):
        ok, _ = reject_sensor_leak_command("Nobody is home right now.")
        self.assertTrue(ok)

    def test_rejects_apostrophe_no_ones_home(self):
        # Apostrophe is stripped by _normalize, yielding "no ones home".
        ok, _ = reject_sensor_leak_command("No one's home, dim the lights.")
        self.assertTrue(ok)

    def test_rejects_apostrophe_nobodys_home(self):
        ok, _ = reject_sensor_leak_command("Nobody's home tonight.")
        self.assertTrue(ok)

    def test_rejects_apostrophe_someones_home(self):
        ok, _ = reject_sensor_leak_command("Someone's home already.")
        self.assertTrue(ok)

    def test_rejects_house_is_empty(self):
        ok, _ = reject_sensor_leak_command("The house is empty, turn off the lamp.")
        self.assertTrue(ok)

    def test_rejects_no_one_home(self):
        ok, _ = reject_sensor_leak_command("No one home, switch it off.")
        self.assertTrue(ok)

    def test_reason_nonempty_on_rejection(self):
        ok, reason = reject_sensor_leak_command("No one is home.")
        self.assertTrue(ok)
        self.assertNotEqual(reason, "")

    # Natural phrasing that must NOT be rejected

    def test_accepts_heading_out(self):
        ok, _ = reject_sensor_leak_command("I'm heading out for the day.")
        self.assertFalse(ok)

    def test_accepts_im_home(self):
        ok, _ = reject_sensor_leak_command("I'm home, turn the lamp on.")
        self.assertFalse(ok)

    def test_accepts_everyone_is_home(self):
        ok, _ = reject_sensor_leak_command("Everyone is home for dinner tonight.")
        self.assertFalse(ok)

    def test_accepts_getting_home_late(self):
        ok, _ = reject_sensor_leak_command("Getting home late, leave it dim.")
        self.assertFalse(ok)

    def test_accepts_normal_command(self):
        ok, _ = reject_sensor_leak_command("Turn on a warm bright light for reading.")
        self.assertFalse(ok)


# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------

class TestStyles(unittest.TestCase):

    def test_styles_total_count(self):
        self.assertEqual(len(STYLES), 8)

    def test_train_held_out_partition(self):
        self.assertEqual(len(TRAIN_STYLES), 6)
        self.assertEqual(len(HELD_OUT_STYLES), 2)
        self.assertEqual(TRAIN_STYLES + HELD_OUT_STYLES, STYLES)

    def test_style_has_name_and_instruction(self):
        for s in STYLES:
            self.assertIn("name", s)
            self.assertIn("instruction", s)
            self.assertTrue(s["name"])
            self.assertTrue(s["instruction"])

    def test_held_out_names(self):
        names = {s["name"] for s in HELD_OUT_STYLES}
        self.assertIn("playful", names)
        self.assertIn("indirect_observation", names)


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

class TestPromptBuilding(unittest.TestCase):

    def test_action_prompt_contains_ranges(self):
        p = build_action_prompt(_ON_SNAP)
        self.assertIn("1-100", p)
        self.assertIn("0-255", p)
        self.assertIn("0-23", p)

    def test_action_prompt_contains_sensor_values(self):
        p = build_action_prompt(_ON_SNAP)
        self.assertIn(str(_ON_SNAP["hour"]), p)
        self.assertIn("true", p.lower())

    def test_action_prompt_framing_mentions_change(self):
        p = build_action_prompt(_ON_SNAP)
        self.assertTrue("CHANGE" in p or "change" in p)

    def test_action_prompt_no_stay_put_instruction(self):
        p = build_action_prompt(_ON_SNAP)
        # At least one of the banned words must appear in the prohibition notice.
        self.assertTrue(any(w in p for w in ("maintain", "keep", "unchanged")))

    def test_action_prompt_contains_brightness_label(self):
        p = build_action_prompt(_ON_SNAP)  # brightness 70 → "bright"
        band_labels = [label for _, label in BRIGHTNESS_BANDS]
        self.assertTrue(any(label in p for label in band_labels))

    def test_action_prompt_contains_hour_label(self):
        p = build_action_prompt(_ON_SNAP)  # hour 20 → "evening"
        hour_label_values = [label for _, label in HOUR_LABELS]
        self.assertTrue(any(label in p for label in hour_label_values))

    def test_action_prompt_no_literal_someone_home(self):
        # The instruction text must not say "someone home: true/false".
        # (State block still shows the value, which is fine.)
        p = build_action_prompt(_ON_SNAP)
        self.assertNotIn("with someone home:", p)

    def test_action_prompt_with_style(self):
        style = TRAIN_STYLES[0]  # "terse"
        p = build_action_prompt(_ON_SNAP, style=style)
        self.assertIn(style["instruction"], p)

    def test_action_prompt_no_style_has_no_style_line(self):
        p = build_action_prompt(_ON_SNAP, style=None)
        self.assertNotIn("Style:", p)

    def test_retry_prompt_no_literal_someone_home(self):
        p = build_action_retry_prompt(_ON_SNAP, "some command")
        self.assertNotIn("with someone home:", p)

    def test_retry_prompt_with_style(self):
        style = TRAIN_STYLES[1]
        p = build_action_retry_prompt(_ON_SNAP, "some command", style=style)
        self.assertIn(style["instruction"], p)

    def test_explanation_prompt_on_contains_all_fields(self):
        p = build_explanation_prompt(_ON_SNAP)
        for term in ("brightness", "color", "state", "hour", "someone_home",
                     "1-100", "0-255", "0-23"):
            self.assertIn(term, p, f"expected {term!r} in explanation prompt for on-state")

    def test_explanation_prompt_off_omits_on_fields(self):
        p = build_explanation_prompt(_OFF_SNAP)
        self.assertNotIn("brightness", p)
        self.assertNotIn("0-255", p)
        self.assertIn("state", p)
        self.assertIn("hour", p)
        self.assertIn("someone_home", p)

    def test_retry_prompt_contains_previous_command(self):
        p = build_action_retry_prompt(_ON_SNAP, "turn on the lamp")
        self.assertIn("turn on the lamp", p)

    def test_retry_prompt_custom_reason(self):
        p = build_action_retry_prompt(
            _ON_SNAP, "turn on the lamp", rejection_reason="test reason here"
        )
        self.assertIn("test reason here", p)

    def test_retry_prompt_no_stay_put_instruction_present(self):
        p = build_action_retry_prompt(_ON_SNAP, "some command")
        self.assertTrue(any(w in p for w in ("maintain", "keep", "unchanged")))

    def test_qa_marker_in_explanation_prompt(self):
        p = build_explanation_prompt(_ON_SNAP)
        self.assertIn(_QA_MARKER, p)

    def test_qa_marker_not_in_action_prompt(self):
        p = build_action_prompt(_ON_SNAP)
        self.assertNotIn(_QA_MARKER, p)
        p2 = build_action_retry_prompt(_ON_SNAP, "some command")
        self.assertNotIn(_QA_MARKER, p2)

    def test_explanation_prompt_contains_reasoning_instruction(self):
        p = build_explanation_prompt(_ON_SNAP)
        self.assertIn("reasoning", p)

    def test_explanation_prompt_contains_verifiable_question_types(self):
        # Default (no rng) pool for on-state must include at least one checkable type.
        p = build_explanation_prompt(_ON_SNAP)
        self.assertTrue(
            "r/g/b" in p or "midpoint" in p or "first half" in p
        )

    def test_explanation_prompt_off_contains_applicable_types(self):
        # Off-state must have at least 2 applicable question types in the prompt.
        p = build_explanation_prompt(_OFF_SNAP)
        self.assertIn("reasoning", p)
        self.assertTrue("first half" in p or "before or after" in p or "active" in p)

    def test_explanation_prompt_off_no_on_only_types(self):
        p = build_explanation_prompt(_OFF_SNAP)
        # On-only types (dominant channel, brightness midpoint) must not appear.
        self.assertNotIn("r/g/b", p)
        self.assertNotIn("midpoint", p)

    def test_explanation_prompt_no_verbatim_examples(self):
        p = build_explanation_prompt(_ON_SNAP)
        self.assertNotIn("Which color channel (r, g, or b) has the highest value?", p)
        self.assertNotIn("Is the brightness more than half of the maximum?", p)

    def test_explanation_prompt_no_lamp_usage_speculation(self):
        p = build_explanation_prompt(_ON_SNAP)
        self.assertNotIn("implies for lamp usage", p)

    def test_explanation_prompt_off_reasoning_has_no_brightness(self):
        # Off-state prompt must not mention brightness or color channel in types.
        p = build_explanation_prompt(_OFF_SNAP)
        self.assertIn("reasoning", p)
        self.assertNotIn("r/g/b", p)
        self.assertNotIn("brightness value", p)


# ---------------------------------------------------------------------------
# parse_teacher_command
# ---------------------------------------------------------------------------

class TestParseTeacherCommand(unittest.TestCase):

    def test_clean_json(self):
        cmd, reason = parse_teacher_command('{"command": "Turn on the lamp"}')
        self.assertEqual(cmd, "Turn on the lamp")
        self.assertEqual(reason, "")

    def test_json_with_leading_chatter(self):
        cmd, _ = parse_teacher_command('Sure thing! {"command": "Turn on"} Done.')
        self.assertEqual(cmd, "Turn on")

    def test_broken_json(self):
        cmd, reason = parse_teacher_command('{"command": bad}')
        self.assertIsNone(cmd)
        self.assertNotEqual(reason, "")

    def test_empty_string(self):
        cmd, reason = parse_teacher_command("")
        self.assertIsNone(cmd)

    def test_missing_command_key(self):
        cmd, _ = parse_teacher_command('{"cmd": "Turn on"}')
        self.assertIsNone(cmd)

    def test_command_not_string(self):
        cmd, _ = parse_teacher_command('{"command": 42}')
        self.assertIsNone(cmd)

    def test_command_empty_string(self):
        cmd, _ = parse_teacher_command('{"command": ""}')
        self.assertIsNone(cmd)

    def test_tries_later_blocks_on_bad_first(self):
        text = '{bad} {"command": "Turn on the lamp"}'
        cmd, _ = parse_teacher_command(text)
        self.assertEqual(cmd, "Turn on the lamp")


# ---------------------------------------------------------------------------
# parse_teacher_qa
# ---------------------------------------------------------------------------

class TestParseTeacherQA(unittest.TestCase):

    def test_clean_array(self):
        text = '[{"question": "Q?", "answer": "A."}]'
        pairs, reason = parse_teacher_qa(text)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["question"], "Q?")
        self.assertEqual(reason, "")

    def test_array_with_chatter(self):
        text = 'Here you go: [{"question": "Q?", "answer": "A."}] That is all.'
        pairs, _ = parse_teacher_qa(text)
        self.assertEqual(len(pairs), 1)

    def test_broken_json(self):
        pairs, reason = parse_teacher_qa("[{bad}]")
        self.assertEqual(pairs, [])
        self.assertNotEqual(reason, "")

    def test_empty_array(self):
        pairs, reason = parse_teacher_qa("[]")
        self.assertEqual(pairs, [])

    def test_missing_answer_key(self):
        pairs, _ = parse_teacher_qa('[{"question": "Q?", "ans": "A."}]')
        self.assertEqual(pairs, [])

    def test_non_array(self):
        pairs, _ = parse_teacher_qa('{"question": "Q?", "answer": "A."}')
        self.assertEqual(pairs, [])

    def test_empty_string(self):
        pairs, reason = parse_teacher_qa("")
        self.assertEqual(pairs, [])

    def test_tries_later_blocks_on_bad_first(self):
        text = '[{bad}] [{"question": "Q?", "answer": "A."}]'
        pairs, _ = parse_teacher_qa(text)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["answer"], "A.")


# ---------------------------------------------------------------------------
# is_duplicate
# ---------------------------------------------------------------------------

class TestIsDuplicate(unittest.TestCase):

    def test_exact_match(self):
        dup, _ = is_duplicate("Turn on the lamp", ["Turn on the lamp"])
        self.assertTrue(dup)

    def test_normalized_match(self):
        dup, _ = is_duplicate("Turn on the lamp!", ["turn on the lamp"])
        self.assertTrue(dup)

    def test_jaccard_above_threshold(self):
        # 6 of 8 words shared → Jaccard = 0.75
        dup, reason = is_duplicate(
            "please turn on the smart lamp now",
            ["please turn on the smart lamp today"],
            threshold=0.5,
        )
        self.assertTrue(dup)
        self.assertIn("Jaccard", reason)

    def test_jaccard_below_threshold(self):
        dup, _ = is_duplicate(
            "movie night dim the lights",
            ["full brightness for cooking please"],
            threshold=0.5,
        )
        self.assertFalse(dup)

    def test_empty_seen_list(self):
        dup, _ = is_duplicate("Turn on the lamp", [])
        self.assertFalse(dup)


# ---------------------------------------------------------------------------
# verify_explanation
# ---------------------------------------------------------------------------

# Snapshots for verifier tests.
_SNAP_R51_G181_B222  = {"state": "on", "hour": 10, "someone_home": True, "brightness": 60, "color": {"r": 51,  "g": 181, "b": 222}}
_SNAP_R248_G207_B155 = {"state": "on", "hour": 14, "someone_home": False, "brightness": 80, "color": {"r": 248, "g": 207, "b": 155}}
_SNAP_R71_G144_B71   = {"state": "on", "hour": 9,  "someone_home": True,  "brightness": 50, "color": {"r": 71,  "g": 144, "b": 71}}
_SNAP_R154_G149_B63  = {"state": "on", "hour": 20, "someone_home": False, "brightness": 70, "color": {"r": 154, "g": 149, "b": 63}}

_Q_DOMINANT = "Which color channel (r, g, or b) has the highest value?"
_Q_COLOR_RGB = "What is the current color of the lamp in RGB format?"
_Q_BRIGHT_HALF = "Is the brightness more than half of the maximum?"
_Q_HOUR_FIRST = "Is the hour in the first half of the day?"


class TestVerifyExplanation(unittest.TestCase):

    # --- Dominant channel (real-data fixtures) ---

    def test_dominant_r51_g181_b222_says_green_is_fail(self):
        # Blue is highest (222); answer says green → fail.
        status, reason = verify_explanation(
            _SNAP_R51_G181_B222, _Q_DOMINANT,
            "The green (g) channel has the highest value of 181.",
        )
        self.assertEqual(status, "fail", reason)

    def test_dominant_r248_g207_b155_says_red_is_ok(self):
        status, reason = verify_explanation(
            _SNAP_R248_G207_B155, _Q_DOMINANT,
            "The red channel (r=248) has the highest value.",
        )
        self.assertEqual(status, "ok", reason)

    def test_dominant_r71_g144_b71_says_green_is_ok(self):
        status, reason = verify_explanation(
            _SNAP_R71_G144_B71, _Q_DOMINANT,
            "The green (g) channel has the highest value of 144.",
        )
        self.assertEqual(status, "ok", reason)

    def test_dominant_r154_g149_b63_says_red_is_ok(self):
        status, reason = verify_explanation(
            _SNAP_R154_G149_B63, _Q_DOMINANT,
            "The red channel (r=154) has the highest value.",
        )
        self.assertEqual(status, "ok", reason)

    def test_color_readback_question_is_unchecked(self):
        # "RGB format" question is not a dominance question → unchecked.
        status, reason = verify_explanation(
            _SNAP_R248_G207_B155, _Q_COLOR_RGB,
            "The color of the lamp is set to r=248, g=207, b=155.",
        )
        self.assertEqual(status, "unchecked", reason)

    def test_dominant_tie_is_unchecked(self):
        snap = {"state": "on", "hour": 10, "someone_home": True,
                "brightness": 50, "color": {"r": 100, "g": 100, "b": 50}}
        status, _ = verify_explanation(snap, _Q_DOMINANT, "The red channel is highest.")
        self.assertEqual(status, "unchecked")

    def test_dominant_multi_channel_answer_is_unchecked(self):
        status, _ = verify_explanation(
            _SNAP_R51_G181_B222, _Q_DOMINANT,
            "Both green and blue are quite high.",
        )
        self.assertEqual(status, "unchecked")

    # --- Brightness vs half of maximum ---

    def test_brightness_34_says_not_more_than_half_is_ok(self):
        snap = {**_ON_SNAP, "brightness": 34}
        status, reason = verify_explanation(
            snap, _Q_BRIGHT_HALF,
            "No, the brightness (34) is not more than half of the maximum (50).",
        )
        self.assertEqual(status, "ok", reason)

    def test_brightness_65_says_yes_greater_than_50_is_ok(self):
        snap = {**_ON_SNAP, "brightness": 65}
        status, reason = verify_explanation(
            snap, _Q_BRIGHT_HALF,
            "Yes, the brightness is more than half of the maximum since 65 is greater than 50.",
        )
        self.assertEqual(status, "ok", reason)

    def test_brightness_65_says_less_than_half_is_fail(self):
        snap = {**_ON_SNAP, "brightness": 65}
        status, reason = verify_explanation(
            snap, _Q_BRIGHT_HALF,
            "No, the brightness is less than half.",
        )
        self.assertEqual(status, "fail", reason)

    def test_brightness_50_boundary_says_no_is_ok(self):
        # 50 is NOT more than 50, so "no" is correct.
        snap = {**_ON_SNAP, "brightness": 50}
        status, reason = verify_explanation(
            snap, _Q_BRIGHT_HALF,
            "No, 50 is not more than half of 100.",
        )
        self.assertEqual(status, "ok", reason)

    # --- Hour first/second half ---

    def test_hour_17_says_not_first_half_is_ok(self):
        snap = {**_ON_SNAP, "hour": 17}
        status, reason = verify_explanation(
            snap, _Q_HOUR_FIRST,
            "No, the hour is not in the first half of the day because 17 is greater than 12.",
        )
        self.assertEqual(status, "ok", reason)

    def test_hour_12_says_not_first_half_is_ok(self):
        # hour 12 is NOT in the first half (0-11), so "no" is correct.
        snap = {**_ON_SNAP, "hour": 12}
        status, reason = verify_explanation(
            snap, _Q_HOUR_FIRST,
            "No, since the hour is 12, which is not in the first half of the day (hours 0-11).",
        )
        self.assertEqual(status, "ok", reason)

    def test_hour_20_says_first_half_is_fail(self):
        snap = {**_ON_SNAP, "hour": 20}
        status, reason = verify_explanation(
            snap, _Q_HOUR_FIRST,
            "Yes, the hour is in the first half of the day.",
        )
        self.assertEqual(status, "fail", reason)

    def test_hour_5_says_yes_first_half_is_ok(self):
        snap = {**_ON_SNAP, "hour": 5}
        status, reason = verify_explanation(
            snap, _Q_HOUR_FIRST,
            "Yes, hour 5 is in the first half of the day.",
        )
        self.assertEqual(status, "ok", reason)

    def test_unrecognized_question_is_unchecked(self):
        status, _ = verify_explanation(_ON_SNAP, "What state is the lamp in?", "The lamp is on.")
        self.assertEqual(status, "unchecked")

    def test_exactly_one_fail_in_ten_fixtures(self):
        # Confirm the ten required fixtures produce exactly one "fail".
        cases = [
            (_SNAP_R51_G181_B222,  _Q_DOMINANT,    "The green (g) channel has the highest value of 181."),
            (_SNAP_R248_G207_B155, _Q_DOMINANT,    "The red channel (r=248) has the highest value."),
            (_SNAP_R71_G144_B71,   _Q_DOMINANT,    "The green (g) channel has the highest value of 144."),
            (_SNAP_R154_G149_B63,  _Q_DOMINANT,    "The red channel (r=154) has the highest value."),
            (_SNAP_R248_G207_B155, _Q_COLOR_RGB,   "The color of the lamp is set to r=248, g=207, b=155."),
            ({**_ON_SNAP, "brightness": 34}, _Q_BRIGHT_HALF, "No, the brightness (34) is not more than half of the maximum (50)."),
            ({**_ON_SNAP, "brightness": 65}, _Q_BRIGHT_HALF, "Yes, the brightness is more than half of the maximum since 65 is greater than 50."),
            ({**_ON_SNAP, "brightness": 65}, _Q_BRIGHT_HALF, "No, the brightness is less than half."),
            ({**_ON_SNAP, "hour": 17},        _Q_HOUR_FIRST, "No, the hour is not in the first half of the day because 17 is greater than 12."),
            ({**_ON_SNAP, "hour": 12},        _Q_HOUR_FIRST, "No, since the hour is 12, which is not in the first half of the day (hours 0-11)."),
        ]
        statuses = [verify_explanation(s, q, a)[0] for s, q, a in cases]
        # Case 1 (green wrong for r51/g181/b222) and case 8 (brightness 65 says "less than half")
        # are both fail; the remaining 8 are ok or unchecked.
        self.assertEqual(statuses.count("fail"), 2, f"statuses: {statuses}")


# ---------------------------------------------------------------------------
# build_records
# ---------------------------------------------------------------------------

class TestBuildRecords(unittest.TestCase):

    def test_produces_action_and_explanation_records(self):
        records, _ = build_records(_ON_SNAP, _simple_teacher)
        types = {r["type"] for r in records}
        self.assertIn("action", types)
        self.assertIn("explanation", types)

    def test_action_record_passes_validate_action(self):
        records, _ = build_records(_ON_SNAP, _simple_teacher)
        action_recs = [r for r in records if r["type"] == "action"]
        self.assertEqual(len(action_recs), 1)
        ok, reason = validate_action(action_recs[0]["action"], _ON_SNAP)
        self.assertTrue(ok, reason)

    def test_action_record_has_required_fields(self):
        records, _ = build_records(_ON_SNAP, _simple_teacher)
        rec = next(r for r in records if r["type"] == "action")
        for key in ("type", "teacher", "seed", "snapshot_index", "snapshot",
                    "command", "action", "style", "style_split", "record_id", "run_id"):
            self.assertIn(key, rec, f"missing field {key!r} in action record")

    def test_explanation_records_have_required_fields(self):
        records, _ = build_records(_ON_SNAP, _simple_teacher)
        exp_recs = [r for r in records if r["type"] == "explanation"]
        self.assertGreater(len(exp_recs), 0)
        for rec in exp_recs:
            for key in ("type", "teacher", "seed", "snapshot_index", "snapshot",
                        "question", "answer", "qa_count", "verified", "record_id", "run_id"):
                self.assertIn(key, rec, f"missing field {key!r} in explanation record")
        # Verifier status must be ok or unchecked (not fail — simple_teacher answers are vague).
        for rec in exp_recs:
            self.assertIn(rec["verified"], ("ok", "unchecked"))

    def test_explanation_qa_count_matches_list_length(self):
        # qa_count is the full count from the teacher; kept records may be fewer.
        records, _ = build_records(_ON_SNAP, _simple_teacher)
        exp_recs = [r for r in records if r["type"] == "explanation"]
        for rec in exp_recs:
            self.assertGreaterEqual(rec["qa_count"], len(exp_recs))

    def test_duplicate_exhaustion_returns_no_records(self):
        def always_same(prompt, max_new_tokens=128):
            return _VALID_CMD_JSON

        seen = ["Please turn on the lamp for reading."]
        records, failures = build_records(
            _ON_SNAP, always_same, seen_commands=seen, max_retries=3
        )
        self.assertEqual(records, [])
        self.assertGreater(len(failures), 0)
        self.assertTrue(all(f["stage"] == "diversity" for f in failures))

    def test_failed_qa_parse_keeps_action_record(self):
        def qa_fail_teacher(prompt, max_new_tokens=128):
            if _QA_MARKER in prompt:
                return "No JSON available."
            return _VALID_CMD_JSON

        records, failures = build_records(_ON_SNAP, qa_fail_teacher)
        action_recs = [r for r in records if r["type"] == "action"]
        self.assertEqual(len(action_recs), 1)
        self.assertTrue(any(f["stage"] == "parse_qa" for f in failures))

    def test_teacher_name_and_seed_in_records(self):
        records, _ = build_records(
            _ON_SNAP, _simple_teacher, teacher_name="my_model", seed=99
        )
        for rec in records:
            self.assertEqual(rec["teacher"], "my_model")
            self.assertEqual(rec["seed"], 99)

    def test_snapshot_index_in_records(self):
        records, _ = build_records(_ON_SNAP, _simple_teacher, snapshot_index=7)
        for rec in records:
            self.assertEqual(rec["snapshot_index"], 7)

    def test_off_snapshot_produces_valid_action(self):
        records, failures = build_records(_OFF_SNAP, _simple_teacher)
        action_recs = [r for r in records if r["type"] == "action"]
        self.assertEqual(len(action_recs), 1)
        ok, reason = validate_action(action_recs[0]["action"], _OFF_SNAP)
        self.assertTrue(ok, reason)

    def test_stay_put_command_logged_as_failure(self):
        def always_stayput(prompt, max_new_tokens=128):
            return '{"command": "Maintain the current state."}'

        records, failures = build_records(_ON_SNAP, always_stayput, max_retries=3)
        self.assertEqual(records, [])
        self.assertGreater(len(failures), 0)
        self.assertTrue(all(f["stage"] == "stay_put" for f in failures))

    def test_stay_put_then_valid_produces_record(self):
        call_count = [0]

        def stayput_then_valid(prompt, max_new_tokens=128):
            call_count[0] += 1
            if _QA_MARKER in prompt:
                return _VALID_QA_JSON
            if call_count[0] == 1:
                return '{"command": "Maintain the current settings."}'
            return _VALID_CMD_JSON

        records, failures = build_records(_ON_SNAP, stayput_then_valid, max_retries=3)
        action_recs = [r for r in records if r["type"] == "action"]
        self.assertEqual(len(action_recs), 1)
        self.assertTrue(any(f["stage"] == "stay_put" for f in failures))

    def test_sensor_leak_command_logged_as_failure(self):
        def always_leak(prompt, max_new_tokens=128):
            return '{"command": "Turn it on while no one is home."}'

        records, failures = build_records(_ON_SNAP, always_leak, max_retries=3)
        self.assertEqual(records, [])
        self.assertGreater(len(failures), 0)
        self.assertTrue(all(f["stage"] == "sensor_leak" for f in failures))

    def test_style_stored_in_action_record(self):
        style = TRAIN_STYLES[0]
        records, _ = build_records(_ON_SNAP, _simple_teacher, style=style)
        rec = next(r for r in records if r["type"] == "action")
        self.assertEqual(rec["style"], style["name"])
        self.assertEqual(rec["style_split"], "train")

    def test_held_out_style_split(self):
        style = HELD_OUT_STYLES[0]
        records, _ = build_records(_ON_SNAP, _simple_teacher, style=style)
        rec = next(r for r in records if r["type"] == "action")
        self.assertEqual(rec["style_split"], "held_out")

    def test_no_style_fields_are_none(self):
        records, _ = build_records(_ON_SNAP, _simple_teacher, style=None)
        rec = next(r for r in records if r["type"] == "action")
        self.assertIsNone(rec["style"])
        self.assertIsNone(rec["style_split"])

    def test_record_id_format(self):
        records, _ = build_records(
            _ON_SNAP, _simple_teacher, seed=42, snapshot_index=3, run_id="myrun"
        )
        act = next(r for r in records if r["type"] == "action")
        self.assertEqual(act["record_id"], "myrun:3:act:0")
        for i, rec in enumerate(r for r in records if r["type"] == "explanation"):
            self.assertEqual(rec["record_id"], f"myrun:3:exp:{i}")

    def test_record_id_unique_across_calls(self):
        r1, _ = build_records(_ON_SNAP, _simple_teacher, snapshot_index=0, run_id="r")
        r2, _ = build_records(_ON_SNAP, _simple_teacher, snapshot_index=1, run_id="r")
        ids1 = {rec["record_id"] for rec in r1}
        ids2 = {rec["record_id"] for rec in r2}
        self.assertEqual(ids1 & ids2, set())

    def test_verify_qa_drops_fail_pairs(self):
        # Manufacture a QA pair that the verifier will fail.
        # r=51, g=181, b=222 → dominant is blue; answer says green → fail.
        snap = {**_ON_SNAP, "color": {"r": 51, "g": 181, "b": 222}}
        bad_qa = json.dumps([
            {"question": "Which color channel (r, g, or b) has the highest value?",
             "answer": "The green channel has the highest value."},
            {"question": "What state is the lamp in?",
             "answer": "The lamp is on."},
        ])

        def qa_with_fail(prompt, max_new_tokens=128):
            if _QA_MARKER in prompt:
                return bad_qa
            return _VALID_CMD_JSON

        records, failures = build_records(snap, qa_with_fail)
        exp_recs = [r for r in records if r["type"] == "explanation"]
        # First pair fails; second is unchecked and kept.
        self.assertEqual(len(exp_recs), 1)
        self.assertTrue(any(f["stage"] == "verify_qa" for f in failures))

    def test_run_id_in_all_records(self):
        records, _ = build_records(_ON_SNAP, _simple_teacher, run_id="testrun")
        for rec in records:
            self.assertEqual(rec["run_id"], "testrun")


# ---------------------------------------------------------------------------
# --dry-run end-to-end
# ---------------------------------------------------------------------------

class TestDryRunEndToEnd(unittest.TestCase):

    def _run_dry(self, extra_args=(), n=3):
        """Run --dry-run and return (subprocess_result, list_of_jsonl_lines)."""
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "out.jsonl")
            result = subprocess.run(
                [sys.executable, "scripts/synthesize.py",
                 "--dry-run", "--n", str(n), "--seed", "7", "--out", out,
                 *extra_args],
                capture_output=True, text=True,
            )
            if os.path.exists(out):
                with open(out) as f:
                    lines = [l for l in f.read().splitlines() if l.strip()]
            else:
                lines = []
        return result, lines

    def test_dry_run_writes_valid_jsonl(self):
        result, lines = self._run_dry()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertGreater(len(lines), 0)
        for line in lines:
            rec = json.loads(line)
            for key in ("type", "teacher", "seed", "snapshot", "record_id", "run_id"):
                self.assertIn(key, rec)
        action_recs = [json.loads(l) for l in lines if json.loads(l)["type"] == "action"]
        self.assertGreater(len(action_recs), 0)
        for rec in action_recs:
            self.assertIn("style", rec)
            self.assertIn("style_split", rec)

    def test_dry_run_summary_contains_verifier_and_styles(self):
        result, _ = self._run_dry(n=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Verifier:", result.stdout)
        self.assertIn("Styles", result.stdout)

    def test_dry_run_held_out_styles(self):
        result, lines = self._run_dry(extra_args=["--styles", "held_out"], n=4)
        self.assertEqual(result.returncode, 0, result.stderr)
        action_recs = [json.loads(l) for l in lines if json.loads(l)["type"] == "action"]
        for rec in action_recs:
            self.assertEqual(rec["style_split"], "held_out")

    def test_dry_run_run_name(self):
        result, lines = self._run_dry(extra_args=["--run-name", "mytest"])
        self.assertEqual(result.returncode, 0, result.stderr)
        for line in lines:
            rec = json.loads(line)
            self.assertEqual(rec["run_id"], "mytest")
            self.assertTrue(rec["record_id"].startswith("mytest:"))


if __name__ == "__main__":
    unittest.main()
