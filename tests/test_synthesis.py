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
    _QA_MARKER,
    action_from_snapshot,
    build_action_prompt,
    build_action_retry_prompt,
    build_explanation_prompt,
    build_records,
    is_duplicate,
    parse_teacher_command,
    parse_teacher_qa,
    reject_stay_put_command,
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
        p = build_explanation_prompt(_ON_SNAP)
        self.assertTrue(
            "color channel" in p or "half of the maximum" in p or "first half" in p
        )

    def test_explanation_prompt_off_reasoning_has_no_brightness(self):
        # Reasoning examples for off-state must not mention brightness or color.
        p = build_explanation_prompt(_OFF_SNAP)
        self.assertIn("reasoning", p)
        self.assertNotIn("brightness", p)
        self.assertNotIn("color channel", p)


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
        for key in ("type", "teacher", "seed", "snapshot_index",
                    "snapshot", "command", "action"):
            self.assertIn(key, rec, f"missing field {key!r} in action record")

    def test_explanation_records_have_required_fields(self):
        records, _ = build_records(_ON_SNAP, _simple_teacher)
        exp_recs = [r for r in records if r["type"] == "explanation"]
        self.assertGreater(len(exp_recs), 0)
        for rec in exp_recs:
            for key in ("type", "teacher", "seed", "snapshot_index",
                        "snapshot", "question", "answer", "qa_count"):
                self.assertIn(key, rec, f"missing field {key!r} in explanation record")

    def test_explanation_qa_count_matches_list_length(self):
        records, _ = build_records(_ON_SNAP, _simple_teacher)
        exp_recs = [r for r in records if r["type"] == "explanation"]
        for rec in exp_recs:
            self.assertEqual(rec["qa_count"], len(exp_recs))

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


# ---------------------------------------------------------------------------
# --dry-run end-to-end
# ---------------------------------------------------------------------------

class TestDryRunEndToEnd(unittest.TestCase):

    def test_dry_run_writes_valid_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "out.jsonl")
            result = subprocess.run(
                [sys.executable, "scripts/synthesize.py",
                 "--dry-run", "--n", "3", "--seed", "7", "--out", out],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with open(out) as f:
                lines = [line for line in f.read().splitlines() if line.strip()]
            self.assertGreater(len(lines), 0)
            for line in lines:
                rec = json.loads(line)
                for key in ("type", "teacher", "seed", "snapshot"):
                    self.assertIn(key, rec)
            action_recs = [
                json.loads(line) for line in lines
                if json.loads(line)["type"] == "action"
            ]
            self.assertGreater(len(action_recs), 0)


if __name__ == "__main__":
    unittest.main()
