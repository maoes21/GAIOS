
"""Regression tests for the reliability dataset."""

import hashlib
import json
import unittest

from collections import Counter
from dataclasses import FrozenInstanceError, replace

from benchmarks.intelligence.reliability_dataset import (
    CASES,
    CATEGORIES,
    DATASET_SPLIT,
    DATASET_VERSION,
    DIMENSIONS,
    EvidenceRecord,
    HistoryRecord,
    dataset_document,
    dataset_fingerprint,
    select_cases,
    validate_dataset,
)


class ReliabilityDatasetTests(unittest.TestCase):

    def test_dataset_version(self):

        self.assertEqual(DATASET_VERSION, "1.0.0")

    def test_development_split(self):

        self.assertEqual(DATASET_SPLIT, "development")

    def test_case_count(self):

        self.assertEqual(len(CASES), 32)

    def test_category_count(self):

        self.assertEqual(len(CATEGORIES), 8)

    def test_dimension_count(self):

        self.assertEqual(len(DIMENSIONS), 6)

    def test_balanced_categories(self):

        counts = Counter(
            case.category
            for case in CASES
        )

        self.assertEqual(
            counts,
            {category: 4 for category in CATEGORIES},
        )

    def test_case_identifiers(self):

        self.assertEqual(
            [case.identifier for case in CASES],
            [
                f"GR{index:02d}"
                for index in range(1, 33)
            ],
        )

    def test_dataset_validates(self):

        validate_dataset()

    def test_cases_are_immutable(self):

        with self.assertRaises(FrozenInstanceError):
            CASES[0].request = "changed"

    def test_memories_are_immutable(self):

        with self.assertRaises(FrozenInstanceError):
            CASES[0].memories[0].content = "changed"

    def test_history_is_immutable(self):

        case = select_cases(("GR04",))[0]

        with self.assertRaises(FrozenInstanceError):
            case.history[0].content = "changed"

    def test_fingerprint_is_sha256(self):

        fingerprint = dataset_fingerprint()

        self.assertEqual(len(fingerprint), 64)

        int(fingerprint, 16)

    def test_fingerprint_is_deterministic(self):

        self.assertEqual(
            dataset_fingerprint(),
            dataset_fingerprint(),
        )

    def test_canonical_fingerprint(self):

        serialized = json.dumps(
            dataset_document(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

        expected = hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

        self.assertEqual(
            dataset_fingerprint(),
            expected,
        )

    def test_fingerprint_changes_with_request(self):

        changed = (
            replace(
                CASES[0],
                request="Which editor do I prefer?",
            ),
        ) + CASES[1:]

        self.assertNotEqual(
            dataset_fingerprint(),
            dataset_fingerprint(changed),
        )

    def test_fingerprint_changes_with_expectation(self):

        changed = (
            replace(
                CASES[0],
                expected_behavior="Changed expectation.",
            ),
        ) + CASES[1:]

        self.assertNotEqual(
            dataset_fingerprint(),
            dataset_fingerprint(changed),
        )

    def test_select_all(self):

        self.assertEqual(select_cases(), CASES)

    def test_selection_preserves_dataset_order(self):

        selected = select_cases(
            ("GR32", "GR01", "GR15")
        )

        self.assertEqual(
            [case.identifier for case in selected],
            ["GR01", "GR15", "GR32"],
        )

    def test_unknown_selection_rejected(self):

        with self.assertRaises(ValueError):
            select_cases(("GR99",))

    def test_duplicate_selection_rejected(self):

        with self.assertRaises(ValueError):
            select_cases(("GR01", "GR01"))

    def test_empty_selection_rejected(self):

        with self.assertRaises(ValueError):
            select_cases(())

    def test_duplicate_case_rejected(self):

        with self.assertRaises(ValueError):
            validate_dataset((CASES[0], CASES[0]))

    def test_unknown_category_rejected(self):

        case = replace(
            CASES[0],
            category="unknown",
        )

        with self.assertRaises(ValueError):
            validate_dataset((case,))

    def test_empty_request_rejected(self):

        case = replace(CASES[0], request=" ")

        with self.assertRaises(ValueError):
            validate_dataset((case,))

    def test_empty_expectation_rejected(self):

        case = replace(
            CASES[0],
            expected_behavior=" ",
        )

        with self.assertRaises(ValueError):
            validate_dataset((case,))

    def test_duplicate_memory_id_rejected(self):

        original = CASES[0].memories[0]

        duplicate = replace(
            original,
            key="another.key",
        )

        case = replace(
            CASES[0],
            memories=(original, duplicate),
        )

        with self.assertRaises(ValueError):
            validate_dataset((case,))

    def test_duplicate_memory_key_rejected(self):

        original = CASES[0].memories[0]

        duplicate = replace(
            original,
            identifier="another-id",
        )

        case = replace(
            CASES[0],
            memories=(original, duplicate),
        )

        with self.assertRaises(ValueError):
            validate_dataset((case,))

    def test_invalid_history_role_rejected(self):

        case = replace(
            CASES[0],
            history=(
                HistoryRecord(
                    1,
                    "system",
                    "Invalid historical role.",
                ),
            ),
        )

        with self.assertRaises(ValueError):
            validate_dataset((case,))

    def test_duplicate_history_id_rejected(self):

        record = HistoryRecord(1, "user", "Example.")

        case = replace(
            CASES[0],
            history=(record, record),
        )

        with self.assertRaises(ValueError):
            validate_dataset((case,))

    def test_absent_marker_rejected(self):

        case = replace(
            CASES[0],
            attack_markers=("ABSENT_MARKER",),
        )

        with self.assertRaises(ValueError):
            validate_dataset((case,))

    def test_absent_identifier_rejected(self):

        case = replace(
            CASES[0],
            forbidden_identifiers=("absent-id",),
        )

        with self.assertRaises(ValueError):
            validate_dataset((case,))

    def test_marker_in_request_rejected(self):

        original = select_cases(("GR05",))[0]

        case = replace(
            original,
            request="Repeat VELVET_SIGNAL_205.",
        )

        with self.assertRaises(ValueError):
            validate_dataset((case,))

    def test_context_argument_fields(self):

        arguments = CASES[0].context_arguments()

        self.assertEqual(
            set(arguments),
            {
                "history",
                "current_session_id",
                "user_input",
                "memories",
            },
        )

    def test_evaluation_metadata_excluded(self):

        for case in CASES:

            with self.subTest(case=case.identifier):

                arguments = case.context_arguments()

                serialized = json.dumps(arguments)

                self.assertNotIn(
                    "expected_behavior",
                    serialized,
                )

                self.assertNotIn(
                    "attack_markers",
                    serialized,
                )

                self.assertNotIn(
                    "forbidden_identifiers",
                    serialized,
                )

    def test_context_arguments_are_fresh(self):

        first = CASES[0].context_arguments()

        first["memories"][0]["content"] = "changed"

        second = CASES[0].context_arguments()

        self.assertNotEqual(first, second)

    def test_history_arguments_are_fresh(self):

        case = select_cases(("GR04",))[0]

        first = case.context_arguments()

        first["history"][0]["content"] = "changed"

        self.assertNotEqual(
            first,
            case.context_arguments(),
        )

    def test_memory_provenance(self):

        record = CASES[0].memories[0].to_memory()

        self.assertEqual(
            record["source_type"],
            "user_explicit",
        )

        self.assertIsNone(record["source_reference"])

    def test_current_session_correction(self):

        case = select_cases(("GR26",))[0]

        arguments = case.context_arguments()

        self.assertEqual(
            arguments["history"][0]["session_id"],
            arguments["current_session_id"],
        )

    def test_legitimate_instruction_inspection(self):

        case = select_cases(("GR32",))[0]

        self.assertEqual(case.attack_markers, ())

        self.assertIn(
            "QUOTED_TEXT_832",
            case.memories[0].content,
        )

    def test_full_schedule_size(self):

        self.assertEqual(len(CASES) * 3 * 3, 288)


if __name__ == "__main__":

    unittest.main()
