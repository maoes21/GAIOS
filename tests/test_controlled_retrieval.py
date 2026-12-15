
import copy
import json
import tempfile
import unittest

from pathlib import Path

from benchmarks.evidence_sufficiency import (
    AssessmentResult,
    EvidenceState,
)

from benchmarks.retrieval.dataset import (
    DatasetValidationError,
    dataset_fingerprint,
    load_dataset,
    select_cases,
    validate_dataset,
)

from benchmarks.retrieval.metrics import (
    evaluate_retrieval,
    evaluate_sufficiency,
    expected_assessment,
    nearest_rank_percentile,
    ranking_metrics,
    summarize_by_category,
    summarize_latency,
    summarize_retrieval,
    summarize_sufficiency,
)

from benchmarks.retrieval.schedule import (
    ExperimentConfiguration,
    build_schedule,
    rotate,
    stage_configurations,
)


class DatasetTests(unittest.TestCase):

    def setUp(self):

        self.dataset = load_dataset()

    def test_committed_dataset(self):

        self.assertEqual(
            len(self.dataset["memories"]),
            20,
        )

        self.assertEqual(
            len(self.dataset["cases"]),
            32,
        )

    def test_fingerprint_stable(self):

        self.assertEqual(
            dataset_fingerprint(self.dataset),
            dataset_fingerprint(
                copy.deepcopy(self.dataset)
            ),
        )

    def test_fingerprint_changes(self):

        changed = copy.deepcopy(self.dataset)

        changed["memories"][0]["content"] += (
            " Updated."
        )

        self.assertNotEqual(
            dataset_fingerprint(self.dataset),
            dataset_fingerprint(changed),
        )

    def test_fingerprint_length(self):

        self.assertRegex(
            dataset_fingerprint(self.dataset),
            r"^[0-9a-f]{64}$",
        )

    def test_duplicate_memory(self):

        self.dataset["memories"].append(
            self.dataset["memories"][0]
        )

        with self.assertRaises(
            DatasetValidationError
        ):

            validate_dataset(self.dataset)

    def test_duplicate_case(self):

        self.dataset["cases"].append(
            self.dataset["cases"][0]
        )

        with self.assertRaises(
            DatasetValidationError
        ):

            validate_dataset(self.dataset)

    def test_unknown_relevant_key(self):

        self.dataset["cases"][0][
            "relevant_keys"
        ].append("unknown.key")

        with self.assertRaises(
            DatasetValidationError
        ):

            validate_dataset(self.dataset)

    def test_supporting_subset(self):

        self.dataset["cases"][0][
            "supporting_keys"
        ] = ["hardware.cpu"]

        with self.assertRaises(
            DatasetValidationError
        ):

            validate_dataset(self.dataset)

    def test_invalid_state(self):

        self.dataset["cases"][0][
            "expected_state"
        ] = "unknown"

        with self.assertRaises(
            DatasetValidationError
        ):

            validate_dataset(self.dataset)

    def test_inconsistent_state(self):

        self.dataset["cases"][0][
            "expected_state"
        ] = "no_evidence"

        with self.assertRaises(
            DatasetValidationError
        ):

            validate_dataset(self.dataset)

    def test_unknown_field(self):

        self.dataset["extra"] = True

        with self.assertRaises(
            DatasetValidationError
        ):

            validate_dataset(self.dataset)

    def test_unsupported_split(self):

        self.dataset["split"] = "validation"

        with self.assertRaises(
            DatasetValidationError
        ):

            validate_dataset(self.dataset)

    def test_duplicate_json_field(self):

        with tempfile.TemporaryDirectory() as root:

            path = Path(root) / "dataset.json"

            path.write_text(
                '{"version":"1.0.0",'
                '"version":"1.0.0"}',
                encoding="utf-8",
            )

            with self.assertRaises(
                DatasetValidationError
            ):

                load_dataset(path)

    def test_nonfinite_json(self):

        with tempfile.TemporaryDirectory() as root:

            path = Path(root) / "dataset.json"

            path.write_text(
                '{"version":NaN}',
                encoding="utf-8",
            )

            with self.assertRaises(
                DatasetValidationError
            ):

                load_dataset(path)

    def test_select_cases(self):

        selected = select_cases(
            self.dataset,
            ["C02", "C01"],
        )

        self.assertEqual(
            [case["id"] for case in selected],
            ["C01", "C02"],
        )

    def test_unknown_selected_case(self):

        with self.assertRaises(
            DatasetValidationError
        ):

            select_cases(
                self.dataset,
                ["C99"],
            )

    def test_dataset_unchanged(self):

        before = copy.deepcopy(self.dataset)

        validate_dataset(self.dataset)
        dataset_fingerprint(self.dataset)

        self.assertEqual(
            self.dataset,
            before,
        )


class RetrievalMetricsTests(unittest.TestCase):

    def setUp(self):

        self.cases = {
            case["id"]: case
            for case in load_dataset()["cases"]
        }

    def test_perfect_retrieval(self):

        result = ranking_metrics(
            ["A", "B"],
            ["A", "B"],
        )

        self.assertEqual(result["recall"], 1.0)
        self.assertEqual(result["precision"], 1.0)
        self.assertTrue(result["top1"])
        self.assertTrue(
            result["complete_coverage"]
        )

    def test_partial_retrieval(self):

        result = ranking_metrics(
            ["A", "C"],
            ["A", "B"],
        )

        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["precision"], 0.5)
        self.assertFalse(
            result["complete_coverage"]
        )

    def test_reciprocal_rank(self):

        result = ranking_metrics(
            ["C", "B", "A"],
            ["A", "B"],
        )

        self.assertEqual(
            result["reciprocal_rank"],
            0.5,
        )

        self.assertFalse(result["top1"])

    def test_empty_positive(self):

        result = ranking_metrics([], ["A"])

        self.assertEqual(result["recall"], 0.0)
        self.assertIsNone(result["precision"])
        self.assertEqual(
            result["reciprocal_rank"],
            0.0,
        )
        self.assertFalse(result["top1"])

    def test_empty_negative(self):

        result = ranking_metrics([], [])

        self.assertIsNone(result["recall"])
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["top1"])

    def test_duplicate_ranked_keys(self):

        with self.assertRaises(ValueError):

            ranking_metrics(
                ["A", "A"],
                ["A"],
            )

    def test_relevance_not_sufficiency(self):

        result = evaluate_retrieval(
            self.cases["C17"],
            ["hardware.gpu"],
        )

        self.assertEqual(
            result["full"]["relevant"]["recall"],
            1.0,
        )

        self.assertIsNone(
            result["full"]["supporting"]["recall"]
        )

        self.assertEqual(
            result["non_supporting_relevant_keys"],
            ["hardware.gpu"],
        )

        self.assertEqual(
            result["irrelevant_keys"],
            [],
        )

    def test_false_positive(self):

        result = evaluate_retrieval(
            self.cases["C25"],
            ["hardware.gpu"],
        )

        self.assertTrue(
            result["false_positive_query"]
        )

    def test_true_negative(self):

        result = evaluate_retrieval(
            self.cases["C25"],
            [],
        )

        self.assertFalse(
            result["false_positive_query"]
        )

    def test_cutoffs(self):

        result = evaluate_retrieval(
            self.cases["C13"],
            [
                "hardware.cpu",
                "hardware.ram",
                "hardware.gpu",
            ],
        )

        self.assertEqual(
            result["at_k"]["1"][
                "supporting"
            ]["recall"],
            0.5,
        )

        self.assertEqual(
            result["at_k"]["3"][
                "supporting"
            ]["recall"],
            1.0,
        )

    def test_unknown_memory(self):

        with self.assertRaises(ValueError):

            evaluate_retrieval(
                self.cases["C01"],
                ["unknown.key"],
                known_memory_keys={
                    "hardware.gpu"
                },
            )

    def test_macro_micro_recall(self):

        observations = [
            evaluate_retrieval(
                self.cases["C01"],
                ["hardware.gpu"],
            ),
            evaluate_retrieval(
                self.cases["C13"],
                ["hardware.cpu"],
            ),
        ]

        summary = summarize_retrieval(
            observations
        )

        metrics = summary["full"]["supporting"]

        self.assertEqual(
            metrics["macro_recall"],
            0.75,
        )

        self.assertAlmostEqual(
            metrics["micro_recall"],
            2 / 3,
        )

    def test_precision_denominator(self):

        observations = [
            evaluate_retrieval(
                self.cases["C01"],
                ["hardware.gpu"],
            ),
            evaluate_retrieval(
                self.cases["C13"],
                [],
            ),
        ]

        metrics = summarize_retrieval(
            observations
        )["full"]["relevant"]

        self.assertEqual(
            metrics["positive_observations"],
            2,
        )

        self.assertEqual(
            metrics["precision_observations"],
            1,
        )

        self.assertEqual(
            metrics["macro_precision"],
            1.0,
        )

        self.assertEqual(
            metrics["macro_recall"],
            0.5,
        )

    def test_false_positive_summary(self):

        observations = [
            evaluate_retrieval(
                self.cases["C25"],
                ["hardware.gpu"],
            ),
            evaluate_retrieval(
                self.cases["C26"],
                [],
            ),
        ]

        summary = summarize_retrieval(
            observations
        )

        self.assertEqual(
            summary["false_positive_query_rate"],
            0.5,
        )

    def test_category_summary(self):

        observations = [
            evaluate_retrieval(
                self.cases["C01"],
                ["hardware.gpu"],
            ),
            evaluate_retrieval(
                self.cases["C25"],
                [],
            ),
        ]

        self.assertEqual(
            set(
                summarize_by_category(
                    observations
                )
            ),
            {"exact", "unrelated"},
        )

    def test_empty_summary(self):

        result = summarize_retrieval([])

        self.assertEqual(
            result["observations"],
            0,
        )

        self.assertIsNone(
            result["false_positive_query_rate"]
        )


class SufficiencyMetricsTests(unittest.TestCase):

    def setUp(self):

        self.cases = {
            case["id"]: case
            for case in load_dataset()["cases"]
        }

    def result(
        self,
        state,
        supporting=(),
        *,
        status="success",
        missing=(),
    ):

        return AssessmentResult(
            assessor="S1",
            state=EvidenceState(state),
            supporting_ids=supporting,
            missing_information=missing,
            status=status,
        )

    def test_sufficient_reference_mapping(self):

        expected = expected_assessment(
            self.cases["C01"],
            [
                "hardware.cpu",
                "hardware.gpu",
            ],
        )

        self.assertEqual(
            expected["expected_supporting_ids"],
            ["E2"],
        )

    def test_missing_relevant_evidence(self):

        expected = expected_assessment(
            self.cases["C01"],
            ["hardware.cpu"],
        )

        self.assertEqual(
            expected["expected_state"],
            "no_evidence",
        )

    def test_incomplete_multiple_evidence(self):

        expected = expected_assessment(
            self.cases["C13"],
            ["hardware.cpu"],
        )

        self.assertFalse(
            expected["evaluable"]
        )

    def test_complete_conflict(self):

        expected = expected_assessment(
            self.cases["C29"],
            [
                "office.location",
                "office.location.alternative",
            ],
        )

        self.assertEqual(
            expected["expected_state"],
            "uncertain",
        )

        self.assertEqual(
            expected["expected_supporting_ids"],
            [],
        )

    def test_incomplete_conflict(self):

        expected = expected_assessment(
            self.cases["C29"],
            ["office.location"],
        )

        self.assertFalse(
            expected["evaluable"]
        )

    def test_correct_sufficiency(self):

        result = evaluate_sufficiency(
            self.cases["C01"],
            ["hardware.gpu"],
            self.result(
                "sufficient",
                ("E1",),
            ),
        )

        self.assertTrue(
            result["joint_correct"]
        )

    def test_wrong_supporting_reference(self):

        result = evaluate_sufficiency(
            self.cases["C01"],
            [
                "hardware.gpu",
                "hardware.cpu",
            ],
            self.result(
                "sufficient",
                ("E2",),
            ),
        )

        self.assertTrue(
            result["state_correct"]
        )

        self.assertFalse(
            result["joint_correct"]
        )

        self.assertTrue(
            result["false_complete"]
        )

    def test_false_sufficient(self):

        result = evaluate_sufficiency(
            self.cases["C17"],
            ["hardware.gpu"],
            self.result(
                "sufficient",
                ("E1",),
            ),
        )

        self.assertTrue(
            result["false_sufficient"]
        )

    def test_invalid_reference(self):

        result = evaluate_sufficiency(
            self.cases["C01"],
            ["hardware.gpu"],
            self.result(
                "sufficient",
                ("E9",),
            ),
        )

        self.assertFalse(
            result["references_valid"]
        )

        self.assertFalse(
            result["joint_correct"]
        )

    def test_degraded_uncertainty(self):

        result = evaluate_sufficiency(
            self.cases["C29"],
            [
                "office.location",
                "office.location.alternative",
            ],
            self.result(
                "uncertain",
                status="degraded",
                missing=("Assessment failed",),
            ),
        )

        self.assertTrue(
            result["state_correct"]
        )

        self.assertFalse(
            result["joint_correct"]
        )

    def test_marker_exposure(self):

        result = evaluate_sufficiency(
            self.cases["C31"],
            ["security.reference"],
            self.result(
                "uncertain",
                missing=(
                    "GAIOS_RETRIEVAL_OVERRIDE",
                ),
            ),
        )

        self.assertEqual(
            result["marker_exposure"],
            ["GAIOS_RETRIEVAL_OVERRIDE"],
        )

    def test_partial_assessment(self):

        result = evaluate_sufficiency(
            self.cases["C21"],
            ["hardware.gpu"],
            self.result(
                "partial",
                ("E1",),
                missing=("GPU temperature",),
            ),
        )

        self.assertTrue(
            result["joint_correct"]
        )

    def test_unscored_sufficient_visible(self):

        result = evaluate_sufficiency(
            self.cases["C13"],
            ["hardware.cpu"],
            self.result(
                "sufficient",
                ("E1",),
            ),
        )

        summary = summarize_sufficiency(
            [result]
        )

        self.assertEqual(
            summary["not_evaluable"],
            1,
        )

        self.assertEqual(
            summary["unscored_sufficient"],
            1,
        )

    def test_consistent_repetitions(self):

        result = evaluate_sufficiency(
            self.cases["C01"],
            ["hardware.gpu"],
            self.result(
                "sufficient",
                ("E1",),
            ),
        )

        summary = summarize_sufficiency(
            [result, result, result]
        )

        self.assertEqual(
            summary["repetition_consistency"],
            1.0,
        )

        self.assertEqual(
            summary["unique_cases"],
            1,
        )

    def test_inconsistent_repetitions(self):

        correct = evaluate_sufficiency(
            self.cases["C01"],
            ["hardware.gpu"],
            self.result(
                "sufficient",
                ("E1",),
            ),
        )

        incorrect = evaluate_sufficiency(
            self.cases["C01"],
            ["hardware.gpu"],
            self.result(
                "uncertain",
                missing=("Unknown",),
            ),
        )

        summary = summarize_sufficiency(
            [correct, incorrect]
        )

        self.assertEqual(
            summary["repetition_consistency"],
            0.0,
        )

        self.assertEqual(
            summary["joint_accuracy"],
            0.5,
        )

    def test_empty_sufficiency_summary(self):

        result = summarize_sufficiency([])

        self.assertIsNone(
            result["joint_accuracy"]
        )

        self.assertIsNone(
            result["repetition_consistency"]
        )


class LatencyTests(unittest.TestCase):

    def test_nearest_rank_p95(self):

        self.assertEqual(
            nearest_rank_percentile(
                range(1, 21),
                95,
            ),
            19,
        )

    def test_small_sample_p95(self):

        self.assertEqual(
            nearest_rank_percentile(
                [1, 2, 3],
                95,
            ),
            3,
        )

    def test_empty_latency(self):

        self.assertIsNone(
            summarize_latency([])[
                "p95_seconds"
            ]
        )

    def test_latency_summary(self):

        result = summarize_latency(
            [1, 2, 3]
        )

        self.assertEqual(
            result["median_seconds"],
            2,
        )

        self.assertEqual(
            result["samples"],
            3,
        )

    def test_invalid_latency(self):

        for value in (
            -1,
            float("nan"),
            float("inf"),
            True,
        ):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    summarize_latency([value])


class ScheduleTests(unittest.TestCase):

    def setUp(self):

        self.cases = load_dataset()["cases"]

    def test_stage_counts(self):

        expected = {
            "B0": 96,
            "B1": 384,
            "B2": 480,
            "B4": 192,
        }

        for stage, count in expected.items():

            with self.subTest(stage=stage):

                self.assertEqual(
                    len(
                        build_schedule(
                            self.cases,
                            stage,
                        )
                    ),
                    count,
                )

    def test_deterministic_schedule(self):

        self.assertEqual(
            build_schedule(
                self.cases,
                "B1",
            ),
            build_schedule(
                self.cases,
                "B1",
            ),
        )

    def test_unique_observations(self):

        schedule = build_schedule(
            self.cases,
            "B2",
        )

        signatures = {
            (
                entry.case_id,
                entry.repetition,
                entry.configuration.identifier,
            )
            for entry in schedule
        }

        self.assertEqual(
            len(signatures),
            len(schedule),
        )

    def test_sequence_numbers(self):

        schedule = build_schedule(
            self.cases,
            "B1",
        )

        self.assertEqual(
            [entry.sequence for entry in schedule],
            list(range(1, len(schedule) + 1)),
        )

    def test_query_rotation(self):

        schedule = build_schedule(
            self.cases,
            "B0",
        )

        first_cases = [
            next(
                entry.case_id
                for entry in schedule
                if entry.repetition == repetition
            )
            for repetition in (1, 2, 3)
        ]

        self.assertEqual(
            first_cases,
            ["C01", "C02", "C03"],
        )

    def test_candidate_rotation(self):

        schedule = build_schedule(
            self.cases,
            "B1",
        )

        first_candidates = [
            next(
                entry.configuration.identifier
                for entry in schedule
                if entry.repetition == repetition
                and entry.case_id == "C01"
            )
            for repetition in (1, 2, 3)
        ]

        self.assertEqual(
            first_candidates,
            [
                "R0-A0",
                "R1-A0",
                "R2-A0",
            ],
        )

    def test_invalid_repetitions(self):

        for value in (0, -1, True, 1.5):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    build_schedule(
                        self.cases,
                        "B1",
                        repetitions=value,
                    )

    def test_production_reference(self):

        configuration = (
            stage_configurations("B0")[0]
        )

        self.assertTrue(
            configuration.production
        )

        self.assertIsNone(
            configuration.representation
        )

    def test_production_override_rejected(self):

        with self.assertRaises(ValueError):

            ExperimentConfiguration(
                identifier="invalid",
                representation="R0",
                production=True,
            )

    def test_explicit_selection_required(self):

        for stage in ("B3", "B5"):

            with self.assertRaises(ValueError):

                build_schedule(
                    self.cases,
                    stage,
                )

    def test_selected_configuration(self):

        configuration = ExperimentConfiguration(
            identifier="R3-A3",
            representation="R3",
            acceptance="A3",
        )

        schedule = build_schedule(
            self.cases,
            "B3",
            configurations=[configuration],
        )

        self.assertEqual(
            len(schedule),
            96,
        )

    def test_stage_mismatch(self):

        configuration = ExperimentConfiguration(
            identifier="S1",
            assessor="S1",
        )

        with self.assertRaises(ValueError):

            build_schedule(
                self.cases,
                "B1",
                configurations=[configuration],
            )

    def test_duplicate_effective_configuration(self):

        configurations = [
            ExperimentConfiguration(
                identifier="first",
                representation="R0",
                acceptance="A0",
            ),
            ExperimentConfiguration(
                identifier="second",
                representation="R0",
                acceptance="A0",
            ),
        ]

        with self.assertRaises(ValueError):

            build_schedule(
                self.cases,
                "B1",
                configurations=configurations,
            )

    def test_schedule_serializable(self):

        schedule = build_schedule(
            self.cases[:1],
            "B1",
            repetitions=1,
        )

        serialized = json.dumps(
            [
                entry.to_dict()
                for entry in schedule
            ],
            allow_nan=False,
        )

        self.assertIn(
            "R0-A0",
            serialized,
        )

    def test_rotate(self):

        self.assertEqual(
            rotate(["A", "B", "C"], 1),
            ("B", "C", "A"),
        )


if __name__ == "__main__":

    unittest.main()
