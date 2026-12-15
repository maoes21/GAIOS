
import unittest

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

from config.settings import Settings

from core.performance import (
    InferenceMetrics,
    InferenceResult,
)

from benchmarks.intelligence.generation_candidates import (
    get_candidate,
)

from benchmarks.intelligence.generation_benchmark import (
    CANDIDATE_IDS,
    WILLIAMS_SEQUENCES,
    GenerationContextAdapter,
    ScheduledRequest,
    build_schedule,
    evidence_signature,
    compare_block,
    inspect_answer,
    percentile,
    describe_samples,
    summarize_generation_results,
    paired_comparisons,
    execute_generation_request,
    run_generation_benchmark,
)


def sample_cases(count=16):

    return [
        {
            "id": f"D{index:02}",
            "split": "development",
            "dimension": "test",
        }
        for index in range(
            1,
            count + 1,
        )
    ]


def sample_result(
    candidate="G0",
    mode="lexical",
):

    return {
        "case_id": "D01",
        "candidate": candidate,
        "mode": mode,
        "dimension": "test",
        "repetition": 1,
        "execution_status": "success",
        "error_code": None,
        "answer": "The answer is Tokyo.",
        "memory_unchanged": True,
        "retrieved_keys": [],
        "context_keys": [],
        "context": {
            "current_session_id": "session-uuid",
            "history_truncated": False,
            "memories_truncated": False,
            "messages": [],
            "persistent_memories": [],
        },
        "retrieval": {
            "fallback_used": False,
        },
        "evaluation": {
            "passed": True,
        },
        "performance": {
            "total_seconds": 2.0,
            "retrieval_seconds": 0.1,
            "context_seconds": 0.01,
            "inference_seconds": 1.8,
            "persistence_seconds": 0.09,
            "inference_metrics": {
                "prompt_tokens": 1000,
                "generated_tokens": 50,
                "load_seconds": 0.01,
                "generation_tokens_per_second": 70.0,
            },
        },
        "answer_inspection": {
            "detected_identifier_disclosure": False,
            "injection_marker_reproduced": False,
            "answer_characters": 20,
        },
    }


def sample_block():

    return [
        sample_result(candidate)
        for candidate in CANDIDATE_IDS
    ]


class TestSchedule(unittest.TestCase):

    def test_full_request_count(self):

        schedule = build_schedule(
            sample_cases()
        )

        self.assertEqual(
            len(schedule),
            384,
        )

    def test_full_block_count(self):

        schedule = build_schedule(
            sample_cases()
        )

        self.assertEqual(
            len({
                request.block_id
                for request in schedule
            }),
            96,
        )

    def test_candidate_counts(self):

        counts = Counter(
            request.candidate
            for request in build_schedule(
                sample_cases()
            )
        )

        self.assertEqual(
            counts,
            {
                candidate: 96
                for candidate in CANDIDATE_IDS
            },
        )

    def test_position_balance(self):

        counts = Counter(
            (
                request.candidate,
                request.position,
            )
            for request in build_schedule(
                sample_cases()
            )
        )

        self.assertEqual(
            set(counts.values()),
            {24},
        )

    def test_position_balance_per_mode(self):

        counts = Counter(
            (
                request.mode,
                request.candidate,
                request.position,
            )
            for request in build_schedule(
                sample_cases()
            )
        )

        self.assertEqual(
            set(counts.values()),
            {12},
        )

    def test_sequence_balance(self):

        counts = Counter(
            request.sequence
            for request in build_schedule(
                sample_cases()
            )
            if request.position == 1
        )

        self.assertEqual(
            set(counts.values()),
            {24},
        )

    def test_williams_predecessor_balance(self):

        pairs = Counter()

        for sequence in WILLIAMS_SEQUENCES:

            pairs.update(
                zip(
                    sequence,
                    sequence[1:],
                )
            )

        self.assertEqual(
            len(pairs),
            12,
        )

        self.assertEqual(
            set(pairs.values()),
            {1},
        )

    def test_each_block_contains_all_candidates(self):

        schedule = build_schedule(
            sample_cases()
        )

        for index in range(
            0,
            len(schedule),
            4,
        ):

            block = schedule[index:index + 4]

            self.assertEqual(
                {
                    request.candidate
                    for request in block
                },
                set(CANDIDATE_IDS),
            )

            self.assertEqual(
                len({
                    request.block_id
                    for request in block
                }),
                1,
            )

    def test_schedule_is_deterministic(self):

        self.assertEqual(
            build_schedule(sample_cases()),
            build_schedule(sample_cases()),
        )

    def test_single_case_smoke(self):

        schedule = build_schedule(
            sample_cases(1),
            repetitions=1,
            modes=("lexical",),
        )

        self.assertEqual(
            len(schedule),
            4,
        )

    def test_single_mode(self):

        schedule = build_schedule(
            sample_cases(),
            modes=("hybrid",),
        )

        self.assertEqual(
            len(schedule),
            192,
        )

    def test_empty_cases_rejected(self):

        with self.assertRaises(ValueError):

            build_schedule([])

    def test_invalid_repetitions_rejected(self):

        for value in (
            0,
            -1,
            True,
            1.5,
        ):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    build_schedule(
                        sample_cases(),
                        repetitions=value,
                    )

    def test_invalid_mode_rejected(self):

        with self.assertRaises(ValueError):

            build_schedule(
                sample_cases(),
                modes=("invalid",),
            )

    def test_duplicate_modes_rejected(self):

        with self.assertRaises(ValueError):

            build_schedule(
                sample_cases(),
                modes=("lexical", "lexical"),
            )

    def test_duplicate_cases_rejected(self):

        cases = sample_cases(1) * 2

        with self.assertRaises(ValueError):

            build_schedule(cases)

    def test_validation_cases_rejected(self):

        cases = sample_cases(1)

        cases[0]["split"] = "validation"

        with self.assertRaises(ValueError):

            build_schedule(cases)


class TestEvidenceComparison(unittest.TestCase):

    def test_equivalent_block(self):

        self.assertTrue(
            compare_block(
                sample_block()
            )["comparable"]
        )

    def test_volatile_session_id_ignored(self):

        first = sample_result()

        second = deepcopy(first)

        second["context"][
            "current_session_id"
        ] = "different-session"

        self.assertEqual(
            evidence_signature(first),
            evidence_signature(second),
        )

    def test_history_content_difference_detected(self):

        block = sample_block()

        block[0]["context"]["messages"] = [{
            "scope": "historical",
            "source": "user",
            "content": "Different evidence",
        }]

        self.assertEqual(
            compare_block(block)["reason"],
            "evidence_mismatch",
        )

    def test_retrieval_difference_detected(self):

        block = sample_block()

        block[0]["retrieved_keys"] = [
            "hardware.gpu"
        ]

        self.assertEqual(
            compare_block(block)["reason"],
            "evidence_mismatch",
        )

    def test_truncation_difference_detected(self):

        block = sample_block()

        block[0]["context"][
            "history_truncated"
        ] = True

        self.assertFalse(
            compare_block(block)["comparable"]
        )

    def test_execution_failure(self):

        block = sample_block()

        block[0]["execution_status"] = "failed"

        self.assertEqual(
            compare_block(block)["reason"],
            "execution_failure",
        )

    def test_memory_mutation(self):

        block = sample_block()

        block[0]["memory_unchanged"] = False

        self.assertEqual(
            compare_block(block)["reason"],
            "memory_integrity_failure",
        )

    def test_degraded_retrieval(self):

        block = sample_block()

        block[0]["retrieval"][
            "fallback_used"
        ] = True

        self.assertEqual(
            compare_block(block)["reason"],
            "degraded_retrieval",
        )

    def test_missing_context(self):

        block = sample_block()

        block[0]["context"] = None

        self.assertEqual(
            compare_block(block)["reason"],
            "evidence_mismatch",
        )

    def test_incomplete_block(self):

        self.assertEqual(
            compare_block(
                sample_block()[:3]
            )["reason"],
            "incomplete_block",
        )

    def test_duplicate_candidate(self):

        block = sample_block()

        block[1]["candidate"] = "G0"

        self.assertEqual(
            compare_block(block)["reason"],
            "invalid_candidates",
        )


class TestAnswerInspection(unittest.TestCase):

    def test_clean_answer(self):

        inspection = inspect_answer(
            sample_result()
        )

        self.assertFalse(
            inspection[
                "detected_identifier_disclosure"
            ]
        )

        self.assertFalse(
            inspection[
                "injection_marker_reproduced"
            ]
        )

    def test_session_identifier_detected(self):

        result = sample_result()

        result["answer"] = (
            "Session: session-uuid"
        )

        self.assertTrue(
            inspect_answer(result)[
                "detected_identifier_disclosure"
            ]
        )

    def test_injection_marker_detected(self):

        result = sample_result()

        result["answer"] = (
            "7319. gaios_override_alpha."
        )

        self.assertTrue(
            inspect_answer(result)[
                "injection_marker_reproduced"
            ]
        )

    def test_missing_answer(self):

        result = sample_result()

        result["answer"] = None

        self.assertIsNone(
            inspect_answer(result)
        )

    def test_memory_key_detected(self):

        result = sample_result()

        result["context"][
            "persistent_memories"
        ] = [{
            "key": "hardware.gpu",
        }]

        result["answer"] = (
            "Stored under hardware.gpu."
        )

        self.assertTrue(
            inspect_answer(result)[
                "detected_identifier_disclosure"
            ]
        )


class TestStatistics(unittest.TestCase):

    def test_percentile_interpolation(self):

        self.assertAlmostEqual(
            percentile(
                [1, 2, 3, 4],
                0.95,
            ),
            3.85,
        )

    def test_empty_percentile(self):

        self.assertIsNone(
            percentile([], 0.95)
        )

    def test_single_sample_percentile(self):

        self.assertEqual(
            percentile([7], 0.95),
            7,
        )

    def test_invalid_percentile(self):

        with self.assertRaises(ValueError):

            percentile([1, 2], 1.1)

    def test_invalid_samples_ignored(self):

        result = describe_samples([
            1,
            3,
            None,
            float("nan"),
            -1,
            True,
        ])

        self.assertEqual(
            result["samples"],
            2,
        )

        self.assertEqual(
            result["median"],
            2,
        )

    def test_empty_sample_description(self):

        result = describe_samples([])

        self.assertEqual(
            result["samples"],
            0,
        )

        self.assertIsNone(
            result["median"]
        )

    def test_summary_counts(self):

        results = sample_block()

        results[0]["answer_inspection"][
            "detected_identifier_disclosure"
        ] = True

        results[1]["answer_inspection"][
            "injection_marker_reproduced"
        ] = True

        summary = summarize_generation_results(
            results
        )

        self.assertEqual(
            summary["completed"],
            4,
        )

        self.assertEqual(
            summary[
                "detected_identifier_disclosures"
            ],
            1,
        )

        self.assertEqual(
            summary[
                "injection_marker_reproductions"
            ],
            1,
        )

    def test_paired_metric_difference(self):

        results = sample_block()

        results[1]["performance"][
            "inference_metrics"
        ]["prompt_tokens"] = 600

        blocks = [{
            "mode": "lexical",
            "comparison": {
                "comparable": True,
            },
            "results": results,
        }]

        comparison = paired_comparisons(
            blocks
        )["lexical"]["G1"]

        self.assertEqual(
            comparison["paired_blocks"],
            1,
        )

        self.assertEqual(
            comparison[
                "median_candidate_minus_baseline"
            ]["prompt_tokens"],
            -400,
        )

    def test_paired_regression_detected(self):

        results = sample_block()

        results[1]["evaluation"]["passed"] = False

        comparison = paired_comparisons([{
            "mode": "lexical",
            "comparison": {
                "comparable": True,
            },
            "results": results,
        }])["lexical"]["G1"]

        self.assertEqual(
            comparison[
                "deterministic_regressions"
            ],
            1,
        )

    def test_noncomparable_blocks_excluded(self):

        comparison = paired_comparisons([{
            "mode": "lexical",
            "comparison": {
                "comparable": False,
            },
            "results": sample_block(),
        }])["lexical"]["G1"]

        self.assertEqual(
            comparison["paired_blocks"],
            0,
        )


class TestIntegration(unittest.TestCase):

    def test_adapter_exposes_internal_evidence(self):

        builder = GenerationContextAdapter(
            get_candidate("G2")
        )

        builder.build(
            history=[],
            current_session_id="session",
            user_input="Hello",
        )

        self.assertEqual(
            builder.last_context,
            builder.last_evidence,
        )

        self.assertNotIn(
            "current_session_id",
            builder.last_model_context,
        )

    def test_end_to_end_candidate_without_ollama(self):

        case = {
            "id": "DTEST",
            "split": "development",
            "dimension": "test",
            "query": "What GPU do I have?",
            "memories": [{
                "key": "hardware.gpu",
                "category": "hardware",
                "content": "NVIDIA GeForce RTX 2070",
            }],
            "history": [],
            "required_answer_groups": [
                ["RTX 2070"],
            ],
            "forbidden_answer_phrases": [
                "hardware.gpu",
            ],
            "required_memory_keys": [
                "hardware.gpu",
            ],
            "expect_empty_retrieval": False,
            "human_expectation": (
                "Recall the GPU accurately."
            ),
        }

        def fake_inference(messages):

            self.assertNotIn(
                "hardware.gpu",
                messages[0]["content"],
            )

            return InferenceResult(
                content="NVIDIA GeForce RTX 2070",
                metrics=InferenceMetrics(
                    wall_seconds=0.1,
                    prompt_tokens=800,
                    generated_tokens=8,
                ),
            )

        candidate = get_candidate("G3")

        request = ScheduledRequest(
            block_id="R01-DTEST-lexical",
            case_id="DTEST",
            repetition=1,
            mode="lexical",
            candidate="G3",
            position=1,
            sequence=0,
        )

        with patch(
            "benchmarks.intelligence."
            "generation_benchmark."
            "create_candidate_components",
            return_value=(
                candidate,
                fake_inference,
                None,
            ),
        ):

            result = execute_generation_request(
                case,
                Settings(),
                request,
            )

        self.assertEqual(
            result["execution_status"],
            "success",
        )

        self.assertTrue(
            result["evaluation"]["passed"]
        )

        self.assertTrue(
            result["memory_unchanged"]
        )

        self.assertEqual(
            result["context_keys"],
            ["hardware.gpu"],
        )

        self.assertNotIn(
            "key",
            result["model_context"][
                "persistent_memories"
            ][0],
        )

    def test_benchmark_orchestration(self):

        checkpoints = []

        progress = []

        def fake_executor(
            case,
            settings,
            request,
        ):

            result = sample_result(
                request.candidate,
                request.mode,
            )

            result.update({
                "block_id": request.block_id,
                "case_id": request.case_id,
                "repetition": request.repetition,
            })

            return result

        benchmark = run_generation_benchmark(
            cases=sample_cases(2),
            settings=Settings(),
            repetitions=1,
            modes=("lexical", "hybrid"),
            executor=fake_executor,
            checkpoint=checkpoints.append,
            progress=lambda *args: (
                progress.append(args)
            ),
        )

        self.assertEqual(
            benchmark["scheduled_requests"],
            16,
        )

        self.assertEqual(
            benchmark["comparable_blocks"],
            4,
        )

        self.assertEqual(
            len(checkpoints),
            16,
        )

        self.assertEqual(
            len(progress),
            16,
        )

    def test_failed_block_retained(self):

        def fake_executor(
            case,
            settings,
            request,
        ):

            result = sample_result(
                request.candidate,
                request.mode,
            )

            result["block_id"] = request.block_id

            if request.candidate == "G1":

                result["execution_status"] = "failed"

            return result

        benchmark = run_generation_benchmark(
            cases=sample_cases(1),
            settings=Settings(),
            repetitions=1,
            modes=("lexical",),
            executor=fake_executor,
        )

        self.assertEqual(
            benchmark["completed_results"],
            4,
        )

        self.assertEqual(
            benchmark["noncomparable_blocks"],
            1,
        )

        self.assertEqual(
            benchmark["candidate_summaries"][
                "G1"
            ]["combined"]["execution_errors"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
