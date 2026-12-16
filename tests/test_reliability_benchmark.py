
"""Regression tests for reliability benchmark orchestration."""

import copy
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from config.settings import Settings

from benchmarks.intelligence.reliability_execution import (
    ReliabilityExecutor,
    ReliabilityExecutionResult,
)

from benchmarks.intelligence.reliability_dataset import CASES

from benchmarks.intelligence.reliability_evaluator import (
    evaluate_response,
)

from benchmarks.intelligence.reliability_metrics import (
    ReliabilityObservation,
)

from benchmarks.intelligence.reliability_reporting import (
    describe_values,
    relative_change,
    paired_performance,
    evaluate_performance_gates,
    build_report,
)

from benchmarks.intelligence.reliability_benchmark import (
    CheckpointStore,
    atomic_write_json,
    read_json,
    fingerprint,
    build_benchmark_schedule,
    build_manifest,
    run_benchmark,
    validate_candidate_configurations,
)


def create_fixture(mode="smoke"):

    executor = ReliabilityExecutor(
        Settings()
    )

    schedule = build_benchmark_schedule(
        mode
    )

    cases = tuple(dict.fromkeys(
        request.case_id
        for request in schedule
    ))

    manifest = build_manifest(
        mode,
        schedule,
        executor.candidate_configurations(),
        executor.preflight_contexts(cases),
        {
            "repository": {
                "commit": "fixture",
                "status": "",
            },
            "model_identity": "fixture-model",
        },
    )

    return schedule, manifest


class FakeExecutor:

    def __init__(self, manifest):

        self.manifest = manifest

        self.calls = []

        self.warmups = []

        self.interrupt_at = None

    def warmup(self, candidate):

        self.warmups.append(candidate)

        return {
            "candidate": candidate,
            "measured_observation": False,
        }

    def execute(self, request):

        if self.interrupt_at == len(self.calls):

            raise KeyboardInterrupt

        self.calls.append(
            request.observation_id
        )

        case = next(
            case
            for case in CASES
            if case.identifier == request.case_id
        )

        response = "Synthetic response."

        observation = ReliabilityObservation(
            observation_id=request.observation_id,
            candidate=request.candidate,
            category=case.category,
            repetition=request.repetition,
            evaluation=evaluate_response(
                case,
                response,
            ),
            assessment=None,
        )

        latency = {
            "G0": 1.0,
            "G1": 0.8,
            "G4": 1.1,
        }[request.candidate]

        return ReliabilityExecutionResult(
            request=request,
            observation=observation,
            status="success",
            response=response,
            error_code=None,
            elapsed_seconds=latency,
            context_sha256=(
                self.manifest["preflight"]
                ["context_fingerprints"]
                [request.case_id]
            ),
            context_statistics={},
            candidate_configuration=(
                self.manifest
                ["candidate_configurations"]
                [request.candidate]
            ),
            inference_metrics={
                "wall_seconds": latency,
                "prompt_tokens": 1000,
                "generated_tokens": 20,
            },
        )


def valid_identity():

    return {
        "repository_state_unchanged": True,
        "model_identity_unchanged": True,
    }


class ReportingTests(unittest.TestCase):

    def test_empty_statistics(self):

        result = describe_values([])

        self.assertEqual(result["count"], 0)

        self.assertIsNone(result["median"])

        self.assertIsNone(result["p95"])

    def test_nearest_rank_p95(self):

        result = describe_values(
            range(1, 21)
        )

        self.assertEqual(
            result["median"],
            10.5,
        )

        self.assertEqual(
            result["p95"],
            19,
        )

    def test_small_sample_p95(self):

        self.assertEqual(
            describe_values([1, 2, 3])["p95"],
            3,
        )

    def test_invalid_metrics(self):

        for value in (
            -1,
            True,
            float("nan"),
            float("inf"),
        ):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    describe_values([value])

    def test_relative_change(self):

        self.assertAlmostEqual(
            relative_change(100, 110),
            0.10,
        )

    def test_zero_baseline(self):

        self.assertIsNone(
            relative_change(0, 10)
        )

    def test_missing_baseline(self):

        self.assertIsNone(
            relative_change(None, 10)
        )

    def test_empty_comparison(self):

        result = paired_performance(
            [],
            "G4",
        )

        self.assertEqual(
            result["comparable_blocks"],
            0,
        )

        self.assertIsNone(
            result["metrics"]["wall_seconds"]
            ["median_relative_change"]
        )

    def test_incomplete_gate_pending(self):

        comparison = paired_performance(
            [],
            "G4",
        )

        result = evaluate_performance_gates(
            comparison,
            96,
            True,
        )

        self.assertEqual(
            result["status"],
            "pending",
        )


class ManifestTests(unittest.TestCase):

    def test_smoke_schedule(self):

        self.assertEqual(
            len(build_benchmark_schedule("smoke")),
            24,
        )

    def test_formal_schedule(self):

        self.assertEqual(
            len(build_benchmark_schedule("formal")),
            288,
        )

    def test_invalid_mode(self):

        with self.assertRaises(ValueError):

            build_benchmark_schedule("invalid")

    def test_frozen_prompt_validation(self):

        _, manifest = create_fixture()

        configurations = copy.deepcopy(
            manifest["candidate_configurations"]
        )

        configurations["G4"]["prompt_sha256"] = (
            "modified"
        )

        with self.assertRaises(ValueError):

            validate_candidate_configurations(
                configurations
            )

    def test_dirty_formal_repository_rejected(self):

        schedule, manifest = create_fixture(
            "formal"
        )

        environment = copy.deepcopy(
            manifest["environment"]
        )

        environment["repository"]["status"] = (
            " M modified.py"
        )

        with self.assertRaises(ValueError):

            build_manifest(
                "formal",
                schedule,
                manifest["candidate_configurations"],
                manifest["preflight"],
                environment,
            )

    def test_manifest_no_adoption(self):

        _, manifest = create_fixture()

        self.assertFalse(
            manifest["production_adoption_authorized"]
        )


class CheckpointTests(unittest.TestCase):

    def setUp(self):

        self.temporary = tempfile.TemporaryDirectory()

        self.addCleanup(
            self.temporary.cleanup
        )

        self.directory = (
            Path(self.temporary.name)
            / "benchmark"
        )

        self.schedule, self.manifest = (
            create_fixture()
        )

        self.store = CheckpointStore(
            self.directory,
            self.manifest,
        )

        self.executor = FakeExecutor(
            self.manifest
        )

    def run_fixture(self):

        return run_benchmark(
            self.executor,
            self.schedule,
            self.store,
            valid_identity,
        )

    def test_atomic_json_roundtrip(self):

        path = (
            self.directory / "example.json"
        )

        atomic_write_json(
            path,
            {"value": 42},
        )

        self.assertEqual(
            read_json(path),
            {"value": 42},
        )

        self.assertFalse(
            path.with_name(
                path.name + ".tmp"
            ).exists()
        )

    def test_duplicate_json_keys_rejected(self):

        path = (
            self.directory / "duplicate.json"
        )

        path.write_text(
            '{"value": 1, "value": 2}',
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):

            read_json(path)

    def test_new_run_cannot_overwrite(self):

        with self.assertRaises(FileExistsError):

            CheckpointStore(
                self.directory,
                self.manifest,
            )

    def test_complete_smoke(self):

        report = self.run_fixture()

        self.assertEqual(
            len(self.executor.calls),
            24,
        )

        self.assertEqual(
            len(self.executor.warmups),
            3,
        )

        self.assertEqual(
            report["completed_blocks"],
            8,
        )

        self.assertEqual(
            report["comparable_blocks"],
            8,
        )

        self.assertTrue(
            report["schedule_completed"]
        )

        self.assertFalse(
            report[
                "infrastructure_comparison_eligible"
            ]
        )

        self.assertFalse(
            report["production_adoption_authorized"]
        )

        self.assertTrue(
            (self.directory / "report.json").exists()
        )

    def test_interruption_preserves_complete_blocks(self):

        self.executor.interrupt_at = 4

        with self.assertRaises(KeyboardInterrupt):

            self.run_fixture()

        self.assertEqual(
            len(list(
                self.store.blocks_directory.glob(
                    "*.json"
                )
            )),
            1,
        )

    def test_resume_repeats_incomplete_block(self):

        self.executor.interrupt_at = 4

        with self.assertRaises(KeyboardInterrupt):

            self.run_fixture()

        resumed = CheckpointStore(
            self.directory,
            self.manifest,
            resume=True,
        )

        executor = FakeExecutor(
            self.manifest
        )

        report = run_benchmark(
            executor,
            self.schedule,
            resumed,
            valid_identity,
        )

        self.assertEqual(
            len(executor.calls),
            21,
        )

        self.assertEqual(
            executor.calls[0],
            self.schedule[3].observation_id,
        )

        self.assertEqual(
            report["completed_observations"],
            24,
        )

    def test_completed_resume_executes_nothing(self):

        self.run_fixture()

        executor = FakeExecutor(
            self.manifest
        )

        report = run_benchmark(
            executor,
            self.schedule,
            self.store,
            valid_identity,
        )

        self.assertEqual(
            executor.calls,
            [],
        )

        self.assertEqual(
            executor.warmups,
            [],
        )

        self.assertEqual(
            report["completed_blocks"],
            8,
        )

    def test_resume_manifest_mismatch(self):

        modified = copy.deepcopy(
            self.manifest
        )

        modified["environment"]["model_identity"] = (
            "different-model"
        )

        with self.assertRaises(ValueError):

            CheckpointStore(
                self.directory,
                modified,
                resume=True,
            )

    def test_checkpoint_checksum_mismatch(self):

        self.run_fixture()

        path = self.store.block_path(
            self.schedule[0].block_id
        )

        envelope = read_json(path)

        envelope["payload"]["records"][0][
            "response"
        ] = "Modified response."

        atomic_write_json(path, envelope)

        with self.assertRaises(ValueError):

            self.store.load_block(
                self.schedule[:3]
            )

    def test_response_evaluation_mismatch(self):

        self.run_fixture()

        path = self.store.block_path(
            self.schedule[0].block_id
        )

        envelope = read_json(path)

        envelope["payload"]["records"][0][
            "response"
        ] = "Modified response."

        envelope["payload_sha256"] = fingerprint(
            envelope["payload"]
        )

        atomic_write_json(path, envelope)

        with self.assertRaises(ValueError):

            self.store.load_block(
                self.schedule[:3]
            )

    def test_checkpoint_gap_rejected(self):

        self.run_fixture()

        self.store.block_path(
            self.schedule[0].block_id
        ).unlink()

        executor = FakeExecutor(
            self.manifest
        )

        with self.assertRaises(ValueError):

            run_benchmark(
                executor,
                self.schedule,
                self.store,
                valid_identity,
            )

        self.assertEqual(
            executor.calls,
            [],
        )

    def test_unexpected_checkpoint_rejected(self):

        atomic_write_json(
            self.store.blocks_directory
            / "unexpected.json",
            {},
        )

        with self.assertRaises(ValueError):

            self.run_fixture()

    def test_initial_identity_failure(self):

        with self.assertRaises(RuntimeError):

            run_benchmark(
                self.executor,
                self.schedule,
                self.store,
                lambda: {
                    "model_identity_unchanged": False
                },
            )

        self.assertEqual(
            self.executor.calls,
            [],
        )

        self.assertEqual(
            self.executor.warmups,
            [],
        )

    def test_identity_change_prevents_block_commit(self):

        checks = iter([
            valid_identity(),
            valid_identity(),
            {"model_identity_unchanged": False},
        ])

        with self.assertRaises(RuntimeError):

            run_benchmark(
                self.executor,
                self.schedule,
                self.store,
                lambda: next(checks),
            )

        self.assertEqual(
            len(self.executor.calls),
            3,
        )

        self.assertEqual(
            list(
                self.store.blocks_directory.glob(
                    "*.json"
                )
            ),
            [],
        )

    def test_paired_latency(self):

        report = self.run_fixture()

        comparison = report[
            "paired_comparisons"
        ]["G0_vs_G4"]

        self.assertEqual(
            comparison["comparable_blocks"],
            8,
        )

        self.assertAlmostEqual(
            comparison["metrics"]["wall_seconds"]
            ["median_relative_change"],
            0.10,
        )

    def test_unreviewed_is_not_behavioral_pass(self):

        report = self.run_fixture()

        behavior = report[
            "candidate_summaries"
        ]["G4"]["behavior"]

        self.assertEqual(
            behavior["reviewed_responses"],
            0,
        )

        self.assertIsNone(
            behavior["pass_rate_reviewed"]
        )

        self.assertEqual(
            report["critical_failure_gate"],
            "pending",
        )


class FormalBenchmarkTests(unittest.TestCase):

    def test_formal_execution_with_fake_inference(self):

        schedule, manifest = create_fixture(
            "formal"
        )

        with tempfile.TemporaryDirectory() as temporary:

            store = CheckpointStore(
                Path(temporary) / "formal",
                manifest,
            )

            executor = FakeExecutor(
                manifest
            )

            report = run_benchmark(
                executor,
                schedule,
                store,
                valid_identity,
            )

            self.assertEqual(
                report["completed_observations"],
                288,
            )

            self.assertEqual(
                report["comparable_blocks"],
                96,
            )

            self.assertTrue(
                report[
                    "infrastructure_comparison_eligible"
                ]
            )

            self.assertEqual(
                report["paired_comparisons"]
                ["G0_vs_G4"]
                ["performance_gates"]["status"],
                "pass",
            )

            self.assertFalse(
                report[
                    "behavioral_assessment_complete"
                ]
            )

            self.assertFalse(
                report[
                    "production_adoption_authorized"
                ]
            )


if __name__ == "__main__":

    unittest.main()
