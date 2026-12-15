
import copy
import unittest

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from benchmarks.retrieval.dataset import (
    load_dataset,
    select_cases,
)

from benchmarks.retrieval.execution import (
    create_assessor,
)

from benchmarks.retrieval.metrics import (
    evaluate_retrieval,
)

from benchmarks.retrieval.reporting import (
    BenchmarkReportStore,
)

from benchmarks.retrieval.runner import (
    run_benchmark,
    validate_frozen_dataset,
    reference_evidence_keys,
    summarize_run,
)

from benchmarks.retrieval.schedule import (
    ExperimentConfiguration,
)

from config.settings import Settings

from scripts.benchmark_controlled_retrieval import (
    selected_configurations,
)


class FakeExperimentalExecution:

    def __init__(
        self,
        identifier,
        root,
        counters,
        *,
        fail=False,
    ):

        self.identifier = identifier
        self.counters = counters
        self.fail = fail

        self.workspace = SimpleNamespace(
            settings=SimpleNamespace(
                memory_database_path=(
                    root / "memories.db"
                )
            )
        )

    def synchronize(self):

        return {
            "result": {
                "total": 20,
                "generated": 20,
                "reused": 0,
                "removed": 0,
                "dimensions": 3,
            },
            "elapsed_seconds": 0.001,
        }

    def discover(self, query):

        self.counters["discovery"] += 1

        return {"query": query}

    def evaluate_pool(
        self,
        case,
        pool,
        acceptance_identifier,
    ):

        self.counters["acceptance"] += 1

        if self.fail:

            raise RuntimeError(
                "Simulated retrieval failure"
            )

        keys = list(case["relevant_keys"])

        evaluation = evaluate_retrieval(
            case,
            keys,
        )

        return {
            "case_id": case["id"],
            "configuration": (
                f"{self.identifier}"
                f"-{acceptance_identifier}"
            ),
            "status": "success",
            "fallback_used": False,
            "final_keys": keys,
            "final_evaluation": evaluation,
            "discovery": {
                "evaluation": evaluation,
            },
            "acceptance": {
                "evaluation": evaluation,
            },
            "timing": {
                "shared_discovery": True,
                "semantic_discovery_seconds": (
                    0.01
                ),
                "acceptance_seconds": 0.001,
                "fusion_seconds": 0.001,
            },
        }

    def execute(
        self,
        case,
        acceptance_identifier,
    ):

        pool = self.discover(
            case["query"]
        )

        result = self.evaluate_pool(
            case,
            pool,
            acceptance_identifier,
        )

        result["timing"][
            "shared_discovery"
        ] = False

        result["timing"][
            "pipeline_seconds"
        ] = 0.02

        return result


class RunnerTests(unittest.TestCase):

    def setUp(self):

        self.dataset = load_dataset()

        self.cases = select_cases(
            self.dataset,
            ["C01", "C25"],
        )

        self.settings = Settings()

        self.counters = {
            "discovery": 0,
            "acceptance": 0,
        }

        self.roots = []

    @contextmanager
    def experimental_factory(
        self,
        settings,
        dataset,
        identifier,
    ):

        with TemporaryDirectory() as directory:

            root = Path(directory)

            self.roots.append(root)

            yield FakeExperimentalExecution(
                identifier,
                root,
                self.counters,
            )

    def assessor_factory(
        self,
        identifier,
        settings,
    ):

        if identifier == "S0":

            return create_assessor(
                identifier,
                settings,
            )

        return create_assessor(
            identifier,
            settings,
            inference=lambda messages: (
                '{"state":"uncertain",'
                '"supporting_ids":[],'
                '"missing_information":'
                '["Uncertain evidence"]}'
            ),
        )

    def run_stage(
        self,
        stage,
        **options,
    ):

        arguments = {
            "repetitions": 1,
            "experimental_factory": (
                self.experimental_factory
            ),
            "assessor_factory": (
                self.assessor_factory
            ),
        }

        arguments.update(options)

        return run_benchmark(
            self.settings,
            self.dataset,
            self.cases,
            stage,
            **arguments,
        )

    def test_frozen_dataset(self):

        fingerprint = validate_frozen_dataset(
            self.dataset
        )

        self.assertEqual(
            len(fingerprint),
            64,
        )

    def test_changed_dataset_rejected(self):

        changed = copy.deepcopy(
            self.dataset
        )

        changed["description"] += " Changed."

        with self.assertRaises(ValueError):

            validate_frozen_dataset(changed)

    def test_reference_evidence(self):

        self.assertEqual(
            reference_evidence_keys(
                self.dataset,
                self.cases[0],
            ),
            ["hardware.gpu"],
        )

    def test_reference_empty_evidence(self):

        self.assertEqual(
            reference_evidence_keys(
                self.dataset,
                self.cases[1],
            ),
            [],
        )

    def test_representation_schedule(self):

        report = self.run_stage("B1")

        self.assertEqual(
            report["schedule_count"],
            8,
        )

        self.assertTrue(
            report["execution_passed"]
        )

        self.assertEqual(
            len(report["initialization"]),
            4,
        )

    def test_shared_discovery(self):

        report = self.run_stage("B2")

        self.assertEqual(
            report["schedule_count"],
            10,
        )

        # One warmup plus two measured pools.

        self.assertEqual(
            self.counters["discovery"],
            3,
        )

        # One warmup plus ten measured policies.

        self.assertEqual(
            self.counters["acceptance"],
            11,
        )

    def test_no_cross_repetition_reuse(self):

        self.run_stage(
            "B2",
            repetitions=2,
        )

        self.assertEqual(
            self.counters["discovery"],
            5,
        )

    def test_workspace_cleanup(self):

        report = self.run_stage("B1")

        self.assertTrue(
            report["checks"][
                "workspace_cleanup"
            ]
        )

        self.assertTrue(
            all(
                not root.exists()
                for root in self.roots
            )
        )

    def test_dataset_unchanged(self):

        before = copy.deepcopy(
            self.dataset
        )

        self.run_stage("B2")

        self.assertEqual(
            self.dataset,
            before,
        )

    def test_checkpoint_sequence(self):

        checkpoint = []

        self.run_stage(
            "B2",
            checkpoint=checkpoint.append,
        )

        self.assertEqual(
            [
                item["schedule"]["sequence"]
                for item in checkpoint
            ],
            list(range(1, 11)),
        )

    def test_progress_callback(self):

        progress = []

        def observe(index, total, observation):

            progress.append(
                (index, total)
            )

        self.run_stage(
            "B2",
            progress=observe,
        )

        self.assertEqual(
            progress[-1],
            (10, 10),
        )

    def test_assessment_stage(self):

        report = self.run_stage("B4")

        self.assertEqual(
            report["schedule_count"],
            4,
        )

        self.assertEqual(
            self.counters["discovery"],
            0,
        )

        self.assertTrue(
            report["execution_passed"]
        )

    def test_identical_assessment_evidence(self):

        report = self.run_stage("B4")

        for case in self.cases:

            evidence = [
                item["result"]["evidence_keys"]
                for item in report["observations"]
                if item["schedule"]["case_id"]
                == case["id"]
            ]

            self.assertEqual(
                evidence[0],
                evidence[1],
            )

    def test_combined_stage(self):

        configuration = (
            ExperimentConfiguration(
                identifier="R0-A0-S0",
                representation="R0",
                acceptance="A0",
                assessor="S0",
            )
        )

        report = self.run_stage(
            "B5",
            configurations=[configuration],
        )

        self.assertEqual(
            report["schedule_count"],
            2,
        )

        for item in report["observations"]:

            self.assertIn(
                "sufficiency",
                item["result"],
            )

    def test_failed_observation_retained(self):

        @contextmanager
        def factory(
            settings,
            dataset,
            identifier,
        ):

            with self.experimental_factory(
                settings,
                dataset,
                identifier,
            ) as execution:

                original = execution.evaluate_pool

                def evaluate(
                    case,
                    pool,
                    acceptance_identifier,
                ):

                    if acceptance_identifier == "A1":

                        raise RuntimeError(
                            "Simulated failure"
                        )

                    return original(
                        case,
                        pool,
                        acceptance_identifier,
                    )

                execution.evaluate_pool = evaluate

                yield execution

        report = self.run_stage(
            "B2",
            experimental_factory=factory,
        )

        self.assertEqual(
            report["summary"]["failed"],
            2,
        )

        self.assertEqual(
            report["summary"]["observations"],
            10,
        )

        self.assertFalse(
            report["execution_passed"]
        )

        result = report["summary"][
            "configurations"
        ]["R0-A1"]

        self.assertEqual(
            result["scheduled"],
            2,
        )

        self.assertEqual(
            result["failed_retrievals_scored_as_empty"],
            2,
        )

        self.assertEqual(
            result["final_retrieval"]["full"][
                "relevant"
            ]["macro_recall"],
            0.0,
        )

    def test_checkpoint_failure_cleans_workspaces(self):

        def checkpoint(observation):

            raise OSError(
                "Simulated disk failure"
            )

        with self.assertRaises(OSError):

            self.run_stage(
                "B1",
                checkpoint=checkpoint,
            )

        self.assertTrue(
            all(
                not root.exists()
                for root in self.roots
            )
        )

    def test_modified_selected_case_rejected(self):

        self.cases = copy.deepcopy(
            self.cases
        )

        self.cases[0]["query"] += " Changed."

        with self.assertRaises(ValueError):

            self.run_stage("B2")

    def test_summary_configuration_counts(self):

        report = self.run_stage("B2")

        for result in report["summary"][
            "configurations"
        ].values():

            self.assertEqual(
                result["scheduled"],
                2,
            )

            self.assertEqual(
                result["successful"],
                2,
            )

    def test_shared_latency_not_pipeline_latency(self):

        report = self.run_stage("B2")

        for result in report["summary"][
            "configurations"
        ].values():

            self.assertNotIn(
                "pipeline_seconds",
                result["latency"],
            )

    def test_empty_summary(self):

        summary = summarize_run(
            [],
            self.cases,
            "B2",
        )

        self.assertEqual(
            summary["observations"],
            0,
        )


class ReportingTests(unittest.TestCase):

    def observation(self, sequence=1):

        return {
            "schedule": {
                "sequence": sequence,
            },
            "status": "success",
            "result": {
                "example": True,
            },
        }

    def store(self, root, count=1):

        return BenchmarkReportStore(
            "B2",
            "smoke",
            {"schedule_count": count},
            report_directory=root,
        )

    def test_manifest_created(self):

        with TemporaryDirectory() as root:

            store = self.store(root)

            self.assertTrue(
                store.manifest_path.exists()
            )

            self.assertTrue(
                store.checkpoint_path.exists()
            )

    def test_checkpoint_roundtrip(self):

        with TemporaryDirectory() as root:

            store = self.store(root)

            observation = self.observation()

            store.append(observation)

            self.assertEqual(
                store.read_observations(),
                [observation],
            )

    def test_sequence_mismatch(self):

        with TemporaryDirectory() as root:

            store = self.store(root)

            with self.assertRaises(ValueError):

                store.append(
                    self.observation(2)
                )

    def test_finalize(self):

        with TemporaryDirectory() as root:

            store = self.store(root)

            observation = self.observation()

            store.append(observation)

            path = store.finalize({
                "benchmark": {
                    "observations": [
                        observation
                    ],
                },
            })

            self.assertTrue(path.exists())

            self.assertEqual(
                store.observation_count,
                1,
            )

    def test_finalize_mismatch(self):

        with TemporaryDirectory() as root:

            store = self.store(root)

            store.append(
                self.observation()
            )

            with self.assertRaises(RuntimeError):

                store.finalize({
                    "benchmark": {
                        "observations": [],
                    },
                })

    def test_finalize_incomplete_schedule(self):

        with TemporaryDirectory() as root:

            store = self.store(
                root,
                count=2,
            )

            observation = self.observation()

            store.append(observation)

            with self.assertRaises(RuntimeError):

                store.finalize({
                    "benchmark": {
                        "observations": [
                            observation
                        ],
                    },
                })

    def test_failure_report(self):

        with TemporaryDirectory() as root:

            store = self.store(root)

            store.record_failure(
                "RuntimeError"
            )

            self.assertTrue(
                store.failure_path.exists()
            )

            self.assertFalse(
                store.report_path.exists()
            )

    def test_closed_store_rejects_append(self):

        with TemporaryDirectory() as root:

            store = self.store(root)

            store.record_failure(
                "RuntimeError"
            )

            with self.assertRaises(RuntimeError):

                store.append(
                    self.observation()
                )

    def test_nonfinite_json_rejected(self):

        with TemporaryDirectory() as root:

            store = self.store(root)

            observation = self.observation()

            observation["value"] = float("nan")

            with self.assertRaises(ValueError):

                store.append(observation)

            self.assertEqual(
                store.observation_count,
                0,
            )


class ConfigurationTests(unittest.TestCase):

    def test_default_stage(self):

        self.assertIsNone(
            selected_configurations(
                "B1",
                None,
            )
        )

    def test_selected_representation(self):

        configurations = (
            selected_configurations(
                "B3",
                ["R0-A3"],
            )
        )

        self.assertEqual(
            configurations[0].acceptance,
            "A3",
        )

    def test_selected_assessor(self):

        configurations = (
            selected_configurations(
                "B5",
                ["R0-A0-S1"],
            )
        )

        self.assertEqual(
            configurations[0].assessor,
            "S1",
        )

    def test_missing_selection(self):

        with self.assertRaises(ValueError):

            selected_configurations(
                "B3",
                None,
            )

    def test_invalid_selection(self):

        with self.assertRaises(ValueError):

            selected_configurations(
                "B5",
                ["R0-A0"],
            )

    def test_unexpected_selection(self):

        with self.assertRaises(ValueError):

            selected_configurations(
                "B1",
                ["R0-A0"],
            )


if __name__ == "__main__":

    unittest.main()
