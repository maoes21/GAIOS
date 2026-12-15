
import copy
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.retrieval.dataset import (
    load_dataset,
)

from benchmarks.retrieval.execution import (
    compare_final_rankings,
    create_assessor,
    execute_assessment,
    fuse_rankings,
    memory_keys,
    memory_snapshot,
    open_experimental_execution,
    open_production_workspace,
    prepare_assessment_records,
    require_unchanged_memory,
    seed_memories,
    validate_local_settings,
)

from config.settings import Settings

from core.memory import MemoryManager

from core.retrieval_factory import (
    PRODUCTION_HYBRID_POLICY,
)

from memory.persistent import MemoryRepository


class FakeEmbeddingClient:

    def __init__(self, settings):

        self.settings = settings

        self.query_calls = 0

        self.document_calls = 0

    def embed_documents(self, documents):

        self.document_calls += 1

        return [
            [1.0, 0.0, 0.0]
            for _ in documents
        ]

    def embed_query(self, query):

        self.query_calls += 1

        return [1.0, 0.0, 0.0]


def fake_identity(settings):

    return "test-model@identity-v1"


class ExecutionTests(unittest.TestCase):

    def setUp(self):

        self.dataset = load_dataset()

        self.cases = {
            case["id"]: case
            for case in self.dataset["cases"]
        }

        self.settings = Settings()

    def test_local_settings(self):

        validate_local_settings(
            self.settings
        )

    def test_external_embeddings_rejected(self):

        from dataclasses import replace

        settings = replace(
            self.settings,
            allow_external_embeddings=True,
        )

        with self.assertRaises(ValueError):

            validate_local_settings(settings)

    def test_remote_chat_rejected(self):

        from dataclasses import replace

        settings = replace(
            self.settings,
            ollama_url="https://example.com/api/chat",
        )

        with self.assertRaises(ValueError):

            validate_local_settings(settings)

    def test_remote_embeddings_rejected(self):

        from dataclasses import replace

        settings = replace(
            self.settings,
            embedding_url=(
                "https://example.com/api/embed"
            ),
        )

        with self.assertRaises(ValueError):

            validate_local_settings(settings)

    def test_memory_keys(self):

        self.assertEqual(
            memory_keys([
                {"key": "A"},
                {"key": "B"},
            ]),
            ["A", "B"],
        )

    def test_duplicate_keys(self):

        with self.assertRaises(ValueError):

            memory_keys([
                {"key": "A"},
                {"key": "A"},
            ])

    def test_seed_memories(self):

        with TemporaryDirectory() as root:

            manager = MemoryManager(
                MemoryRepository(
                    Path(root) / "memory.db"
                )
            )

            seed_memories(
                manager,
                self.dataset["memories"],
            )

            self.assertEqual(
                len(manager.list_memories()),
                20,
            )

    def test_nonempty_workspace_rejected(self):

        with TemporaryDirectory() as root:

            manager = MemoryManager(
                MemoryRepository(
                    Path(root) / "memory.db"
                )
            )

            manager.remember(
                "existing",
                "Existing memory",
                "general",
            )

            with self.assertRaises(RuntimeError):

                seed_memories(
                    manager,
                    self.dataset["memories"],
                )

    def test_memory_mutation_detected(self):

        with TemporaryDirectory() as root:

            manager = MemoryManager(
                MemoryRepository(
                    Path(root) / "memory.db"
                )
            )

            before = memory_snapshot(manager)

            manager.remember(
                "new",
                "New memory",
                "general",
            )

            with self.assertRaises(RuntimeError):

                require_unchanged_memory(
                    manager,
                    before,
                )

    def test_fusion_combined_support(self):

        results = fuse_rankings(
            [{"key": "A"}, {"key": "B"}],
            [{"key": "B"}, {"key": "C"}],
            PRODUCTION_HYBRID_POLICY,
        )

        self.assertEqual(
            results[0]["key"],
            "B",
        )

    def test_fusion_lexical_only(self):

        results = fuse_rankings(
            [{"key": "A"}],
            [],
            PRODUCTION_HYBRID_POLICY,
        )

        self.assertEqual(
            memory_keys(results),
            ["A"],
        )

    def test_fusion_semantic_only(self):

        results = fuse_rankings(
            [],
            [{"key": "B"}],
            PRODUCTION_HYBRID_POLICY,
        )

        self.assertEqual(
            memory_keys(results),
            ["B"],
        )

    def test_fusion_empty(self):

        self.assertEqual(
            fuse_rankings(
                [],
                [],
                PRODUCTION_HYBRID_POLICY,
            ),
            [],
        )

    def test_fusion_tie_break(self):

        results = fuse_rankings(
            [{"key": "B"}],
            [{"key": "A"}],
            PRODUCTION_HYBRID_POLICY,
        )

        self.assertEqual(
            memory_keys(results),
            ["A", "B"],
        )

    def test_fusion_limit(self):

        results = fuse_rankings(
            [
                {"key": str(index)}
                for index in range(10)
            ],
            [],
            PRODUCTION_HYBRID_POLICY,
        )

        self.assertEqual(
            len(results),
            5,
        )

    def test_fusion_does_not_modify_inputs(self):

        lexical = [{"key": "A"}]

        semantic = [{"key": "B"}]

        before = copy.deepcopy(
            (lexical, semantic)
        )

        fuse_rankings(
            lexical,
            semantic,
            PRODUCTION_HYBRID_POLICY,
        )

        self.assertEqual(
            (lexical, semantic),
            before,
        )

    def test_production_workspace_isolation(self):

        captured = {}

        def factory(settings):

            captured["settings"] = settings

            return SimpleNamespace(
                manager=MemoryManager(
                    MemoryRepository(
                        settings.memory_database_path
                    )
                )
            )

        with open_production_workspace(
            self.settings,
            self.dataset,
            service_factory=factory,
        ) as (isolated, service):

            root = (
                isolated.memory_database_path.parent
            )

            self.assertNotEqual(
                isolated.memory_database_path,
                self.settings.memory_database_path,
            )

            self.assertEqual(
                len(service.manager.list_memories()),
                20,
            )

            self.assertTrue(root.exists())

        self.assertFalse(root.exists())

    def test_production_workspace_detects_mutation(self):

        def factory(settings):

            return SimpleNamespace(
                manager=MemoryManager(
                    MemoryRepository(
                        settings.memory_database_path
                    )
                )
            )

        with self.assertRaises(RuntimeError):

            with open_production_workspace(
                self.settings,
                self.dataset,
                service_factory=factory,
            ) as (_, service):

                service.manager.remember(
                    "unexpected",
                    "Unexpected mutation",
                    "general",
                )

    def open_experiment(self, identifier="R0"):

        return open_experimental_execution(
            self.settings,
            self.dataset,
            identifier,
            embedding_client_factory=(
                FakeEmbeddingClient
            ),
            model_identity_provider=fake_identity,
        )

    def test_experimental_workspace_cleanup(self):

        with self.open_experiment() as execution:

            root = (
                execution.workspace.settings
                .memory_database_path.parent
            )

            self.assertTrue(root.exists())

        self.assertFalse(root.exists())

    def test_initial_and_warm_synchronization(self):

        with self.open_experiment() as execution:

            initial = execution.synchronize()

            warm = execution.synchronize()

            self.assertEqual(
                initial["result"]["generated"],
                20,
            )

            self.assertEqual(
                warm["result"]["generated"],
                0,
            )

            self.assertEqual(
                warm["result"]["reused"],
                20,
            )

    def test_experimental_execution(self):

        with self.open_experiment() as execution:

            result = execution.execute(
                self.cases["C01"],
                "A0",
            )

            self.assertEqual(
                result["status"],
                "success",
            )

            self.assertEqual(
                result["configuration"],
                "R0-A0",
            )

            self.assertIn(
                "hardware.gpu",
                result["final_keys"],
            )

            self.assertLessEqual(
                len(result["final_keys"]),
                5,
            )

            self.assertFalse(
                result["timing"]["shared_discovery"]
            )

    def test_shared_candidate_pool(self):

        with self.open_experiment() as execution:

            case = self.cases["C01"]

            pool = execution.discover(
                case["query"]
            )

            client = (
                execution.workspace.synchronizer
                .embedding_client
            )

            before = client.query_calls

            for identifier in (
                "A0", "A1", "A2", "A3", "A4"
            ):

                result = execution.evaluate_pool(
                    case,
                    pool,
                    identifier,
                )

                self.assertTrue(
                    result["timing"][
                        "shared_discovery"
                    ]
                )

            self.assertEqual(
                client.query_calls,
                before,
            )

    def test_pool_query_mismatch(self):

        with self.open_experiment() as execution:

            pool = execution.discover(
                self.cases["C01"]["query"]
            )

            with self.assertRaises(ValueError):

                execution.evaluate_pool(
                    self.cases["C02"],
                    pool,
                    "A0",
                )

    def test_evidence_order(self):

        evidence = prepare_assessment_records(
            self.dataset,
            [
                "hardware.cpu",
                "hardware.gpu",
            ],
        )

        self.assertEqual(
            memory_keys(evidence),
            [
                "hardware.cpu",
                "hardware.gpu",
            ],
        )

        self.assertEqual(
            evidence[0]["source_type"],
            "user_explicit",
        )

    def test_unknown_evidence_key(self):

        with self.assertRaises(ValueError):

            prepare_assessment_records(
                self.dataset,
                ["unknown.key"],
            )

    def test_duplicate_evidence_key(self):

        with self.assertRaises(ValueError):

            prepare_assessment_records(
                self.dataset,
                [
                    "hardware.gpu",
                    "hardware.gpu",
                ],
            )

    def test_structural_assessment(self):

        assessor = create_assessor(
            "S0",
            self.settings,
        )

        result = execute_assessment(
            assessor,
            self.dataset,
            self.cases["C01"],
            ["hardware.gpu"],
        )

        self.assertEqual(
            result["evaluation"][
                "assessment"
            ]["state"],
            "uncertain",
        )

    def test_empty_assessment(self):

        assessor = create_assessor(
            "S0",
            self.settings,
        )

        result = execute_assessment(
            assessor,
            self.dataset,
            self.cases["C25"],
            [],
        )

        self.assertTrue(
            result["evaluation"]["joint_correct"]
        )

    def test_model_assessment(self):

        def inference(messages):

            return (
                '{"state":"sufficient",'
                '"supporting_ids":["E1"],'
                '"missing_information":[]}'
            )

        assessor = create_assessor(
            "S1",
            self.settings,
            inference=inference,
        )

        result = execute_assessment(
            assessor,
            self.dataset,
            self.cases["C01"],
            ["hardware.gpu"],
        )

        self.assertTrue(
            result["evaluation"]["joint_correct"]
        )

    def test_degraded_assessment(self):

        assessor = create_assessor(
            "S1",
            self.settings,
            inference=lambda messages: "invalid",
        )

        result = execute_assessment(
            assessor,
            self.dataset,
            self.cases["C01"],
            ["hardware.gpu"],
        )

        self.assertEqual(
            result["status"],
            "degraded",
        )

        self.assertFalse(
            result["evaluation"]["joint_correct"]
        )

    def test_unknown_assessor(self):

        with self.assertRaises(ValueError):

            create_assessor(
                "S9",
                self.settings,
            )

    def test_equivalent_rankings(self):

        result = {
            "case_id": "C01",
            "status": "success",
            "fallback_used": False,
            "final_keys": ["A", "B"],
        }

        comparison = compare_final_rankings(
            result,
            result,
        )

        self.assertTrue(
            comparison["ordered_equivalent"]
        )

    def test_different_order(self):

        production = {
            "case_id": "C01",
            "status": "success",
            "fallback_used": False,
            "final_keys": ["A", "B"],
        }

        experimental = {
            **production,
            "final_keys": ["B", "A"],
        }

        comparison = compare_final_rankings(
            production,
            experimental,
        )

        self.assertTrue(
            comparison["set_equivalent"]
        )

        self.assertFalse(
            comparison["ordered_equivalent"]
        )

    def test_fallback_not_comparable(self):

        production = {
            "case_id": "C01",
            "status": "degraded",
            "fallback_used": True,
            "final_keys": ["A"],
        }

        experimental = {
            **production,
            "status": "success",
            "fallback_used": False,
        }

        comparison = compare_final_rankings(
            production,
            experimental,
        )

        self.assertFalse(
            comparison["comparable"]
        )

        self.assertIsNone(
            comparison["ordered_equivalent"]
        )


if __name__ == "__main__":

    unittest.main()
