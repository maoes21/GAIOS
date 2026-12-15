
import json
import unittest

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from config.settings import Settings

from core.embeddings import EmbeddingError

from core.memory_representation import (
    MemoryRepresentation,
    PRODUCTION_REPRESENTATION,
)

from core.retrieval_factory import (
    LEXICAL_ONLY_POLICY,
    HYBRID_LEXICAL_POLICY,
    PRODUCTION_SEMANTIC_POLICY,
    PRODUCTION_HYBRID_POLICY,
)

from core.semantic_retrieval import (
    SemanticRetriever,
    SemanticRetrievalPolicy,
)

from core.vector_sync import (
    VectorSynchronizer,
    memory_fingerprint,
)

from benchmarks.experimental_retrieval import (
    BASELINE_CONFIGURATION,
    ExperimentalRetrievalConfiguration,
    open_experimental_workspace,
)


class FakeEmbeddingClient:

    def __init__(self, settings):

        self.settings = settings

        self.documents = []

        self.queries = []

        self.fail_documents = False

    def embed_documents(self, documents):

        if self.fail_documents:

            raise EmbeddingError(
                "Simulated embedding failure"
            )

        self.documents.extend(documents)

        return [
            [1.0, 0.0, 0.0]
            for document in documents
        ]

    def embed_query(self, query):

        self.queries.append(query)

        return [1.0, 0.0, 0.0]


def fake_identity(settings):

    return "test-model@identity-v1"


TEST_REPRESENTATION = MemoryRepresentation(
    version="test-content-v1",
    renderer=lambda memory: memory["content"],
)


TEST_CONFIGURATION = replace(
    BASELINE_CONFIGURATION,
    identifier="TEST",
    representation=TEST_REPRESENTATION,
)


def open_workspace(
    settings=None,
    configuration=BASELINE_CONFIGURATION,
    mode="hybrid",
):

    return open_experimental_workspace(
        settings or Settings(),
        configuration,
        mode=mode,
        embedding_client_factory=FakeEmbeddingClient,
        model_identity_provider=fake_identity,
    )


def seed_gpu(workspace):

    workspace.manager.remember(
        "hardware.gpu",
        "NVIDIA GeForce RTX 2070",
        "hardware",
    )


class TestConfiguration(unittest.TestCase):

    def test_baseline_matches_production(self):

        config = BASELINE_CONFIGURATION

        self.assertIs(
            config.representation,
            PRODUCTION_REPRESENTATION,
        )

        self.assertEqual(
            config.lexical_only_policy,
            LEXICAL_ONLY_POLICY,
        )

        self.assertEqual(
            config.hybrid_lexical_policy,
            HYBRID_LEXICAL_POLICY,
        )

        self.assertEqual(
            config.semantic_policy,
            PRODUCTION_SEMANTIC_POLICY,
        )

        self.assertEqual(
            config.hybrid_policy,
            PRODUCTION_HYBRID_POLICY,
        )

    def test_configuration_is_serializable(self):

        payload = TEST_CONFIGURATION.to_dict()

        self.assertEqual(
            payload["representation_version"],
            "test-content-v1",
        )

        json.dumps(
            payload,
            allow_nan=False,
        )

    def test_invalid_identifier_rejected(self):

        with self.assertRaises(ValueError):

            ExperimentalRetrievalConfiguration(
                identifier=" ",
            )

    def test_invalid_batch_size_rejected(self):

        for size in (0, -1, True, 1.5):

            with self.subTest(size=size):

                with self.assertRaises(ValueError):

                    ExperimentalRetrievalConfiguration(
                        batch_size=size,
                    )

    def test_invalid_representation_rejected(self):

        with self.assertRaises(TypeError):

            ExperimentalRetrievalConfiguration(
                representation="invalid",
            )

    def test_invalid_policy_rejected(self):

        with self.assertRaises(TypeError):

            ExperimentalRetrievalConfiguration(
                semantic_policy="invalid",
            )


class TestWorkspaceIsolation(unittest.TestCase):

    def test_original_paths_not_used(self):

        with TemporaryDirectory() as directory:

            root = Path(directory)

            original = replace(
                Settings(),
                database_path=root / "conversation.db",
                memory_database_path=root / "memory.db",
                vector_database_path=root / "vector.db",
            )

            for path in (
                original.database_path,
                original.memory_database_path,
                original.vector_database_path,
            ):

                path.write_bytes(b"untouched")

            with open_workspace(original) as workspace:

                seed_gpu(workspace)

                workspace.synchronizer.synchronize()

                self.assertNotEqual(
                    workspace.settings.memory_database_path,
                    original.memory_database_path,
                )

                self.assertNotEqual(
                    workspace.settings.vector_database_path,
                    original.vector_database_path,
                )

            for path in (
                original.database_path,
                original.memory_database_path,
                original.vector_database_path,
            ):

                self.assertEqual(
                    path.read_bytes(),
                    b"untouched",
                )

    def test_workspace_removed_after_exit(self):

        with open_workspace() as workspace:

            root = (
                workspace.settings
                .memory_database_path.parent
            )

            self.assertTrue(root.exists())

        self.assertFalse(root.exists())

    def test_workspace_removed_after_exception(self):

        root = None

        with self.assertRaises(RuntimeError):

            with open_workspace() as workspace:

                root = (
                    workspace.settings
                    .memory_database_path.parent
                )

                raise RuntimeError(
                    "Simulated experiment failure"
                )

        self.assertIsNotNone(root)

        self.assertFalse(root.exists())

    def test_workspaces_are_independent(self):

        with open_workspace() as first:

            seed_gpu(first)

            with open_workspace() as second:

                self.assertNotEqual(
                    first.settings.memory_database_path,
                    second.settings.memory_database_path,
                )

                self.assertEqual(
                    second.manager.list_memories(),
                    [],
                )

    def test_lexical_mode_creates_no_vector_database(self):

        with open_workspace(
            mode="lexical",
        ) as workspace:

            self.assertIsNone(
                workspace.synchronizer
            )

            self.assertFalse(
                workspace.settings
                .vector_database_path.exists()
            )

            seed_gpu(workspace)

            results = workspace.service.retrieve(
                "GPU"
            )

            self.assertEqual(
                results[0]["key"],
                "hardware.gpu",
            )

    def test_lexical_mode_never_constructs_embedding_client(
        self,
    ):

        def forbidden_client(settings):

            self.fail(
                "Embedding client must not be constructed"
            )

        with open_experimental_workspace(
            Settings(),
            mode="lexical",
            embedding_client_factory=forbidden_client,
        ) as workspace:

            seed_gpu(workspace)

            workspace.service.retrieve("GPU")

    def test_external_embedding_endpoint_rejected(self):

        settings = replace(
            Settings(),
            embedding_url=(
                "https://example.com/api/embed"
            ),
            allow_external_embeddings=True,
        )

        with self.assertRaises(ValueError):

            with open_workspace(settings):

                self.fail(
                    "External endpoint was accepted"
                )

    def test_external_authorization_disabled(self):

        settings = replace(
            Settings(),
            allow_external_embeddings=True,
        )

        with open_workspace(settings) as workspace:

            self.assertFalse(
                workspace.settings
                .allow_external_embeddings
            )

    def test_invalid_mode_rejected(self):

        with self.assertRaises(ValueError):

            with open_workspace(mode="invalid"):

                self.fail(
                    "Invalid mode was accepted"
                )


class TestRepresentationSynchronization(unittest.TestCase):

    def test_default_fingerprint_compatible(self):

        with open_workspace() as workspace:

            seed_gpu(workspace)

            workspace.synchronizer.synchronize()

            memory = workspace.manager.list_memories()[0]

            record = (
                workspace.synchronizer
                .vector_repository.list_vectors()[0]
            )

            self.assertEqual(
                record.fingerprint,
                memory_fingerprint(memory),
            )

    def test_experimental_document_used(self):

        with open_workspace(
            configuration=TEST_CONFIGURATION,
        ) as workspace:

            seed_gpu(workspace)

            workspace.synchronizer.synchronize()

            client = (
                workspace.synchronizer.embedding_client
            )

            self.assertEqual(
                client.documents,
                ["NVIDIA GeForce RTX 2070"],
            )

    def test_experimental_fingerprint_stored(self):

        with open_workspace(
            configuration=TEST_CONFIGURATION,
        ) as workspace:

            seed_gpu(workspace)

            workspace.synchronizer.synchronize()

            memory = workspace.manager.list_memories()[0]

            record = (
                workspace.synchronizer
                .vector_repository.list_vectors()[0]
            )

            self.assertEqual(
                record.fingerprint,
                TEST_REPRESENTATION.fingerprint(memory),
            )

            self.assertNotEqual(
                record.fingerprint,
                memory_fingerprint(memory),
            )

    def test_unchanged_representation_reuses_vectors(self):

        with open_workspace(
            configuration=TEST_CONFIGURATION,
        ) as workspace:

            seed_gpu(workspace)

            first = (
                workspace.synchronizer.synchronize()
            )

            second = (
                workspace.synchronizer.synchronize()
            )

            self.assertEqual(first.generated, 1)

            self.assertEqual(second.generated, 0)

            self.assertEqual(second.reused, 1)

    def test_version_change_regenerates_vectors(self):

        with open_workspace() as workspace:

            seed_gpu(workspace)

            original = workspace.synchronizer

            original.synchronize()

            changed_representation = MemoryRepresentation(
                version="test-version-v2",
                renderer=PRODUCTION_REPRESENTATION.renderer,
            )

            changed = VectorSynchronizer(
                memory_manager=workspace.manager,
                vector_repository=original.vector_repository,
                embedding_client=original.embedding_client,
                identity_provider=original.identity_provider,
                representation=changed_representation,
            )

            result = changed.synchronize()

            self.assertEqual(result.generated, 1)

            self.assertEqual(result.reused, 0)

            self.assertEqual(
                changed.synchronize().reused,
                1,
            )

    def test_content_correction_regenerates_vector(self):

        with open_workspace(
            configuration=TEST_CONFIGURATION,
        ) as workspace:

            seed_gpu(workspace)

            workspace.synchronizer.synchronize()

            workspace.manager.correct(
                "hardware.gpu",
                "NVIDIA GeForce RTX 4070",
            )

            result = (
                workspace.synchronizer.synchronize()
            )

            self.assertEqual(result.generated, 1)

            self.assertEqual(
                workspace.synchronizer
                .embedding_client.documents[-1],
                "NVIDIA GeForce RTX 4070",
            )

    def test_deleted_memory_removes_vector(self):

        with open_workspace() as workspace:

            seed_gpu(workspace)

            workspace.synchronizer.synchronize()

            workspace.manager.forget(
                "hardware.gpu"
            )

            result = (
                workspace.synchronizer.synchronize()
            )

            self.assertEqual(result.removed, 1)

            self.assertEqual(result.total, 0)

    def test_failed_representation_rebuild_preserves_index(
        self,
    ):

        with open_workspace() as workspace:

            seed_gpu(workspace)

            original = workspace.synchronizer

            original.synchronize()

            before = (
                original.vector_repository.list_vectors()
            )

            original.embedding_client.fail_documents = True

            changed = VectorSynchronizer(
                memory_manager=workspace.manager,
                vector_repository=original.vector_repository,
                embedding_client=original.embedding_client,
                identity_provider=original.identity_provider,
                representation=TEST_REPRESENTATION,
            )

            with self.assertRaises(EmbeddingError):

                changed.synchronize()

            self.assertEqual(
                original.vector_repository.list_vectors(),
                before,
            )


class TestExperimentalSemanticRetrieval(unittest.TestCase):

    def test_semantic_retrieval_uses_correct_fingerprint(self):

        with open_workspace(
            configuration=TEST_CONFIGURATION,
        ) as workspace:

            seed_gpu(workspace)

            semantic = SemanticRetriever(
                workspace.synchronizer,
            )

            results = semantic.retrieve(
                "graphics accelerator"
            )

            self.assertEqual(len(results), 1)

            self.assertEqual(
                results[0]["key"],
                "hardware.gpu",
            )

            self.assertAlmostEqual(
                results[0]["semantic_score"],
                1.0,
            )

    def test_hybrid_retrieval_uses_experimental_vectors(self):

        with open_workspace(
            configuration=TEST_CONFIGURATION,
        ) as workspace:

            seed_gpu(workspace)

            results = workspace.service.retrieve(
                "graphics accelerator"
            )

            self.assertEqual(
                results[0]["key"],
                "hardware.gpu",
            )

            self.assertIn(
                "semantic",
                results[0]["retrieval_methods"],
            )

            self.assertFalse(
                workspace.service
                .last_diagnostics.fallback_used
            )

    def test_custom_semantic_policy_accepted(self):

        configuration = replace(
            TEST_CONFIGURATION,
            semantic_policy=SemanticRetrievalPolicy(
                max_memories=3,
                min_similarity=0.75,
            ),
        )

        with open_workspace(
            configuration=configuration,
        ) as workspace:

            self.assertEqual(
                workspace.configuration
                .semantic_policy.min_similarity,
                0.75,
            )

            seed_gpu(workspace)

            self.assertTrue(
                workspace.service.retrieve(
                    "graphics accelerator"
                )
            )

    def test_retrieval_does_not_modify_memory(self):

        with open_workspace(
            configuration=TEST_CONFIGURATION,
        ) as workspace:

            seed_gpu(workspace)

            before = workspace.manager.list_memories()

            workspace.service.retrieve(
                "graphics accelerator"
            )

            after = workspace.manager.list_memories()

            self.assertEqual(before, after)


if __name__ == "__main__":

    unittest.main()
