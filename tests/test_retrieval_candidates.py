
import copy
import json
import unittest

from config.settings import Settings

from core.memory_representation import (
    PRODUCTION_REPRESENTATION,
)

from core.vector_sync import (
    memory_document,
    memory_fingerprint,
)

from benchmarks.experimental_retrieval import (
    BASELINE_CONFIGURATION,
    open_experimental_workspace,
)

from benchmarks.retrieval_candidates import (
    RETRIEVAL_CANDIDATE_VERSION,
    CANDIDATES,
    RetrievalCandidate,
    memory_fields,
    normalize_key_component,
    split_memory_key,
    render_natural_language,
    render_hierarchical,
    render_content_first,
    get_candidate,
    create_candidate_configuration,
)


def sample_memory():

    return {
        "id": "test-memory-id",
        "key": "hardware.gpu",
        "category": "hardware",
        "content": "NVIDIA GeForce RTX 2070",
        "source_type": "user_explicit",
        "source_reference": "test-source",
        "created_at": "2026-12-15 12:00:00",
        "updated_at": "2026-12-15 12:00:00",
    }


class FakeEmbeddingClient:

    def __init__(self, settings):

        self.settings = settings
        self.documents = []

    def embed_documents(self, documents):

        self.documents.extend(documents)

        return [
            [1.0, 0.0, 0.0]
            for document in documents
        ]

    def embed_query(self, query):

        return [1.0, 0.0, 0.0]


def fake_identity(settings):

    return "test-model@identity-v1"


class TestMemoryFields(unittest.TestCase):

    def test_extract_fields(self):

        self.assertEqual(
            memory_fields(sample_memory()),
            (
                "hardware.gpu",
                "hardware",
                "NVIDIA GeForce RTX 2070",
            ),
        )

    def test_nondictionary_rejected(self):

        with self.assertRaises(TypeError):
            memory_fields("invalid")

    def test_missing_field_rejected(self):

        memory = sample_memory()
        del memory["content"]

        with self.assertRaises(KeyError):
            memory_fields(memory)

    def test_nonstring_field_rejected(self):

        for field in ("key", "category", "content"):

            with self.subTest(field=field):

                memory = sample_memory()
                memory[field] = 123

                with self.assertRaises(TypeError):
                    memory_fields(memory)

    def test_empty_field_rejected(self):

        for field in ("key", "category", "content"):

            with self.subTest(field=field):

                memory = sample_memory()
                memory[field] = " "

                with self.assertRaises(ValueError):
                    memory_fields(memory)

    def test_content_whitespace_preserved(self):

        memory = sample_memory()
        memory["content"] = " First line\nSecond line "

        self.assertEqual(
            memory_fields(memory)[2],
            memory["content"],
        )


class TestKeyInterpretation(unittest.TestCase):

    def test_simple_hierarchy(self):

        self.assertEqual(
            split_memory_key("hardware.gpu"),
            (("hardware",), "gpu"),
        )

    def test_nested_hierarchy(self):

        self.assertEqual(
            split_memory_key(
                "preferences.food.favorite"
            ),
            (
                ("preferences", "food"),
                "favorite",
            ),
        )

    def test_flat_key(self):

        self.assertEqual(
            split_memory_key("timezone"),
            ((), "timezone"),
        )

    def test_underscore_expansion(self):

        self.assertEqual(
            split_memory_key(
                "project.long_term_goal"
            ),
            (("project",), "long term goal"),
        )

    def test_hyphen_expansion(self):

        self.assertEqual(
            split_memory_key(
                "network.backup-server"
            ),
            (("network",), "backup server"),
        )

    def test_repeated_separators(self):

        self.assertEqual(
            normalize_key_component(
                "long___term--goal"
            ),
            "long term goal",
        )

    def test_whitespace_normalization(self):

        self.assertEqual(
            normalize_key_component(
                "  long   term   goal  "
            ),
            "long term goal",
        )

    def test_empty_hierarchy_components(self):

        self.assertEqual(
            split_memory_key(".project..goal."),
            (("project",), "goal"),
        )

    def test_separator_only_key_preserved(self):

        self.assertEqual(
            split_memory_key("..."),
            ((), "..."),
        )

    def test_unicode_key_preserved(self):

        self.assertEqual(
            split_memory_key("præference.mad"),
            (("præference",), "mad"),
        )

    def test_empty_key_rejected(self):

        with self.assertRaises(ValueError):
            split_memory_key(" ")

    def test_nonstring_key_rejected(self):

        with self.assertRaises(TypeError):
            split_memory_key(None)


class TestDocumentRendering(unittest.TestCase):

    def test_r0_exact_production_document(self):

        memory = sample_memory()

        self.assertEqual(
            get_candidate("R0")
            .representation.render(memory),
            memory_document(memory),
        )

    def test_r1_exact_document(self):

        self.assertEqual(
            render_natural_language(sample_memory()),
            (
                "Category: hardware\n"
                "Subject: hardware.gpu\n"
                "Information: NVIDIA GeForce RTX 2070"
            ),
        )

    def test_r2_exact_document(self):

        self.assertEqual(
            render_hierarchical(sample_memory()),
            (
                "Category: hardware\n"
                "Domain: hardware\n"
                "Subject: gpu\n"
                "Information: NVIDIA GeForce RTX 2070"
            ),
        )

    def test_r3_exact_document(self):

        self.assertEqual(
            render_content_first(sample_memory()),
            (
                "NVIDIA GeForce RTX 2070\n\n"
                "Subject: gpu\n"
                "Domain: hardware\n"
                "Category: hardware"
            ),
        )

    def test_flat_key_omits_domain(self):

        memory = sample_memory()
        memory["key"] = "timezone"

        for renderer in (
            render_hierarchical,
            render_content_first,
        ):

            with self.subTest(renderer=renderer):

                self.assertNotIn(
                    "Domain:",
                    renderer(memory),
                )

    def test_nested_domains_preserved(self):

        memory = sample_memory()
        memory["key"] = "preferences.food.favorite"

        for renderer in (
            render_hierarchical,
            render_content_first,
        ):

            with self.subTest(renderer=renderer):

                document = renderer(memory)

                self.assertIn(
                    "Domain: preferences / food",
                    document,
                )

                self.assertIn(
                    "Subject: favorite",
                    document,
                )

    def test_unicode_content_preserved(self):

        memory = sample_memory()
        memory["content"] = "Roskilde – æøå"

        for candidate in CANDIDATES:

            with self.subTest(
                candidate=candidate.identifier
            ):

                self.assertIn(
                    memory["content"],
                    candidate.representation.render(
                        memory
                    ),
                )

    def test_multiline_content_preserved(self):

        memory = sample_memory()
        memory["content"] = (
            "First line\nSecond line\nThird line"
        )

        for candidate in CANDIDATES[1:]:

            with self.subTest(
                candidate=candidate.identifier
            ):

                self.assertIn(
                    memory["content"],
                    candidate.representation.render(
                        memory
                    ),
                )

        production = json.loads(
            PRODUCTION_REPRESENTATION.render(memory)
        )

        self.assertEqual(
            production["content"],
            memory["content"],
        )

    def test_no_memory_mutation(self):

        memory = sample_memory()
        before = copy.deepcopy(memory)

        for candidate in CANDIDATES:

            candidate.representation.render(memory)

            self.assertEqual(memory, before)

    def test_internal_metadata_not_rendered(self):

        memory = sample_memory()

        for candidate in CANDIDATES:

            document = (
                candidate.representation.render(memory)
            )

            for field in (
                "id",
                "source_type",
                "source_reference",
                "created_at",
                "updated_at",
            ):

                with self.subTest(
                    candidate=candidate.identifier,
                    field=field,
                ):

                    self.assertNotIn(
                        memory[field],
                        document,
                    )

    def test_content_first_ordering(self):

        memory = sample_memory()

        self.assertTrue(
            render_content_first(memory).startswith(
                memory["content"]
            )
        )

    def test_no_hardware_specific_aliases(self):

        memory = sample_memory()

        for candidate in CANDIDATES:

            document = (
                candidate.representation.render(memory)
            ).casefold()

            self.assertNotIn(
                "graphics accelerator",
                document,
            )

            self.assertNotIn(
                "graphics processing unit",
                document,
            )

    def test_generalization_across_categories(self):

        examples = (
            (
                "preferences.food.favorite",
                "preference",
                "Rye bread",
            ),
            (
                "project.long_term_goal",
                "goal",
                "Build a distributed assistant",
            ),
            (
                "development.editor",
                "decision",
                "Visual Studio Code",
            ),
            (
                "travel.destination",
                "fact",
                "Kyoto",
            ),
        )

        for key, category, content in examples:

            memory = {
                "key": key,
                "category": category,
                "content": content,
            }

            for candidate in CANDIDATES:

                with self.subTest(
                    key=key,
                    candidate=candidate.identifier,
                ):

                    document = (
                        candidate.representation.render(
                            memory
                        )
                    )

                    self.assertIn(content, document)
                    self.assertIn(category, document)


class TestCandidateRegistry(unittest.TestCase):

    def test_registry_version(self):

        self.assertEqual(
            RETRIEVAL_CANDIDATE_VERSION,
            "1.0.0",
        )

    def test_candidate_identifiers(self):

        self.assertEqual(
            tuple(
                candidate.identifier
                for candidate in CANDIDATES
            ),
            ("R0", "R1", "R2", "R3"),
        )

    def test_unique_representation_versions(self):

        versions = {
            candidate.representation.version
            for candidate in CANDIDATES
        }

        self.assertEqual(len(versions), 4)

    def test_unknown_candidate_rejected(self):

        with self.assertRaises(ValueError):
            get_candidate("R99")

    def test_nonstring_identifier_rejected(self):

        with self.assertRaises(TypeError):
            get_candidate(0)

    def test_invalid_candidate_identifier(self):

        with self.assertRaises(ValueError):

            RetrievalCandidate(
                identifier="invalid",
                description="Test",
                hypothesis="Test",
                representation=PRODUCTION_REPRESENTATION,
            )

    def test_empty_candidate_metadata(self):

        with self.assertRaises(ValueError):

            RetrievalCandidate(
                identifier="R9",
                description="",
                hypothesis="Test",
                representation=PRODUCTION_REPRESENTATION,
            )

    def test_invalid_candidate_representation(self):

        with self.assertRaises(TypeError):

            RetrievalCandidate(
                identifier="R9",
                description="Test",
                hypothesis="Test",
                representation=None,
            )

    def test_r0_configuration_matches_baseline(self):

        self.assertEqual(
            create_candidate_configuration("R0"),
            BASELINE_CONFIGURATION,
        )

    def test_all_retrieval_policies_unchanged(self):

        baseline = BASELINE_CONFIGURATION.to_dict()

        for candidate in CANDIDATES:

            configuration = (
                candidate.create_configuration()
                .to_dict()
            )

            for field in (
                "lexical_only_policy",
                "hybrid_lexical_policy",
                "semantic_policy",
                "hybrid_policy",
                "batch_size",
            ):

                with self.subTest(
                    candidate=candidate.identifier,
                    field=field,
                ):

                    self.assertEqual(
                        configuration[field],
                        baseline[field],
                    )

    def test_candidate_metadata_serializable(self):

        for candidate in CANDIDATES:

            metadata = candidate.to_dict()

            self.assertEqual(
                metadata["identifier"],
                candidate.identifier,
            )

            self.assertEqual(
                metadata["representation_version"],
                candidate.representation.version,
            )

            json.dumps(
                metadata,
                allow_nan=False,
            )

    def test_r0_fingerprint_compatibility(self):

        memory = sample_memory()

        self.assertEqual(
            get_candidate("R0")
            .representation.fingerprint(memory),
            memory_fingerprint(memory),
        )

    def test_candidate_fingerprints_are_distinct(self):

        memory = sample_memory()

        fingerprints = {
            candidate.representation.fingerprint(
                memory
            )
            for candidate in CANDIDATES
        }

        self.assertEqual(len(fingerprints), 4)

    def test_deterministic_rendering_and_fingerprints(self):

        memory = sample_memory()

        for candidate in CANDIDATES:

            representation = candidate.representation

            first_document = representation.render(memory)

            first_fingerprint = (
                representation.fingerprint(memory)
            )

            for _ in range(3):

                self.assertEqual(
                    representation.render(memory),
                    first_document,
                )

                self.assertEqual(
                    representation.fingerprint(memory),
                    first_fingerprint,
                )


class TestCandidateIntegration(unittest.TestCase):

    def test_all_candidates_synchronize_and_retrieve(self):

        for candidate in CANDIDATES:

            with self.subTest(
                candidate=candidate.identifier
            ):

                with open_experimental_workspace(
                    Settings(),
                    candidate.create_configuration(),
                    embedding_client_factory=(
                        FakeEmbeddingClient
                    ),
                    model_identity_provider=(
                        fake_identity
                    ),
                ) as workspace:

                    workspace.manager.remember(
                        "hardware.gpu",
                        "NVIDIA GeForce RTX 2070",
                        "hardware",
                    )

                    before = (
                        workspace.manager.list_memories()
                    )

                    first = (
                        workspace.synchronizer.synchronize()
                    )

                    self.assertEqual(first.generated, 1)

                    memory = before[0]

                    expected = (
                        candidate.representation.render(
                            memory
                        )
                    )

                    self.assertEqual(
                        workspace.synchronizer
                        .embedding_client.documents,
                        [expected],
                    )

                    record = (
                        workspace.synchronizer
                        .vector_repository.list_vectors()[0]
                    )

                    self.assertEqual(
                        record.fingerprint,
                        candidate.representation
                        .fingerprint(memory),
                    )

                    second = (
                        workspace.synchronizer.synchronize()
                    )

                    self.assertEqual(second.reused, 1)
                    self.assertEqual(second.generated, 0)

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

                    self.assertEqual(
                        workspace.manager.list_memories(),
                        before,
                    )

    def test_candidate_workspaces_are_isolated(self):

        roots = []

        for candidate in CANDIDATES:

            with open_experimental_workspace(
                Settings(),
                candidate.create_configuration(),
                embedding_client_factory=(
                    FakeEmbeddingClient
                ),
                model_identity_provider=(
                    fake_identity
                ),
            ) as workspace:

                root = (
                    workspace.settings
                    .memory_database_path.parent
                )

                self.assertEqual(
                    workspace.manager.list_memories(),
                    [],
                )

                self.assertNotIn(root, roots)

                roots.append(root)

                workspace.manager.remember(
                    "test.memory",
                    "Synthetic information",
                    "general",
                )

                workspace.synchronizer.synchronize()

            self.assertFalse(root.exists())


if __name__ == "__main__":

    unittest.main()
