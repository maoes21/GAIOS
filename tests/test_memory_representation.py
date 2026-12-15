
import hashlib
import json
import unittest

from core.memory_representation import (
    MemoryRepresentation,
    PRODUCTION_REPRESENTATION,
    PRODUCTION_REPRESENTATION_VERSION,
    render_production_document,
)

from core.vector_sync import (
    DOCUMENT_FORMAT_VERSION,
    memory_document,
    memory_fingerprint,
)


def sample_memory():

    return {
        "id": "memory-123",
        "key": "hardware.gpu",
        "category": "hardware",
        "content": "NVIDIA GeForce RTX 2070",
        "source_type": "user_explicit",
        "source_reference": None,
        "created_at": "2026-12-15 12:00:00",
        "updated_at": "2026-12-15 12:00:00",
    }


class TestProductionCompatibility(unittest.TestCase):

    def test_production_version_unchanged(self):

        self.assertEqual(
            PRODUCTION_REPRESENTATION_VERSION,
            "memory-document-v1",
        )

        self.assertEqual(
            DOCUMENT_FORMAT_VERSION,
            "memory-document-v1",
        )

    def test_exact_document_compatibility(self):

        expected = (
            '{"category":"hardware",'
            '"content":"NVIDIA GeForce RTX 2070",'
            '"key":"hardware.gpu"}'
        )

        self.assertEqual(
            memory_document(sample_memory()),
            expected,
        )

    def test_legacy_fingerprint_compatibility(self):

        memory = sample_memory()

        legacy_document = json.dumps(
            {
                "key": memory["key"],
                "category": memory["category"],
                "content": memory["content"],
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

        expected = hashlib.sha256(
            (
                "memory-document-v1"
                + "\n"
                + legacy_document
            ).encode("utf-8")
        ).hexdigest()

        self.assertEqual(
            memory_fingerprint(memory),
            expected,
        )

    def test_unicode_preserved(self):

        memory = sample_memory()

        memory["content"] = "Roskilde – æøå"

        self.assertIn(
            "Roskilde – æøå",
            memory_document(memory),
        )

    def test_metadata_does_not_change_fingerprint(self):

        memory = sample_memory()

        original = memory_fingerprint(memory)

        memory["id"] = "different-id"

        memory["updated_at"] = (
            "2026-12-16 12:00:00"
        )

        memory["source_reference"] = (
            "different-reference"
        )

        self.assertEqual(
            memory_fingerprint(memory),
            original,
        )

    def test_content_changes_fingerprint(self):

        memory = sample_memory()

        original = memory_fingerprint(memory)

        memory["content"] = "RTX 4070"

        self.assertNotEqual(
            memory_fingerprint(memory),
            original,
        )

    def test_key_changes_fingerprint(self):

        memory = sample_memory()

        original = memory_fingerprint(memory)

        memory["key"] = "hardware.graphics"

        self.assertNotEqual(
            memory_fingerprint(memory),
            original,
        )

    def test_category_changes_fingerprint(self):

        memory = sample_memory()

        original = memory_fingerprint(memory)

        memory["category"] = "fact"

        self.assertNotEqual(
            memory_fingerprint(memory),
            original,
        )

    def test_dictionary_order_does_not_matter(self):

        memory = sample_memory()

        reversed_memory = dict(
            reversed(list(memory.items()))
        )

        self.assertEqual(
            memory_fingerprint(memory),
            memory_fingerprint(reversed_memory),
        )

    def test_wrapper_matches_representation(self):

        memory = sample_memory()

        self.assertEqual(
            memory_document(memory),
            PRODUCTION_REPRESENTATION.render(memory),
        )

        self.assertEqual(
            memory_fingerprint(memory),
            PRODUCTION_REPRESENTATION.fingerprint(
                memory
            ),
        )


class TestExperimentalRepresentation(unittest.TestCase):

    def test_version_change_invalidates_fingerprint(self):

        alternative = MemoryRepresentation(
            version="experimental-v1",
            renderer=render_production_document,
        )

        memory = sample_memory()

        self.assertEqual(
            alternative.render(memory),
            memory_document(memory),
        )

        self.assertNotEqual(
            alternative.fingerprint(memory),
            memory_fingerprint(memory),
        )

    def test_document_change_invalidates_fingerprint(self):

        first = MemoryRepresentation(
            version="experimental-v1",
            renderer=lambda memory: "First document",
        )

        second = MemoryRepresentation(
            version="experimental-v1",
            renderer=lambda memory: "Second document",
        )

        self.assertNotEqual(
            first.fingerprint(sample_memory()),
            second.fingerprint(sample_memory()),
        )

    def test_deterministic_fingerprint(self):

        representation = MemoryRepresentation(
            version="experimental-v1",
            renderer=lambda memory: memory["content"],
        )

        memory = sample_memory()

        self.assertEqual(
            representation.fingerprint(memory),
            representation.fingerprint(memory),
        )

    def test_production_version_is_reserved(self):

        with self.assertRaises(ValueError):

            MemoryRepresentation(
                version="memory-document-v1",
                renderer=lambda memory: memory["content"],
            )

    def test_invalid_versions_rejected(self):

        for version in (
            "",
            " ",
            "UPPERCASE",
            "version\n1",
            "../version",
            "a" * 129,
        ):

            with self.subTest(version=version):

                with self.assertRaises(ValueError):

                    MemoryRepresentation(
                        version=version,
                        renderer=render_production_document,
                    )

    def test_nonstring_version_rejected(self):

        with self.assertRaises(TypeError):

            MemoryRepresentation(
                version=123,
                renderer=render_production_document,
            )

    def test_noncallable_renderer_rejected(self):

        with self.assertRaises(TypeError):

            MemoryRepresentation(
                version="experimental-v1",
                renderer="not callable",
            )

    def test_nonstring_document_rejected(self):

        representation = MemoryRepresentation(
            version="experimental-v1",
            renderer=lambda memory: 123,
        )

        with self.assertRaises(TypeError):

            representation.render(sample_memory())

    def test_empty_document_rejected(self):

        representation = MemoryRepresentation(
            version="experimental-v1",
            renderer=lambda memory: " ",
        )

        with self.assertRaises(ValueError):

            representation.render(sample_memory())


if __name__ == "__main__":

    unittest.main()
