import unittest

from scripts.investigate_retrieval import (
    DOCUMENT_FORMATS,
    MEMORIES,
    QUERIES,
    describe_expected_candidate,
    evaluate_threshold,
    fixture_fingerprint,
    float32_vector,
    format_document,
    format_query,
    rank_candidates,
    select_candidates,
)

from core.vector_sync import memory_document


class TestDocumentFormats(unittest.TestCase):

    def setUp(self):

        self.memory = MEMORIES[0]

    def test_production_format_matches_core(self):

        self.assertEqual(
            format_document(
                self.memory,
                "production",
            ),
            memory_document(self.memory),
        )

    def test_content_only(self):

        self.assertEqual(
            format_document(
                self.memory,
                "content_only",
            ),
            self.memory["content"],
        )

    def test_natural_language(self):

        self.assertEqual(
            format_document(
                self.memory,
                "natural_language",
            ),
            "hardware gpu: NVIDIA GeForce RTX 2070",
        )

    def test_alias_enriched(self):

        result = format_document(
            self.memory,
            "alias_enriched",
        )

        self.assertIn(
            "graphics accelerator",
            result,
        )

        self.assertIn(
            self.memory["content"],
            result,
        )

    def test_all_memory_formats_supported(self):

        for memory in MEMORIES:

            for document_format in DOCUMENT_FORMATS:

                with self.subTest(
                    key=memory["key"],
                    format=document_format,
                ):

                    self.assertTrue(
                        format_document(
                            memory,
                            document_format,
                        )
                    )

    def test_unknown_document_format(self):

        with self.assertRaises(ValueError):

            format_document(
                self.memory,
                "invalid",
            )


class TestQueryFormats(unittest.TestCase):

    def test_original_query_preserved(self):

        query = "What GPU do I have?"

        self.assertEqual(
            format_query(query, "original"),
            query,
        )

    def test_keyword_query(self):

        self.assertEqual(
            format_query(
                "Which graphics accelerator "
                "is installed in my computer?",
                "keyword_only",
            ),
            "accelerator computer graphics installed",
        )

    def test_keyword_order_is_deterministic(self):

        self.assertEqual(
            format_query(
                "GPU graphics GPU",
                "keyword_only",
            ),
            "gpu graphics",
        )

    def test_unknown_query_format(self):

        with self.assertRaises(ValueError):

            format_query(
                "GPU",
                "invalid",
            )


class TestVectorPrecision(unittest.TestCase):

    def test_exact_float32_values(self):

        self.assertEqual(
            float32_vector([1.0, 0.5, -0.25]),
            [1.0, 0.5, -0.25],
        )

    def test_float32_rounding(self):

        original = [0.123456789123]

        converted = float32_vector(original)

        self.assertNotEqual(
            converted,
            original,
        )

        self.assertAlmostEqual(
            converted[0],
            original[0],
            places=7,
        )


class TestCandidateRanking(unittest.TestCase):

    def test_raw_ranking_preserves_all_candidates(self):

        ranked = rank_candidates(
            [1.0, 0.0],
            {
                "relevant": [1.0, 0.0],
                "unrelated": [0.0, 1.0],
                "opposite": [-1.0, 0.0],
            },
        )

        self.assertEqual(
            [item["key"] for item in ranked],
            [
                "relevant",
                "unrelated",
                "opposite",
            ],
        )

        self.assertEqual(
            [item["similarity"] for item in ranked],
            [1.0, 0.0, -1.0],
        )

    def test_ties_sorted_by_key(self):

        ranked = rank_candidates(
            [1.0, 0.0],
            {
                "b": [1.0, 0.0],
                "a": [1.0, 0.0],
            },
        )

        self.assertEqual(
            [item["key"] for item in ranked],
            ["a", "b"],
        )

    def test_threshold_is_inclusive(self):

        ranked = [
            {
                "key": "a",
                "similarity": 0.63,
            },
            {
                "key": "b",
                "similarity": 0.629,
            },
        ]

        selected = select_candidates(
            ranked,
            0.63,
            10,
        )

        self.assertEqual(
            [item["key"] for item in selected],
            ["a"],
        )

    def test_candidate_limit(self):

        ranked = [
            {
                "key": "a",
                "similarity": 0.9,
            },
            {
                "key": "b",
                "similarity": 0.8,
            },
        ]

        selected = select_candidates(
            ranked,
            0.63,
            1,
        )

        self.assertEqual(
            len(selected),
            1,
        )

    def test_expected_candidate_details(self):

        ranked = [
            {
                "key": "other",
                "similarity": 0.7,
            },
            {
                "key": "expected",
                "similarity": 0.6,
            },
        ]

        details = describe_expected_candidate(
            ranked,
            "expected",
        )

        self.assertEqual(
            details["expected_rank"],
            2,
        )

        self.assertEqual(
            details["expected_similarity"],
            0.6,
        )

    def test_negative_case_details(self):

        self.assertEqual(
            describe_expected_candidate(
                [],
                None,
            ),
            {
                "expected_rank": None,
                "expected_similarity": None,
            },
        )

    def test_missing_expected_candidate(self):

        with self.assertRaises(ValueError):

            describe_expected_candidate(
                [],
                "missing",
            )


class TestThresholdEvaluation(unittest.TestCase):

    def setUp(self):

        self.results = [
            {
                "expected": "gpu",
                "ranked": [
                    {
                        "key": "gpu",
                        "similarity": 0.7,
                    },
                    {
                        "key": "cpu",
                        "similarity": 0.6,
                    },
                ],
            },
            {
                "expected": "cpu",
                "ranked": [
                    {
                        "key": "gpu",
                        "similarity": 0.65,
                    },
                    {
                        "key": "cpu",
                        "similarity": 0.61,
                    },
                ],
            },
            {
                "expected": None,
                "ranked": [
                    {
                        "key": "gpu",
                        "similarity": 0.59,
                    },
                ],
            },
        ]

    def test_production_threshold(self):

        metrics = evaluate_threshold(
            self.results,
            0.63,
            10,
        )

        self.assertEqual(
            metrics["recall"],
            0.5,
        )

        self.assertEqual(
            metrics["top1_accuracy"],
            0.5,
        )

        self.assertEqual(
            metrics["false_positive_rate"],
            0.0,
        )

    def test_lower_threshold_improves_recall(self):

        metrics = evaluate_threshold(
            self.results,
            0.60,
            10,
        )

        self.assertEqual(
            metrics["recall"],
            1.0,
        )

        self.assertEqual(
            metrics["top1_accuracy"],
            0.5,
        )

    def test_lower_threshold_can_create_false_positives(self):

        metrics = evaluate_threshold(
            self.results,
            0.55,
            10,
        )

        self.assertEqual(
            metrics["false_positive_rate"],
            1.0,
        )

    def test_irrelevant_candidate_count(self):

        metrics = evaluate_threshold(
            self.results,
            0.60,
            10,
        )

        self.assertEqual(
            metrics["irrelevant_candidates"],
            2,
        )

    def test_empty_evaluation(self):

        metrics = evaluate_threshold(
            [],
            0.63,
            10,
        )

        self.assertIsNone(
            metrics["recall"]
        )

        self.assertIsNone(
            metrics["false_positive_rate"]
        )


class TestInvestigationFixtures(unittest.TestCase):

    def test_memory_keys_are_unique(self):

        keys = [
            memory["key"]
            for memory in MEMORIES
        ]

        self.assertEqual(
            len(keys),
            len(set(keys)),
        )

    def test_query_ids_are_unique(self):

        ids = [
            case["id"]
            for case in QUERIES
        ]

        self.assertEqual(
            len(ids),
            len(set(ids)),
        )

    def test_expected_keys_exist(self):

        keys = {
            memory["key"]
            for memory in MEMORIES
        }

        for case in QUERIES:

            if case["expected"] is not None:

                self.assertIn(
                    case["expected"],
                    keys,
                )

    def test_fixture_fingerprint(self):

        first = fixture_fingerprint()
        second = fixture_fingerprint()

        self.assertEqual(
            first,
            second,
        )

        self.assertEqual(
            len(first),
            64,
        )

    def test_all_queries_have_keywords(self):

        for case in QUERIES:

            self.assertTrue(
                format_query(
                    case["query"],
                    "keyword_only",
                )
            )


if __name__ == "__main__":
    unittest.main()