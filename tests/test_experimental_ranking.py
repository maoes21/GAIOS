
import unittest

from unittest.mock import Mock

from benchmarks.candidate_cache import (
    CandidateScore,
)

from benchmarks.experimental_ranking import (
    ExperimentalRankingPolicy,
    rank_candidates,
)

from core.hybrid_retrieval import (
    HybridRetriever,
)


class TestExperimentalRanking(unittest.TestCase):

    def setUp(self):

        self.candidates = (
            CandidateScore(
                "development.os",
                0,
                0.7389,
            ),
            CandidateScore(
                "project.gaios",
                3,
                0.6345,
            ),
        )

    def test_standard_rrf(self):

        results = rank_candidates(
            self.candidates,
            ExperimentalRankingPolicy(),
        )

        self.assertEqual(
            results[0]["key"],
            "project.gaios",
        )

        self.assertAlmostEqual(
            results[0]["hybrid_score"],
            1 / 11 + 1 / 12,
        )

    def test_weighted_rrf(self):

        results = rank_candidates(
            self.candidates,
            ExperimentalRankingPolicy(
                algorithm="weighted_rrf",
                lexical_weight=0.5,
            ),
        )

        self.assertAlmostEqual(
            results[0]["hybrid_score"],
            0.5 / 11 + 1 / 12,
        )

    def test_score_aware_rrf(self):

        results = rank_candidates(
            self.candidates,
            ExperimentalRankingPolicy(
                algorithm="score_aware_rrf",
                lexical_weight=0.25,
            ),
        )

        self.assertEqual(
            results[0]["key"],
            "development.os",
        )

        self.assertAlmostEqual(
            results[0]["hybrid_score"],
            0.7389 / 11,
        )

    def test_threshold_filtering(self):

        results = rank_candidates(
            self.candidates,
            ExperimentalRankingPolicy(
                semantic_threshold=0.65,
                algorithm="weighted_rrf",
                lexical_weight=0.5,
            ),
        )

        self.assertEqual(
            results[0]["key"],
            "development.os",
        )

        self.assertIsNone(
            results[1]["semantic_score"]
        )

    def test_threshold_inclusive(self):

        results = rank_candidates(
            (CandidateScore("memory", 0, 0.63),),
            ExperimentalRankingPolicy(),
        )

        self.assertEqual(len(results), 1)

    def test_lower_threshold_recovers_candidate(self):

        candidates = (
            CandidateScore("memory", 0, 0.60),
        )

        self.assertEqual(
            rank_candidates(
                candidates,
                ExperimentalRankingPolicy(),
            ),
            [],
        )

        self.assertEqual(
            len(rank_candidates(
                candidates,
                ExperimentalRankingPolicy(
                    semantic_threshold=0.55
                ),
            )),
            1,
        )

    def test_lexical_only(self):

        results = rank_candidates(
            (CandidateScore("memory", 5),),
            ExperimentalRankingPolicy(),
        )

        self.assertEqual(
            results[0]["retrieval_methods"],
            ["lexical"],
        )

    def test_semantic_only(self):

        results = rank_candidates(
            (CandidateScore("memory", 0, 0.8),),
            ExperimentalRankingPolicy(),
        )

        self.assertEqual(
            results[0]["retrieval_methods"],
            ["semantic"],
        )

    def test_empty_candidates(self):

        self.assertEqual(
            rank_candidates(
                (),
                ExperimentalRankingPolicy(),
            ),
            [],
        )

    def test_final_result_limit(self):

        candidates = tuple(
            CandidateScore(
                f"memory.{index}",
                5,
                0.8,
            )
            for index in range(10)
        )

        results = rank_candidates(
            candidates,
            ExperimentalRankingPolicy(
                max_memories=3,
            ),
        )

        self.assertEqual(len(results), 3)

    def test_lexical_candidate_limit(self):

        candidates = (
            CandidateScore("a", 5),
            CandidateScore("b", 3),
        )

        results = rank_candidates(
            candidates,
            ExperimentalRankingPolicy(
                lexical_limit=1,
            ),
        )

        self.assertEqual(
            [result["key"] for result in results],
            ["a"],
        )

    def test_semantic_candidate_limit(self):

        candidates = (
            CandidateScore("a", 0, 0.8),
            CandidateScore("b", 0, 0.7),
        )

        results = rank_candidates(
            candidates,
            ExperimentalRankingPolicy(
                semantic_limit=1,
            ),
        )

        self.assertEqual(
            [result["key"] for result in results],
            ["a"],
        )

    def test_deterministic_ties(self):

        candidates = (
            CandidateScore("b", 5),
            CandidateScore("a", 0, 0.8),
        )

        results = rank_candidates(
            candidates,
            ExperimentalRankingPolicy(),
        )

        self.assertEqual(
            [result["key"] for result in results],
            ["a", "b"],
        )

    def test_duplicate_candidates_rejected(self):

        with self.assertRaises(ValueError):

            rank_candidates(
                (
                    CandidateScore("a", 5),
                    CandidateScore("a", 3),
                ),
                ExperimentalRankingPolicy(),
            )

    def test_invalid_semantic_score(self):

        with self.assertRaises(ValueError):

            rank_candidates(
                (
                    CandidateScore(
                        "a",
                        0,
                        float("nan"),
                    ),
                ),
                ExperimentalRankingPolicy(),
            )

    def test_invalid_lexical_score(self):

        with self.assertRaises(ValueError):

            rank_candidates(
                (CandidateScore("a", -1),),
                ExperimentalRankingPolicy(),
            )

    def test_invalid_policy(self):

        for arguments in (
            {"algorithm": "unknown"},
            {"semantic_threshold": 1.1},
            {"lexical_weight": 0},
            {"rank_constant": 0},
            {"max_memories": 0},
            {"lexical_saturation": float("nan")},
            {"lexical_weight": 0.5},
        ):

            with self.subTest(arguments=arguments):

                with self.assertRaises(ValueError):

                    ExperimentalRankingPolicy(
                        **arguments
                    )

    def test_existing_hybrid_equivalence(self):

        memories = [
            {
                "id": "memory-1",
                "key": "development.os",
                "category": "development",
                "content": "Native Windows",
            },
            {
                "id": "memory-2",
                "key": "project.gaios",
                "category": "project",
                "content": "Develop local AI",
            },
        ]

        manager = Mock()

        manager.list_memories.return_value = (
            memories
        )

        lexical = Mock()

        lexical.manager = manager

        lexical.tokenize.return_value = {
            "develop"
        }

        lexical.retrieve.return_value = [
            {
                **memories[1],
                "relevance_score": 3,
            }
        ]

        semantic = Mock()

        semantic.manager = manager

        semantic.retrieve.return_value = [
            {
                **memories[0],
                "semantic_score": 0.7389,
            },
            {
                **memories[1],
                "semantic_score": 0.6345,
            },
        ]

        operational = HybridRetriever(
            lexical,
            semantic,
        ).retrieve("develop")

        experimental = rank_candidates(
            self.candidates,
            ExperimentalRankingPolicy(),
        )

        self.assertEqual(
            [item["key"] for item in operational],
            [item["key"] for item in experimental],
        )

        for original, reproduced in zip(
            operational,
            experimental,
        ):

            for field in (
                "hybrid_score",
                "lexical_score",
                "semantic_score",
                "lexical_rank",
                "semantic_rank",
                "retrieval_methods",
            ):

                self.assertEqual(
                    original[field],
                    reproduced[field],
                )


if __name__ == "__main__":
    unittest.main()
