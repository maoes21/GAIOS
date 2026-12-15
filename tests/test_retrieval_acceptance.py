
import json
import unittest

from dataclasses import replace

from benchmarks.retrieval_acceptance import (
    ACCEPTANCE_VERSION,
    POLICIES,
    AcceptancePolicy,
    evaluate_acceptance,
    get_policy,
)


def candidate(key, score):

    return {
        "key": key,
        "semantic_score": score,
        "content": f"Content for {key}",
    }


def lexical(key, score=1):

    return {
        "key": key,
        "relevance_score": score,
    }


class TestAcceptancePolicy(unittest.TestCase):

    def test_candidate_identifiers(self):

        self.assertEqual(
            [policy.identifier for policy in POLICIES],
            ["A0", "A1", "A2", "A3", "A4"],
        )

    def test_production_threshold(self):

        self.assertEqual(
            get_policy("A0").threshold,
            0.63,
        )

    def test_relaxed_threshold(self):

        self.assertEqual(
            get_policy("A1").threshold,
            0.60,
        )

    def test_unknown_policy(self):

        with self.assertRaises(ValueError):

            get_policy("unknown")

    def test_unknown_strategy(self):

        with self.assertRaises(ValueError):

            AcceptancePolicy(
                "invalid",
                "unknown",
            )

    def test_invalid_identifier(self):

        with self.assertRaises(ValueError):

            AcceptancePolicy(
                "",
                "absolute",
            )

    def test_invalid_thresholds(self):

        for value in (
            -0.1,
            1.1,
            float("nan"),
            float("inf"),
        ):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    replace(
                        get_policy("A0"),
                        threshold=value,
                    )

    def test_invalid_numeric_types(self):

        for value in (
            True,
            "0.63",
            None,
        ):

            with self.subTest(value=value):

                with self.assertRaises(TypeError):

                    replace(
                        get_policy("A0"),
                        threshold=value,
                    )

    def test_invalid_recovery_floor(self):

        with self.assertRaises(ValueError):

            replace(
                get_policy("A3"),
                recovery_floor=0.70,
            )

    def test_invalid_margin(self):

        with self.assertRaises(ValueError):

            replace(
                get_policy("A2"),
                minimum_margin=-0.1,
            )

    def test_invalid_result_limit(self):

        with self.assertRaises(ValueError):

            replace(
                get_policy("A0"),
                max_memories=0,
            )

    def test_invalid_result_limit_type(self):

        with self.assertRaises(TypeError):

            replace(
                get_policy("A0"),
                max_memories=True,
            )

    def test_policy_serialization(self):

        data = get_policy("A0").to_dict()

        self.assertEqual(
            data["version"],
            ACCEPTANCE_VERSION,
        )

        self.assertEqual(
            data["identifier"],
            "A0",
        )


class TestAcceptanceEngine(unittest.TestCase):

    def evaluate(
        self,
        identifier,
        candidates,
        lexical_results=(),
    ):

        return evaluate_acceptance(
            candidates,
            get_policy(identifier),
            lexical_results,
        )

    def test_absolute_acceptance(self):

        result = self.evaluate(
            "A0",
            [
                candidate("a", 0.70),
                candidate("b", 0.62),
            ],
        )

        self.assertEqual(
            result.accepted_keys,
            ["a"],
        )

    def test_inclusive_threshold(self):

        result = self.evaluate(
            "A0",
            [candidate("a", 0.63)],
        )

        self.assertEqual(
            result.accepted_keys,
            ["a"],
        )

    def test_relaxed_recovery(self):

        result = self.evaluate(
            "A1",
            [candidate("a", 0.61)],
        )

        self.assertEqual(
            result.accepted_keys,
            ["a"],
        )

    def test_relative_margin_acceptance(self):

        result = self.evaluate(
            "A2",
            [
                candidate("a", 0.61),
                candidate("b", 0.54),
            ],
        )

        self.assertEqual(
            result.accepted_keys,
            ["a"],
        )

    def test_relative_margin_rejection(self):

        result = self.evaluate(
            "A2",
            [
                candidate("a", 0.70),
                candidate("b", 0.68),
            ],
        )

        self.assertEqual(
            result.accepted_keys,
            [],
        )

    def test_relative_floor_rejection(self):

        result = self.evaluate(
            "A2",
            [
                candidate("a", 0.50),
                candidate("b", 0.30),
            ],
        )

        self.assertEqual(
            result.accepted_keys,
            [],
        )

    def test_relative_accepts_only_top(self):

        result = self.evaluate(
            "A2",
            [
                candidate("a", 0.90),
                candidate("b", 0.80),
            ],
        )

        self.assertEqual(
            result.accepted_keys,
            ["a"],
        )

    def test_single_candidate_margin_unavailable(self):

        result = self.evaluate(
            "A2",
            [candidate("a", 0.80)],
        )

        self.assertIsNone(
            result.top_margin
        )

        self.assertEqual(
            result.decisions[0].reason,
            "margin_unavailable",
        )

    def test_conditional_recovery(self):

        result = self.evaluate(
            "A3",
            [
                candidate("a", 0.61),
                candidate("b", 0.54),
            ],
        )

        self.assertEqual(
            result.accepted_keys,
            ["a"],
        )

        self.assertEqual(
            result.decisions[0].reason,
            "conditional_recovery",
        )

    def test_conditional_preserves_absolute(self):

        result = self.evaluate(
            "A3",
            [
                candidate("a", 0.70),
                candidate("b", 0.69),
            ],
        )

        self.assertEqual(
            result.accepted_keys,
            ["a", "b"],
        )

    def test_conditional_rejects_small_margin(self):

        result = self.evaluate(
            "A3",
            [
                candidate("a", 0.61),
                candidate("b", 0.60),
            ],
        )

        self.assertEqual(
            result.accepted_keys,
            [],
        )

    def test_conditional_requires_floor(self):

        result = self.evaluate(
            "A3",
            [
                candidate("a", 0.59),
                candidate("b", 0.30),
            ],
        )

        self.assertEqual(
            result.accepted_keys,
            [],
        )

    def test_lexical_recovery(self):

        result = self.evaluate(
            "A4",
            [candidate("a", 0.61)],
            [lexical("a")],
        )

        self.assertEqual(
            result.accepted_keys,
            ["a"],
        )

        self.assertEqual(
            result.decisions[0].reason,
            "lexical_corroboration",
        )

    def test_lexical_without_corroboration(self):

        result = self.evaluate(
            "A4",
            [candidate("a", 0.61)],
        )

        self.assertEqual(
            result.accepted_keys,
            [],
        )

    def test_lexical_preserves_absolute(self):

        result = self.evaluate(
            "A4",
            [candidate("a", 0.70)],
        )

        self.assertEqual(
            result.accepted_keys,
            ["a"],
        )

    def test_lexical_requires_floor(self):

        result = self.evaluate(
            "A4",
            [candidate("a", 0.59)],
            [lexical("a")],
        )

        self.assertEqual(
            result.accepted_keys,
            [],
        )

    def test_lexical_zero_score_not_corroboration(self):

        result = self.evaluate(
            "A4",
            [candidate("a", 0.61)],
            [lexical("a", 0)],
        )

        self.assertEqual(
            result.accepted_keys,
            [],
        )

    def test_lexical_only_candidate_not_injected(self):

        result = self.evaluate(
            "A4",
            [],
            [lexical("a")],
        )

        self.assertEqual(
            result.accepted_keys,
            [],
        )

    def test_lexical_recovers_multiple_candidates(self):

        result = self.evaluate(
            "A4",
            [
                candidate("a", 0.62),
                candidate("b", 0.61),
            ],
            [
                lexical("a"),
                lexical("b"),
            ],
        )

        self.assertEqual(
            result.accepted_keys,
            ["a", "b"],
        )

    def test_deterministic_ordering(self):

        result = self.evaluate(
            "A0",
            [
                candidate("b", 0.70),
                candidate("a", 0.70),
                candidate("c", 0.80),
            ],
        )

        self.assertEqual(
            result.accepted_keys,
            ["c", "a", "b"],
        )

    def test_result_limit(self):

        result = evaluate_acceptance(
            [
                candidate("a", 0.80),
                candidate("b", 0.70),
            ],
            replace(
                get_policy("A0"),
                max_memories=1,
            ),
        )

        self.assertEqual(
            result.accepted_keys,
            ["a"],
        )

        self.assertEqual(
            result.decisions[1].reason,
            "result_limit",
        )

    def test_empty_pool(self):

        for policy in POLICIES:

            with self.subTest(
                policy=policy.identifier
            ):

                result = evaluate_acceptance(
                    [],
                    policy,
                )

                self.assertEqual(
                    result.accepted_keys,
                    [],
                )

                self.assertIsNone(
                    result.top_margin
                )

    def test_negative_similarity(self):

        result = self.evaluate(
            "A0",
            [candidate("a", -0.50)],
        )

        self.assertEqual(
            result.accepted_keys,
            [],
        )

    def test_duplicate_keys(self):

        with self.assertRaises(ValueError):

            self.evaluate(
                "A0",
                [
                    candidate("a", 0.80),
                    candidate("a", 0.70),
                ],
            )

    def test_invalid_similarity(self):

        for value in (
            float("nan"),
            float("inf"),
            1.1,
            -1.1,
        ):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    self.evaluate(
                        "A0",
                        [candidate("a", value)],
                    )

    def test_invalid_similarity_type(self):

        with self.assertRaises(TypeError):

            self.evaluate(
                "A0",
                [candidate("a", True)],
            )

    def test_missing_candidate_key(self):

        with self.assertRaises(ValueError):

            self.evaluate(
                "A0",
                [{"semantic_score": 0.70}],
            )

    def test_invalid_lexical_score(self):

        with self.assertRaises(ValueError):

            self.evaluate(
                "A4",
                [candidate("a", 0.61)],
                [lexical("a", float("nan"))],
            )

    def test_input_unchanged(self):

        candidates = [
            candidate("b", 0.70),
            candidate("a", 0.80),
        ]

        original = [
            dict(item)
            for item in candidates
        ]

        result = self.evaluate(
            "A0",
            candidates,
        )

        result.candidates[0]["content"] = (
            "Modified result"
        )

        self.assertEqual(
            candidates,
            original,
        )

    def test_diagnostics_cover_all_candidates(self):

        result = self.evaluate(
            "A0",
            [
                candidate("a", 0.80),
                candidate("b", 0.40),
            ],
        )

        self.assertEqual(
            len(result.decisions),
            2,
        )

        self.assertTrue(
            result.decisions[0].accepted
        )

        self.assertFalse(
            result.decisions[1].accepted
        )

    def test_result_serialization(self):

        result = self.evaluate(
            "A3",
            [
                candidate("a", 0.61),
                candidate("b", 0.54),
            ],
        )

        data = json.loads(
            json.dumps(
                result.to_dict(),
                allow_nan=False,
            )
        )

        self.assertEqual(
            data["accepted_keys"],
            ["a"],
        )

    def test_invalid_policy_object(self):

        with self.assertRaises(TypeError):

            evaluate_acceptance(
                [],
                "A0",
            )


if __name__ == "__main__":

    unittest.main()
