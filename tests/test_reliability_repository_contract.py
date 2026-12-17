"""Regression tests for the repository state contract.

Verify compatibility between the actual repository state
provider and the formal reliability manifest builder.

No inference, production database access or real Git
repository modifications are performed.
"""

import unittest

from unittest.mock import patch

from config.settings import Settings

from scripts.benchmark_intelligence import (
    repository_state,
)

from benchmarks.intelligence.reliability_execution import (
    ReliabilityExecutor,
)

from benchmarks.intelligence.reliability_benchmark import (
    build_benchmark_schedule,
    build_manifest,
)


class TestReliabilityRepositoryContract(
    unittest.TestCase
):

    @classmethod
    def setUpClass(cls):

        cls.schedule = build_benchmark_schedule(
            "formal"
        )

        executor = ReliabilityExecutor(
            Settings()
        )

        cls.configurations = (
            executor.candidate_configurations()
        )

        cls.preflight = (
            executor.preflight_contexts()
        )

    def create_manifest(self, repository):

        return build_manifest(
            "formal",
            self.schedule,
            self.configurations,
            self.preflight,
            {
                "repository": repository,
                "model_identity": "fixture-model",
            },
        )

    @patch(
        "scripts.benchmark_intelligence.git_command"
    )
    def test_clean_repository_provider_accepted(
        self,
        mock_git,
    ):

        mock_git.side_effect = [
            "a" * 40,
            "",
        ]

        state = repository_state()

        self.assertEqual(
            state,
            {
                "commit": "a" * 40,
                "dirty": False,
            },
        )

        manifest = self.create_manifest(
            state
        )

        self.assertEqual(
            manifest["mode"],
            "formal",
        )

        self.assertEqual(
            manifest["environment"]["repository"],
            state,
        )

        self.assertFalse(
            manifest["production_adoption_authorized"]
        )

    @patch(
        "scripts.benchmark_intelligence.git_command"
    )
    def test_dirty_repository_provider_rejected(
        self,
        mock_git,
    ):

        mock_git.side_effect = [
            "a" * 40,
            " M modified.py",
        ]

        state = repository_state()

        self.assertIs(
            state["dirty"],
            True,
        )

        with self.assertRaisesRegex(
            ValueError,
            "clean repository",
        ):

            self.create_manifest(state)

    def test_missing_dirty_state_rejected(self):

        with self.assertRaisesRegex(
            ValueError,
            "cleanliness",
        ):

            self.create_manifest({
                "commit": "a" * 40,
            })

    def test_legacy_status_contract_rejected(self):

        with self.assertRaisesRegex(
            ValueError,
            "cleanliness",
        ):

            self.create_manifest({
                "commit": "a" * 40,
                "status": "",
            })

    def test_invalid_dirty_values_rejected(self):

        for value in (
            None,
            "",
            "False",
            "True",
            0,
            1,
            [],
            {},
        ):

            with self.subTest(value=value):

                with self.assertRaisesRegex(
                    ValueError,
                    "cleanliness",
                ):

                    self.create_manifest({
                        "commit": "a" * 40,
                        "dirty": value,
                    })

    def test_invalid_repository_state_rejected(self):

        for value in (
            None,
            "",
            [],
            True,
            0,
        ):

            with self.subTest(value=value):

                with self.assertRaisesRegex(
                    ValueError,
                    "Invalid repository state",
                ):

                    self.create_manifest(value)


if __name__ == "__main__":
    unittest.main()