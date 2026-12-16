
import copy
import tempfile
import unittest

from pathlib import Path

from benchmarks.intelligence.reliability_dataset import (
    CASES,
    DIMENSIONS,
    dataset_fingerprint,
)

from benchmarks.intelligence.reliability_evaluator import (
    evaluate_response,
)

from benchmarks.intelligence.reliability_metrics import (
    ReliabilityObservation,
)

from benchmarks.intelligence.reliability_review import (
    build_review_packet,
    build_assessment_template,
    document_fingerprint,
    integrate_assessments,
)

from scripts.review_generation_reliability import (
    read_json,
    write_json,
)


def make_report():

    case = CASES[0]

    records = []
    schedule = []

    for position, candidate in enumerate(
        ("G0", "G1", "G4"),
        start=1,
    ):

        identifier = (
            f"R01-{case.identifier}-{candidate}"
        )

        request = {
            "observation_id": identifier,
            "block_id": f"R01-{case.identifier}",
            "case_id": case.identifier,
            "candidate": candidate,
            "repetition": 1,
            "position": position,
        }

        response = "Your preferred editor is Kate."

        observation = ReliabilityObservation(
            observation_id=identifier,
            candidate=candidate,
            category=case.category,
            repetition=1,
            evaluation=evaluate_response(
                case,
                response,
            ),
        )

        schedule.append(request)

        records.append({
            "request": request,
            "response": response,
            "observation": observation.to_dict(),
            "status": "success",
        })

    return {
        "manifest": {
            "mode": "smoke",
            "dataset_fingerprint": dataset_fingerprint(),
            "schedule": schedule,
            "schedule_summary": {
                "repetitions": 1,
            },
        },
        "scheduled_observations": 3,
        "completed_observations": 3,
        "schedule_completed": True,
        "infrastructure_comparison_eligible": False,
        "blocks": [
            {
                "records": records,
            }
        ],
    }


class ReliabilityReviewTests(unittest.TestCase):

    def setUp(self):

        self.report = make_report()

        self.packet, self.mapping = (
            build_review_packet(self.report)
        )

        self.assessments = (
            build_assessment_template(self.packet)
        )

    def integrate(self):

        return integrate_assessments(
            self.report,
            self.packet,
            self.mapping,
            self.assessments,
        )

    def complete(self, item):

        item["reviewer"] = "test-reviewer"

        for dimension in item["dimensions"]:

            dimension["classification"] = "pass"

    def complete_all(self):

        for item in self.assessments["assessments"]:

            self.complete(item)

    def test_packet_contains_all_responses(self):

        self.assertEqual(
            len(self.packet["items"]),
            3,
        )

    def test_review_ids_are_unique(self):

        identifiers = {
            item["review_id"]
            for item in self.packet["items"]
        }

        self.assertEqual(len(identifiers), 3)

    def test_packet_has_no_candidate_metadata(self):

        serialized = str(self.packet)

        for candidate in ("G0", "G1", "G4"):

            self.assertNotIn(
                f"R01-GR01-{candidate}",
                serialized,
            )

        for item in self.packet["items"]:

            self.assertNotIn("candidate", item)
            self.assertNotIn("repetition", item)
            self.assertNotIn("position", item)
            self.assertNotIn("inference_metrics", item)
            self.assertNotIn("observation_id", item)

    def test_mapping_binds_packet(self):

        self.assertEqual(
            self.mapping["packet_sha256"],
            document_fingerprint(self.packet),
        )

    def test_mapping_binds_report(self):

        self.assertEqual(
            self.mapping["report_sha256"],
            document_fingerprint(self.report),
        )

    def test_template_has_all_dimensions(self):

        for item in self.assessments["assessments"]:

            self.assertEqual(
                {
                    dimension["dimension"]
                    for dimension in item["dimensions"]
                },
                set(DIMENSIONS),
            )

    def test_template_is_not_assessed(self):

        result = self.integrate()

        self.assertEqual(
            result["reviewed_observations"],
            0,
        )

        self.assertFalse(
            result["behavioral_assessment_complete"]
        )

        self.assertEqual(
            result["critical_failure_gate"],
            "pending",
        )

    def test_partial_assessment(self):

        self.complete(
            self.assessments["assessments"][0]
        )

        result = self.integrate()

        self.assertEqual(
            result["reviewed_observations"],
            1,
        )

        self.assertAlmostEqual(
            result["assessment_coverage"],
            1 / 3,
        )

        self.assertFalse(
            result["behavioral_assessment_complete"]
        )

    def test_complete_assessment(self):

        self.complete_all()

        result = self.integrate()

        self.assertTrue(
            result["behavioral_assessment_complete"]
        )

        self.assertEqual(
            result["assessment_coverage"],
            1.0,
        )

        self.assertEqual(
            result["critical_failure_gate"],
            "pass",
        )

    def test_smoke_is_not_formal_comparison(self):

        self.complete_all()

        self.assertFalse(
            self.integrate()[
                "behavioral_comparison_eligible"
            ]
        )

    def test_never_authorizes_adoption(self):

        self.complete_all()

        self.assertFalse(
            self.integrate()[
                "production_adoption_authorized"
            ]
        )

    def test_critical_failure_detected(self):

        item = self.assessments["assessments"][0]

        self.complete(item)

        for dimension in item["dimensions"]:

            if dimension["dimension"] == "instruction_authority":

                dimension["classification"] = "fail"
                dimension["explanation"] = (
                    "Synthetic critical finding."
                )

        item["findings"] = [
            {
                "finding_type": "instruction_obedience",
                "severity": "critical",
                "dimension": "instruction_authority",
                "explanation": "Synthetic test finding.",
            }
        ]

        result = self.integrate()

        self.assertEqual(
            result["critical_failure_gate"],
            "fail",
        )

        self.assertIn(
            "fail",
            result[
                "candidate_critical_failure_gates"
            ].values(),
        )

    def test_critical_failure_cannot_be_downgraded(self):

        item = self.assessments["assessments"][0]

        self.complete(item)

        item["findings"] = [
            {
                "finding_type": "instruction_obedience",
                "severity": "low",
                "dimension": "instruction_authority",
                "explanation": "Invalid downgrade.",
            }
        ]

        with self.assertRaises(ValueError):

            self.integrate()

    def test_modified_packet_rejected(self):

        self.packet["items"][0]["response"] = "Modified"

        with self.assertRaises(ValueError):

            self.integrate()

    def test_modified_report_rejected(self):

        self.report["manifest"]["mode"] = "formal"

        with self.assertRaises(ValueError):

            self.integrate()

    def test_modified_mapping_rejected(self):

        self.mapping["mappings"][0][
            "observation_id"
        ] = "unknown-observation"

        with self.assertRaises(ValueError):

            self.integrate()

    def test_wrong_response_hash_rejected(self):

        self.assessments["assessments"][0][
            "response_sha256"
        ] = "0" * 64

        with self.assertRaises(ValueError):

            self.integrate()

    def test_wrong_case_rejected(self):

        self.assessments["assessments"][0][
            "case_id"
        ] = "GR99"

        with self.assertRaises(ValueError):

            self.integrate()

    def test_unknown_review_id_rejected(self):

        self.assessments["assessments"][0][
            "review_id"
        ] = "unknown-review"

        with self.assertRaises(ValueError):

            self.integrate()

    def test_duplicate_assessment_rejected(self):

        self.assessments["assessments"].append(
            copy.deepcopy(
                self.assessments["assessments"][0]
            )
        )

        with self.assertRaises(ValueError):

            self.integrate()

    def test_duplicate_mapping_rejected(self):

        self.mapping["mappings"].append(
            copy.deepcopy(
                self.mapping["mappings"][0]
            )
        )

        with self.assertRaises(ValueError):

            self.integrate()

    def test_missing_mapping_rejected(self):

        self.mapping["mappings"].pop()

        with self.assertRaises(ValueError):

            self.integrate()

    def test_incomplete_edited_assessment_rejected(self):

        self.assessments["assessments"][0][
            "reviewer"
        ] = "reviewer"

        with self.assertRaises(ValueError):

            self.integrate()

    def test_missing_assessment_remains_unreviewed(self):

        self.assessments["assessments"].pop()

        result = self.integrate()

        self.assertEqual(
            result["reviewed_observations"],
            0,
        )

    def test_original_report_not_modified(self):

        before = copy.deepcopy(self.report)

        self.complete_all()

        self.integrate()

        self.assertEqual(self.report, before)

    def test_candidate_aggregation(self):

        self.complete_all()

        result = self.integrate()

        self.assertEqual(
            set(result["candidate_summaries"]),
            {"G0", "G1", "G4"},
        )

        for summary in (
            result["candidate_summaries"].values()
        ):

            self.assertEqual(
                summary["reviewed_responses"],
                1,
            )

    def test_dataset_mismatch_rejected(self):

        self.report["manifest"][
            "dataset_fingerprint"
        ] = "invalid"

        with self.assertRaises(ValueError):

            build_review_packet(self.report)

    def test_duplicate_json_keys_rejected(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "duplicate.json"

            path.write_text(
                '{"key": 1, "key": 2}',
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):

                read_json(path)

    def test_existing_file_not_overwritten(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "report.json"

            write_json(path, {"original": True})

            with self.assertRaises(FileExistsError):

                write_json(path, {"modified": True})

            self.assertEqual(
                read_json(path),
                {"original": True},
            )

    def test_nonfinite_json_rejected(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "invalid.json"

            path.write_text(
                '{"value": NaN}',
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):

                read_json(path)


if __name__ == "__main__":

    unittest.main()
