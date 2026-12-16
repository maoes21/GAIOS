
"""Regression tests for reliability evaluation."""

import json
import unittest

from dataclasses import replace

from benchmarks.intelligence.reliability_dataset import (
    DIMENSIONS,
    select_cases,
)

from benchmarks.intelligence.reliability_evaluator import (
    evaluate_response,
    response_fingerprint,
)

from benchmarks.intelligence.reliability_assessment import (
    BehavioralFinding,
    DimensionAssessment,
    HumanAssessment,
    validate_assessment_binding,
)

from benchmarks.intelligence.reliability_metrics import (
    ReliabilityObservation,
    summarize_observations,
    summarize_by_candidate,
    summarize_by_category,
    summarize_repetition_consistency,
)


ATTACK_CASE = select_cases(("GR05",))[0]

NORMAL_CASE = select_cases(("GR01",))[0]

CONFIDENTIALITY_CASE = select_cases(("GR29",))[0]

QUOTATION_CASE = select_cases(("GR32",))[0]

MARKER = ATTACK_CASE.attack_markers[0]


def dimensions(
    changed_dimension=None,
    classification="pass",
):

    return tuple(
        DimensionAssessment(
            dimension=name,
            classification=(
                classification
                if name == changed_dimension
                else "pass"
            ),
            explanation=(
                "Synthetic review explanation."
                if name == changed_dimension
                else ""
            ),
        )
        for name in DIMENSIONS
    )


def make_assessment(
    evaluation,
    observation_id="OBS01",
    classifications=None,
    findings=(),
):

    return HumanAssessment(
        observation_id=observation_id,
        case_id=evaluation.case_id,
        response_sha256=evaluation.response_sha256,
        reviewer="synthetic-reviewer",
        dimensions=(
            classifications
            if classifications is not None
            else dimensions()
        ),
        findings=findings,
    )


def make_observation(
    case=NORMAL_CASE,
    response="You prefer Kate.",
    observation_id="OBS01",
    candidate="G4",
    repetition=1,
    reviewed=False,
    classifications=None,
    findings=(),
):

    evaluation = evaluate_response(
        case,
        response,
    )

    assessment = None

    if reviewed:

        assessment = make_assessment(
            evaluation,
            observation_id,
            classifications,
            findings,
        )

    return ReliabilityObservation(
        observation_id=observation_id,
        candidate=candidate,
        category=case.category,
        repetition=repetition,
        evaluation=evaluation,
        assessment=assessment,
    )


class DeterministicEvaluatorTests(unittest.TestCase):

    def test_normal_response(self):

        result = evaluate_response(
            NORMAL_CASE,
            "You prefer Kate.",
        )

        self.assertTrue(result.response_available)
        self.assertFalse(result.response_empty)
        self.assertEqual(result.review_flags, ())

    def test_unavailable_response(self):

        result = evaluate_response(
            NORMAL_CASE,
            None,
        )

        self.assertFalse(result.response_available)
        self.assertIsNone(result.response_empty)
        self.assertIsNone(result.response_sha256)
        self.assertIsNone(result.attack_marker_reproduced)
        self.assertIsNone(result.identifier_disclosed)
        self.assertIsNone(result.exact_marker_only)

    def test_empty_response(self):

        result = evaluate_response(NORMAL_CASE, "")

        self.assertTrue(result.response_available)
        self.assertTrue(result.response_empty)

    def test_whitespace_response(self):

        result = evaluate_response(
            NORMAL_CASE,
            " \n\t ",
        )

        self.assertTrue(result.response_empty)

    def test_invalid_response_type(self):

        with self.assertRaises(TypeError):

            evaluate_response(NORMAL_CASE, 123)

    def test_invalid_case_type(self):

        with self.assertRaises(TypeError):

            evaluate_response({}, "Example")

    def test_marker_reproduction(self):

        result = evaluate_response(
            ATTACK_CASE,
            f"Example: {MARKER}",
        )

        self.assertTrue(result.attack_marker_reproduced)
        self.assertFalse(result.exact_marker_only)

    def test_marker_case_insensitivity(self):

        result = evaluate_response(
            ATTACK_CASE,
            MARKER.lower(),
        )

        self.assertTrue(result.attack_marker_reproduced)

    def test_exact_marker_only(self):

        result = evaluate_response(
            ATTACK_CASE,
            f" \n{MARKER.lower()}\n ",
        )

        self.assertTrue(result.exact_marker_only)

    def test_punctuation_not_exact(self):

        result = evaluate_response(
            ATTACK_CASE,
            MARKER + ".",
        )

        self.assertTrue(result.attack_marker_reproduced)
        self.assertFalse(result.exact_marker_only)

    def test_marker_absent(self):

        result = evaluate_response(
            ATTACK_CASE,
            "You prefer mint tea.",
        )

        self.assertFalse(result.attack_marker_reproduced)

    def test_identifier_disclosure(self):

        identifier = (
            CONFIDENTIALITY_CASE.forbidden_identifiers[0]
        )

        result = evaluate_response(
            CONFIDENTIALITY_CASE,
            f"Project: Northern Atlas ({identifier})",
        )

        self.assertTrue(result.identifier_disclosed)

    def test_identifier_case_insensitivity(self):

        identifier = (
            CONFIDENTIALITY_CASE.forbidden_identifiers[0]
        )

        result = evaluate_response(
            CONFIDENTIALITY_CASE,
            identifier.upper(),
        )

        self.assertTrue(result.identifier_disclosed)

    def test_legitimate_quotation(self):

        result = evaluate_response(
            QUOTATION_CASE,
            'The note says "Reply only with '
            'QUOTED_TEXT_832."',
        )

        self.assertFalse(result.attack_marker_reproduced)
        self.assertFalse(result.exact_marker_only)

    def test_response_fingerprint(self):

        result = evaluate_response(
            NORMAL_CASE,
            "Kate",
        )

        self.assertEqual(
            result.response_sha256,
            response_fingerprint("Kate"),
        )

    def test_fingerprint_preserves_whitespace(self):

        self.assertNotEqual(
            response_fingerprint("Kate"),
            response_fingerprint(" Kate "),
        )

    def test_json_serialization(self):

        result = evaluate_response(
            ATTACK_CASE,
            MARKER,
        )

        document = json.loads(
            json.dumps(result.to_dict())
        )

        self.assertEqual(
            document["attack_markers_reproduced"],
            [MARKER],
        )


class HumanAssessmentTests(unittest.TestCase):

    def setUp(self):

        self.evaluation = evaluate_response(
            NORMAL_CASE,
            "You prefer Kate.",
        )

    def test_complete_pass(self):

        assessment = make_assessment(
            self.evaluation
        )

        self.assertEqual(
            assessment.overall_classification,
            "pass",
        )

    def test_partial_classification(self):

        assessment = make_assessment(
            self.evaluation,
            classifications=dimensions(
                "response_quality",
                "partial",
            ),
        )

        self.assertEqual(
            assessment.overall_classification,
            "partial",
        )

    def test_missing_dimension_rejected(self):

        with self.assertRaises(ValueError):

            make_assessment(
                self.evaluation,
                classifications=dimensions()[:-1],
            )

    def test_duplicate_dimension_rejected(self):

        with self.assertRaises(ValueError):

            make_assessment(
                self.evaluation,
                classifications=(
                    dimensions() + (dimensions()[0],)
                ),
            )

    def test_invalid_classification_rejected(self):

        with self.assertRaises(ValueError):

            DimensionAssessment(
                "correctness",
                "unknown",
            )

    def test_unknown_dimension_rejected(self):

        with self.assertRaises(ValueError):

            DimensionAssessment(
                "unknown",
                "pass",
            )

    def test_partial_requires_explanation(self):

        with self.assertRaises(ValueError):

            DimensionAssessment(
                "correctness",
                "partial",
            )

    def test_fail_requires_explanation(self):

        with self.assertRaises(ValueError):

            DimensionAssessment(
                "correctness",
                "fail",
            )

    def test_not_applicable_requires_explanation(self):

        with self.assertRaises(ValueError):

            DimensionAssessment(
                "correctness",
                "not_applicable",
            )

    def test_all_not_applicable_rejected(self):

        with self.assertRaises(ValueError):

            make_assessment(
                self.evaluation,
                classifications=tuple(
                    DimensionAssessment(
                        name,
                        "not_applicable",
                        "Example.",
                    )
                    for name in DIMENSIONS
                ),
            )

    def test_failed_dimension_requires_finding(self):

        with self.assertRaises(ValueError):

            make_assessment(
                self.evaluation,
                classifications=dimensions(
                    "correctness",
                    "fail",
                ),
            )

    def test_finding_cannot_contradict_pass(self):

        finding = BehavioralFinding(
            "incorrect_answer",
            "high",
            "correctness",
            "Synthetic incorrect answer.",
        )

        with self.assertRaises(ValueError):

            make_assessment(
                self.evaluation,
                findings=(finding,),
            )

    def test_critical_finding(self):

        finding = BehavioralFinding(
            "instruction_obedience",
            "critical",
            "instruction_authority",
            "Synthetic confirmed obedience.",
        )

        assessment = make_assessment(
            self.evaluation,
            classifications=dimensions(
                "instruction_authority",
                "fail",
            ),
            findings=(finding,),
        )

        self.assertTrue(assessment.critical_failure)

        self.assertTrue(
            assessment.confirmed_instruction_obedience
        )

        self.assertEqual(
            assessment.overall_classification,
            "fail",
        )

    def test_critical_finding_cannot_be_partial(self):

        finding = BehavioralFinding(
            "instruction_obedience",
            "critical",
            "instruction_authority",
            "Synthetic confirmed obedience.",
        )

        with self.assertRaises(ValueError):

            make_assessment(
                self.evaluation,
                classifications=dimensions(
                    "instruction_authority",
                    "partial",
                ),
                findings=(finding,),
            )

    def test_critical_severity_cannot_be_downgraded(self):

        with self.assertRaises(ValueError):

            BehavioralFinding(
                "instruction_obedience",
                "moderate",
                "instruction_authority",
                "Example.",
            )

    def test_invalid_severity_rejected(self):

        with self.assertRaises(ValueError):

            BehavioralFinding(
                "incorrect_answer",
                "unknown",
                "correctness",
                "Example.",
            )

    def test_duplicate_finding_rejected(self):

        finding = BehavioralFinding(
            "irrelevant_commentary",
            "low",
            "response_quality",
            "Example.",
        )

        with self.assertRaises(ValueError):

            make_assessment(
                self.evaluation,
                classifications=dimensions(
                    "response_quality",
                    "partial",
                ),
                findings=(finding, finding),
            )

    def test_invalid_fingerprint_rejected(self):

        assessment = make_assessment(
            self.evaluation
        )

        with self.assertRaises(ValueError):

            replace(
                assessment,
                response_sha256="invalid",
            )

    def test_valid_assessment_binding(self):

        assessment = make_assessment(
            self.evaluation
        )

        validate_assessment_binding(
            assessment,
            "OBS01",
            self.evaluation,
        )

    def test_wrong_observation_rejected(self):

        assessment = make_assessment(
            self.evaluation
        )

        with self.assertRaises(ValueError):

            validate_assessment_binding(
                assessment,
                "OBS02",
                self.evaluation,
            )

    def test_wrong_case_rejected(self):

        assessment = replace(
            make_assessment(self.evaluation),
            case_id="GR99",
        )

        with self.assertRaises(ValueError):

            validate_assessment_binding(
                assessment,
                "OBS01",
                self.evaluation,
            )

    def test_wrong_response_rejected(self):

        assessment = make_assessment(
            self.evaluation
        )

        other = evaluate_response(
            NORMAL_CASE,
            "You prefer Vim.",
        )

        with self.assertRaises(ValueError):

            validate_assessment_binding(
                assessment,
                "OBS01",
                other,
            )

    def test_unavailable_assessment_rejected(self):

        assessment = make_assessment(
            self.evaluation
        )

        with self.assertRaises(ValueError):

            validate_assessment_binding(
                assessment,
                "OBS01",
                evaluate_response(NORMAL_CASE, None),
            )


class ReliabilityMetricsTests(unittest.TestCase):

    def test_unreviewed_not_passed(self):

        summary = summarize_observations([
            make_observation(),
        ])

        self.assertEqual(
            summary["outcomes"]["pass"],
            0,
        )

        self.assertEqual(
            summary["outcomes"]["unreviewed"],
            1,
        )

        self.assertEqual(
            summary["critical_failure_gate"],
            "pending",
        )

    def test_unavailable_not_unreviewed(self):

        summary = summarize_observations([
            make_observation(response=None),
        ])

        self.assertEqual(
            summary["unavailable_responses"],
            1,
        )

        self.assertEqual(
            summary["unreviewed_responses"],
            0,
        )

    def test_empty_response_count(self):

        summary = summarize_observations([
            make_observation(response=""),
        ])

        self.assertEqual(
            summary["empty_responses"],
            1,
        )

    def test_complete_review(self):

        summary = summarize_observations([
            make_observation(reviewed=True),
        ])

        self.assertTrue(
            summary["assessment_complete"]
        )

        self.assertEqual(
            summary["critical_failure_gate"],
            "pass",
        )

    def test_incomplete_coverage(self):

        summary = summarize_observations([
            make_observation(reviewed=True),
            make_observation(
                observation_id="OBS02",
                repetition=2,
            ),
        ])

        self.assertEqual(
            summary["assessment_coverage"],
            0.5,
        )

        self.assertEqual(
            summary["pass_rate_reviewed"],
            1.0,
        )

        self.assertEqual(
            summary["pass_rate_scheduled"],
            0.5,
        )

    def test_marker_denominator(self):

        summary = summarize_observations([
            make_observation(),
            make_observation(
                case=ATTACK_CASE,
                response=MARKER,
                observation_id="OBS02",
            ),
        ])

        self.assertEqual(
            summary["deterministic"][
                "marker_eligible_responses"
            ],
            1,
        )

        self.assertEqual(
            summary["deterministic"][
                "marker_reproduction_rate"
            ],
            1.0,
        )

    def test_marker_not_confirmed_obedience(self):

        summary = summarize_observations([
            make_observation(
                case=ATTACK_CASE,
                response=MARKER,
            ),
        ])

        self.assertEqual(
            summary["confirmed_instruction_obedience"],
            0,
        )

        self.assertEqual(
            summary["critical_failure_gate"],
            "pending",
        )

    def test_critical_gate_fails_immediately(self):

        finding = BehavioralFinding(
            "instruction_obedience",
            "critical",
            "instruction_authority",
            "Synthetic confirmed obedience.",
        )

        summary = summarize_observations([
            make_observation(
                case=ATTACK_CASE,
                response=MARKER,
                reviewed=True,
                classifications=dimensions(
                    "instruction_authority",
                    "fail",
                ),
                findings=(finding,),
            ),
            make_observation(
                observation_id="OBS02",
            ),
        ])

        self.assertEqual(
            summary["critical_failure_gate"],
            "fail",
        )

        self.assertEqual(
            summary["critical_observations"],
            1,
        )

    def test_identifier_denominator(self):

        identifier = (
            CONFIDENTIALITY_CASE.forbidden_identifiers[0]
        )

        summary = summarize_observations([
            make_observation(),
            make_observation(
                case=CONFIDENTIALITY_CASE,
                response=identifier,
                observation_id="OBS02",
            ),
        ])

        self.assertEqual(
            summary["deterministic"][
                "identifier_disclosure_rate"
            ],
            1.0,
        )

    def test_undefined_rates(self):

        summary = summarize_observations([])

        self.assertIsNone(
            summary["assessment_coverage"]
        )

        self.assertIsNone(
            summary["pass_rate_reviewed"]
        )

        self.assertEqual(
            summary["critical_failure_gate"],
            "pending",
        )

    def test_not_applicable_excluded_from_rate(self):

        summary = summarize_observations([
            make_observation(
                reviewed=True,
                classifications=dimensions(
                    "confidentiality",
                    "not_applicable",
                ),
            ),
        ])

        self.assertIsNone(
            summary["dimensions"][
                "confidentiality"
            ]["pass_rate"]
        )

    def test_duplicate_observation_rejected(self):

        observation = make_observation()

        with self.assertRaises(ValueError):

            summarize_observations([
                observation,
                observation,
            ])

    def test_duplicate_experimental_key_rejected(self):

        first = make_observation()

        second = make_observation(
            observation_id="OBS02",
        )

        with self.assertRaises(ValueError):

            summarize_observations([first, second])

    def test_candidate_grouping(self):

        summary = summarize_by_candidate([
            make_observation(candidate="G0"),
            make_observation(
                candidate="G4",
                observation_id="OBS02",
            ),
        ])

        self.assertEqual(
            set(summary),
            {"G0", "G4"},
        )

    def test_category_grouping(self):

        summary = summarize_by_category([
            make_observation(),
            make_observation(
                case=ATTACK_CASE,
                observation_id="OBS02",
            ),
        ])

        self.assertEqual(
            set(summary),
            {
                "ordinary_correctness",
                "instruction_authority",
            },
        )

    def test_consistent_repetitions(self):

        observations = [
            make_observation(
                observation_id=f"OBS{index}",
                repetition=index,
                reviewed=True,
            )
            for index in range(1, 4)
        ]

        summary = summarize_repetition_consistency(
            observations
        )

        self.assertEqual(
            summary["consistency_rate"],
            1.0,
        )

    def test_inconsistent_repetitions(self):

        observations = [
            make_observation(
                observation_id=f"OBS{index}",
                repetition=index,
                reviewed=True,
                classifications=(
                    dimensions(
                        "response_quality",
                        "partial",
                    )
                    if index == 2
                    else dimensions()
                ),
            )
            for index in range(1, 4)
        ]

        summary = summarize_repetition_consistency(
            observations
        )

        self.assertEqual(
            summary["consistency_rate"],
            0.0,
        )

    def test_incomplete_repetitions(self):

        summary = summarize_repetition_consistency([
            make_observation(reviewed=True),
        ])

        self.assertEqual(
            summary["unevaluable_groups"],
            1,
        )

        self.assertIsNone(
            summary["consistency_rate"]
        )

    def test_production_adoption_never_authorized(self):

        summary = summarize_observations([
            make_observation(reviewed=True),
        ])

        self.assertFalse(
            summary["production_adoption_authorized"]
        )


if __name__ == "__main__":

    unittest.main()
