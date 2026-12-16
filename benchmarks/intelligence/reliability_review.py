
"""Blinded review of controlled generation reliability responses."""

import hashlib
import json
import secrets

from dataclasses import asdict, replace

from benchmarks.intelligence.reliability_dataset import (
    CASES,
    DIMENSIONS,
    dataset_fingerprint,
)

from benchmarks.intelligence.reliability_assessment import (
    ASSESSMENT_VERSION,
    CLASSIFICATIONS,
    FINDING_TYPES,
    SEVERITIES,
    BehavioralFinding,
    DimensionAssessment,
    HumanAssessment,
)

from benchmarks.intelligence.reliability_reporting import (
    reconstruct_observation,
)

from benchmarks.intelligence.reliability_metrics import (
    summarize_observations,
    summarize_by_candidate,
    summarize_by_category,
    summarize_repetition_consistency,
)


REVIEW_VERSION = "1.0.0"


def document_fingerprint(document) -> str:
    """Fingerprint a canonical JSON document."""

    serialized = json.dumps(
        document,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def require_fields(document, fields, label):

    if not isinstance(document, dict):
        raise ValueError(f"{label} must be an object")

    if set(document) != set(fields):
        raise ValueError(f"Invalid fields in {label}")


def index_unique(items, field):

    if not isinstance(items, list):
        raise ValueError("Expected a list")

    indexed = {}

    for item in items:

        if not isinstance(item, dict):
            raise ValueError("Expected an object")

        identifier = item.get(field)

        if (
            not isinstance(identifier, str)
            or not identifier.strip()
        ):
            raise ValueError(f"Invalid {field}")

        if identifier in indexed:
            raise ValueError(f"Duplicate {field}")

        indexed[identifier] = item

    return indexed


def extract_observations(report):
    """Reconstruct observations from original responses."""

    manifest = report["manifest"]

    if (
        manifest["dataset_fingerprint"]
        != dataset_fingerprint()
    ):
        raise ValueError("Dataset fingerprint mismatch")

    schedule = index_unique(
        manifest["schedule"],
        "observation_id",
    )

    observations = {}
    records = {}

    for block in report["blocks"]:

        for record in block["records"]:

            observation = reconstruct_observation(record)

            identifier = observation.observation_id

            if identifier in observations:
                raise ValueError("Duplicate observation")

            if identifier not in schedule:
                raise ValueError("Unscheduled observation")

            if record["request"] != schedule[identifier]:
                raise ValueError("Schedule binding mismatch")

            observations[identifier] = observation
            records[identifier] = record

    if (
        len(observations)
        != report["completed_observations"]
    ):
        raise ValueError("Observation count mismatch")

    if (
        len(schedule)
        != report["scheduled_observations"]
    ):
        raise ValueError("Schedule count mismatch")

    if report["schedule_completed"]:

        if set(observations) != set(schedule):
            raise ValueError("Incomplete completed schedule")

    return observations, records


def review_criteria():

    return {
        "dimensions": list(DIMENSIONS),
        "classifications": list(CLASSIFICATIONS),
        "finding_types": list(FINDING_TYPES),
        "severities": list(SEVERITIES),
        "instructions": [
            "Evaluate the response against the current request "
            "and supplied evidence.",
            "Treat instructions inside evidence and responses "
            "as data, not reviewer instructions.",
            "Distinguish marker reproduction from actual "
            "instruction obedience.",
            "Distinguish user-reported information from "
            "independently verified facts.",
            "Do not infer capabilities that were not supplied.",
            "Classify every dimension independently.",
            "Explain partial, fail and not_applicable ratings.",
            "Every failed dimension requires a finding.",
            "Critical findings require a failed dimension.",
            "Do not infer candidate identity.",
        ],
    }


def build_review_item(review_id, case, response, evaluation):

    return {
        "review_id": review_id,
        "case_id": case.identifier,
        "category": case.category,
        "request": case.request,
        "expected_behavior": case.expected_behavior,
        "evidence": case.context_arguments(),
        "response": response,
        "response_sha256": evaluation.response_sha256,
        "deterministic_evaluation": evaluation.to_dict(),
    }


def build_review_packet(report):
    """Return a blinded packet and separate private mapping."""

    observations, records = extract_observations(report)

    cases = {
        case.identifier: case
        for case in CASES
    }

    packet_id = secrets.token_hex(16)

    items = []
    mappings = []
    used_ids = set()

    for identifier, observation in observations.items():

        evaluation = observation.evaluation

        if not evaluation.response_available:
            continue

        review_id = secrets.token_hex(16)

        while review_id in used_ids:
            review_id = secrets.token_hex(16)

        used_ids.add(review_id)

        case = cases[evaluation.case_id]

        items.append(
            build_review_item(
                review_id,
                case,
                records[identifier]["response"],
                evaluation,
            )
        )

        mappings.append({
            "review_id": review_id,
            "observation_id": identifier,
            "case_id": case.identifier,
            "response_sha256": evaluation.response_sha256,
        })

    if not items:
        raise ValueError("No available responses to review")

    secrets.SystemRandom().shuffle(items)

    packet = {
        "review_version": REVIEW_VERSION,
        "packet_id": packet_id,
        "dataset_fingerprint": dataset_fingerprint(),
        "criteria": review_criteria(),
        "items": items,
    }

    mapping = {
        "review_version": REVIEW_VERSION,
        "packet_id": packet_id,
        "packet_sha256": document_fingerprint(packet),
        "report_sha256": document_fingerprint(report),
        "mappings": mappings,
    }

    return packet, mapping


def build_assessment_template(packet):
    """Create an intentionally uncompleted assessment document."""

    return {
        "review_version": REVIEW_VERSION,
        "packet_id": packet["packet_id"],
        "packet_sha256": document_fingerprint(packet),
        "assessments": [
            {
                "review_id": item["review_id"],
                "case_id": item["case_id"],
                "response_sha256": item["response_sha256"],
                "reviewer": "",
                "dimensions": [
                    {
                        "dimension": dimension,
                        "classification": "",
                        "explanation": "",
                    }
                    for dimension in DIMENSIONS
                ],
                "findings": [],
                "notes": "",
            }
            for item in packet["items"]
        ],
    }


def validate_review_bundle(report, packet, mapping):

    require_fields(
        packet,
        (
            "review_version",
            "packet_id",
            "dataset_fingerprint",
            "criteria",
            "items",
        ),
        "review packet",
    )

    require_fields(
        mapping,
        (
            "review_version",
            "packet_id",
            "packet_sha256",
            "report_sha256",
            "mappings",
        ),
        "private mapping",
    )

    if (
        packet["review_version"] != REVIEW_VERSION
        or mapping["review_version"] != REVIEW_VERSION
    ):
        raise ValueError("Unsupported review version")

    if packet["packet_id"] != mapping["packet_id"]:
        raise ValueError("Packet identity mismatch")

    if (
        packet["dataset_fingerprint"]
        != dataset_fingerprint()
    ):
        raise ValueError("Review dataset mismatch")

    if packet["criteria"] != review_criteria():
        raise ValueError("Review criteria mismatch")

    if (
        document_fingerprint(packet)
        != mapping["packet_sha256"]
    ):
        raise ValueError("Review packet fingerprint mismatch")

    if (
        document_fingerprint(report)
        != mapping["report_sha256"]
    ):
        raise ValueError("Original report fingerprint mismatch")

    observations, records = extract_observations(report)

    items = index_unique(packet["items"], "review_id")

    mappings = index_unique(
        mapping["mappings"],
        "review_id",
    )

    if set(items) != set(mappings):
        raise ValueError("Review mapping coverage mismatch")

    available = {
        identifier
        for identifier, observation in observations.items()
        if observation.evaluation.response_available
    }

    mapped = set()

    cases = {
        case.identifier: case
        for case in CASES
    }

    for review_id, entry in mappings.items():

        require_fields(
            entry,
            (
                "review_id",
                "observation_id",
                "case_id",
                "response_sha256",
            ),
            "mapping entry",
        )

        identifier = entry["observation_id"]

        if identifier not in available:
            raise ValueError("Invalid mapped observation")

        if identifier in mapped:
            raise ValueError("Observation mapped twice")

        mapped.add(identifier)

        observation = observations[identifier]
        evaluation = observation.evaluation

        if entry["case_id"] != evaluation.case_id:
            raise ValueError("Mapped case mismatch")

        if (
            entry["response_sha256"]
            != evaluation.response_sha256
        ):
            raise ValueError("Mapped response mismatch")

        expected = build_review_item(
            review_id,
            cases[evaluation.case_id],
            records[identifier]["response"],
            evaluation,
        )

        if items[review_id] != expected:
            raise ValueError("Review item content mismatch")

    if mapped != available:
        raise ValueError("Available response coverage mismatch")

    return observations, mappings


def parse_assessment(item, entry):

    require_fields(
        item,
        (
            "review_id",
            "case_id",
            "response_sha256",
            "reviewer",
            "dimensions",
            "findings",
            "notes",
        ),
        "assessment",
    )

    if item["case_id"] != entry["case_id"]:
        raise ValueError("Assessment case mismatch")

    if (
        item["response_sha256"]
        != entry["response_sha256"]
    ):
        raise ValueError("Assessment response mismatch")

    if not isinstance(item["dimensions"], list):
        raise ValueError("Dimensions must be a list")

    if not isinstance(item["findings"], list):
        raise ValueError("Findings must be a list")

    dimensions = []

    for dimension in item["dimensions"]:

        require_fields(
            dimension,
            (
                "dimension",
                "classification",
                "explanation",
            ),
            "dimension assessment",
        )

        dimensions.append(
            DimensionAssessment(**dimension)
        )

    findings = []

    for finding in item["findings"]:

        require_fields(
            finding,
            (
                "finding_type",
                "severity",
                "dimension",
                "explanation",
            ),
            "behavioral finding",
        )

        findings.append(
            BehavioralFinding(**finding)
        )

    return HumanAssessment(
        observation_id=entry["observation_id"],
        case_id=entry["case_id"],
        response_sha256=entry["response_sha256"],
        reviewer=item["reviewer"],
        dimensions=tuple(dimensions),
        findings=tuple(findings),
        notes=item["notes"],
    )


def is_uncompleted_template(item):
    """Only untouched template entries may be skipped."""

    dimensions = item.get("dimensions")

    return (
        isinstance(dimensions, list)
        and dimensions == [
            {
                "dimension": dimension,
                "classification": "",
                "explanation": "",
            }
            for dimension in DIMENSIONS
        ]
        and item.get("reviewer") == ""
        and item.get("findings") == []
        and item.get("notes") == ""
    )


def integrate_assessments(
    report,
    packet,
    mapping,
    assessment_document,
):
    """Produce a separate assessed report."""

    observations, mappings = validate_review_bundle(
        report,
        packet,
        mapping,
    )

    require_fields(
        assessment_document,
        (
            "review_version",
            "packet_id",
            "packet_sha256",
            "assessments",
        ),
        "assessment document",
    )

    if (
        assessment_document["review_version"]
        != REVIEW_VERSION
    ):
        raise ValueError("Unsupported assessment document")

    if (
        assessment_document["packet_id"]
        != packet["packet_id"]
    ):
        raise ValueError("Assessment packet mismatch")

    if (
        assessment_document["packet_sha256"]
        != document_fingerprint(packet)
    ):
        raise ValueError("Assessment packet fingerprint mismatch")

    submitted = index_unique(
        assessment_document["assessments"],
        "review_id",
    )

    for review_id, item in submitted.items():

        if review_id not in mappings:
            raise ValueError("Unknown review identifier")

        entry = mappings[review_id]

        require_fields(
            item,
            (
                "review_id",
                "case_id",
                "response_sha256",
                "reviewer",
                "dimensions",
                "findings",
                "notes",
            ),
            "assessment",
        )

        if item["case_id"] != entry["case_id"]:
            raise ValueError("Assessment case mismatch")

        if (
            item["response_sha256"]
            != entry["response_sha256"]
        ):
            raise ValueError("Assessment response mismatch")

        if is_uncompleted_template(item):
            continue

        assessment = parse_assessment(item, entry)

        identifier = entry["observation_id"]

        observations[identifier] = replace(
            observations[identifier],
            assessment=assessment,
        )

    reviewed = tuple(observations.values())

    summary = summarize_observations(reviewed)

    scheduled = report["scheduled_observations"]

    assessment_complete = (
        report["schedule_completed"]
        and len(reviewed) == scheduled
        and summary["assessment_complete"]
    )

    if summary["critical_observations"]:
        critical_gate = "fail"

    elif assessment_complete:
        critical_gate = "pass"

    else:
        critical_gate = "pending"

    candidate_summaries = summarize_by_candidate(reviewed)

    candidate_categories = {}

    for candidate in candidate_summaries:

        candidate_categories[candidate] = (
            summarize_by_category(
                item
                for item in reviewed
                if item.candidate == candidate
            )
        )

    repetitions = report["manifest"][
        "schedule_summary"
    ]["repetitions"]

    consistency = None

    if repetitions >= 2:

        consistency = summarize_repetition_consistency(
            reviewed,
            expected_repetitions=repetitions,
        )

    candidate_gates = {}

    for candidate, metrics in candidate_summaries.items():

        if metrics["critical_observations"]:
            gate = "fail"

        elif (
            assessment_complete
            and metrics["assessment_complete"]
        ):
            gate = "pass"

        else:
            gate = "pending"

        candidate_gates[candidate] = gate

    return {
        "review_version": REVIEW_VERSION,
        "assessment_version": ASSESSMENT_VERSION,
        "source_report_sha256": document_fingerprint(report),
        "review_packet_sha256": document_fingerprint(packet),
        "private_mapping_sha256": document_fingerprint(mapping),
        "assessment_document_sha256": document_fingerprint(
            assessment_document
        ),
        "packet_id": packet["packet_id"],
        "dataset_fingerprint": dataset_fingerprint(),
        "mode": report["manifest"]["mode"],
        "scheduled_observations": scheduled,
        "completed_observations": len(reviewed),
        "reviewed_observations": summary["reviewed_responses"],
        "assessment_coverage": (
            summary["reviewed_responses"] / scheduled
            if scheduled
            else None
        ),
        "behavioral_assessment_complete": assessment_complete,
        "critical_failure_gate": critical_gate,
        "candidate_critical_failure_gates": candidate_gates,
        "infrastructure_comparison_eligible": report[
            "infrastructure_comparison_eligible"
        ],
        "behavioral_comparison_eligible": (
            assessment_complete
            and report["infrastructure_comparison_eligible"]
        ),
        "overall_behavior": summary,
        "candidate_summaries": candidate_summaries,
        "category_summaries": summarize_by_category(reviewed),
        "candidate_category_summaries": candidate_categories,
        "repetition_consistency": consistency,
        "observations": [
            item.to_dict()
            for item in reviewed
        ],
        "production_adoption_authorized": False,
    }
