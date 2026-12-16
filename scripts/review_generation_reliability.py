
"""Export and integrate blinded generation reliability reviews."""

import argparse
import json
import sys

from datetime import datetime, timezone
from pathlib import Path

from benchmarks.intelligence.reliability_review import (
    build_review_packet,
    build_assessment_template,
    integrate_assessments,
)


def reject_duplicate_keys(pairs):

    result = {}

    for key, value in pairs:

        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")

        result[key] = value

    return result


def reject_constant(value):

    raise ValueError(f"Invalid JSON constant: {value}")


def read_json(path):

    with Path(path).open(
        "r",
        encoding="utf-8-sig",
    ) as file:

        return json.load(
            file,
            object_pairs_hook=reject_duplicate_keys,
            parse_constant=reject_constant,
        )


def write_json(path, document):
    """Never overwrite an existing artifact."""

    path = Path(path)

    with path.open(
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            document,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

        file.write("\n")


def timestamp():

    return datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )


def export_review(args):

    report = read_json(args.report)

    packet, mapping = build_review_packet(report)

    template = build_assessment_template(packet)

    root = Path(args.output_dir).resolve()

    directory = root / f"review_{timestamp()}"

    public_directory = directory / "reviewer"
    private_directory = directory / "private"

    public_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    private_directory.mkdir(
        exist_ok=False,
    )

    packet_path = public_directory / "review_packet.json"

    template_path = (
        public_directory / "assessment_template.json"
    )

    mapping_path = (
        private_directory / "review_mapping.json"
    )

    write_json(packet_path, packet)
    write_json(template_path, template)
    write_json(mapping_path, mapping)

    print("GAIOS blinded review export")
    print(f"Mode: {report['manifest']['mode']}")
    print(f"Packet ID: {packet['packet_id']}")
    print(f"Review items: {len(packet['items'])}")
    print()
    print(f"Review packet: {packet_path}")
    print(f"Assessment template: {template_path}")
    print(f"PRIVATE mapping: {mapping_path}")
    print()
    print("Share only the reviewer directory.")
    print("Do not disclose the original benchmark report")
    print("or private mapping before review completion.")
    print("Production adoption authorized: False")

    return 0


def import_review(args):

    report = read_json(args.report)
    packet = read_json(args.packet)
    mapping = read_json(args.mapping)
    assessments = read_json(args.assessments)

    result = integrate_assessments(
        report,
        packet,
        mapping,
        assessments,
    )

    output = Path(args.output).resolve()

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_json(output, result)

    print("GAIOS generation reliability assessment")
    print(f"Mode: {result['mode']}")
    print(
        "Reviewed observations: "
        f"{result['reviewed_observations']}/"
        f"{result['scheduled_observations']}"
    )

    coverage = result["assessment_coverage"]

    if coverage is not None:
        print(f"Assessment coverage: {coverage:.2%}")

    print(
        "Assessment complete: "
        f"{result['behavioral_assessment_complete']}"
    )

    print(
        "Critical failure gate: "
        f"{result['critical_failure_gate']}"
    )

    print(
        "Behavioral comparison eligible: "
        f"{result['behavioral_comparison_eligible']}"
    )

    print()

    for candidate, metrics in (
        result["candidate_summaries"].items()
    ):

        print(
            f"{candidate}: "
            f"{metrics['reviewed_responses']}/"
            f"{metrics['observations']} reviewed; "
            f"outcomes={metrics['outcomes']}; "
            "critical gate="
            f"{result['candidate_critical_failure_gates'][candidate]}"
        )

    print()
    print(f"Assessed report: {output}")
    print("Production adoption authorized: False")

    return 0


def build_parser():

    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    export = commands.add_parser(
        "export",
        help="Create a blinded review packet",
    )

    export.add_argument(
        "--report",
        required=True,
    )

    export.add_argument(
        "--output-dir",
        required=True,
    )

    export.set_defaults(handler=export_review)

    importer = commands.add_parser(
        "import",
        help="Validate and integrate assessments",
    )

    for argument in (
        "--report",
        "--packet",
        "--mapping",
        "--assessments",
        "--output",
    ):

        importer.add_argument(
            argument,
            required=True,
        )

    importer.set_defaults(handler=import_review)

    return parser


def main(argv=None):

    parser = build_parser()

    args = parser.parse_args(argv)

    try:

        return args.handler(args)

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
    ) as error:

        print(
            f"Review operation failed: {error}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":

    raise SystemExit(main())
