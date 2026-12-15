
from dataclasses import dataclass


DEFAULT_REPETITIONS = 3

VALID_STAGES = frozenset({
    "B0",
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
})


@dataclass(frozen=True)
class ExperimentConfiguration:

    identifier: str
    representation: str | None = None
    acceptance: str | None = None
    assessor: str | None = None
    production: bool = False

    def __post_init__(self):

        if (
            not isinstance(self.identifier, str)
            or not self.identifier.strip()
        ):

            raise ValueError(
                "Configuration identifier is required"
            )

        if type(self.production) is not bool:

            raise TypeError(
                "Production flag must be boolean"
            )

        for value, allowed in (
            (
                self.representation,
                {"R0", "R1", "R2", "R3"},
            ),
            (
                self.acceptance,
                {"A0", "A1", "A2", "A3", "A4"},
            ),
            (
                self.assessor,
                {"S0", "S1"},
            ),
        ):

            if value is not None:

                if (
                    not isinstance(value, str)
                    or value not in allowed
                ):

                    raise ValueError(
                        "Unknown candidate identifier"
                    )

        if self.production:

            if any(
                value is not None
                for value in (
                    self.representation,
                    self.acceptance,
                    self.assessor,
                )
            ):

                raise ValueError(
                    "Production reference must not "
                    "override experimental components"
                )

        elif (
            self.representation is None
            and self.acceptance is None
        ):

            if self.assessor is None:

                raise ValueError(
                    "Configuration has no components"
                )

        elif (
            self.representation is None
            or self.acceptance is None
        ):

            raise ValueError(
                "Retrieval configurations require "
                "representation and acceptance"
            )

    def to_dict(self):

        return {
            "identifier": self.identifier,
            "representation": self.representation,
            "acceptance": self.acceptance,
            "assessor": self.assessor,
            "production": self.production,
        }


@dataclass(frozen=True)
class ScheduleEntry:

    sequence: int
    stage: str
    repetition: int
    case_id: str
    configuration: ExperimentConfiguration

    def to_dict(self):

        return {
            "sequence": self.sequence,
            "stage": self.stage,
            "repetition": self.repetition,
            "case_id": self.case_id,
            "configuration": (
                self.configuration.to_dict()
            ),
        }


def stage_configurations(stage):

    if stage == "B0":

        return (
            ExperimentConfiguration(
                identifier="production",
                production=True,
            ),
        )

    if stage == "B1":

        return tuple(
            ExperimentConfiguration(
                identifier=f"R{index}-A0",
                representation=f"R{index}",
                acceptance="A0",
            )
            for index in range(4)
        )

    if stage == "B2":

        return tuple(
            ExperimentConfiguration(
                identifier=f"R0-A{index}",
                representation="R0",
                acceptance=f"A{index}",
            )
            for index in range(5)
        )

    if stage == "B4":

        return tuple(
            ExperimentConfiguration(
                identifier=f"S{index}",
                assessor=f"S{index}",
            )
            for index in range(2)
        )

    if stage in {"B3", "B5"}:

        raise ValueError(
            "Selected configurations must be "
            "provided explicitly"
        )

    raise ValueError(
        "Unknown benchmark stage"
    )


def rotate(values, offset):

    values = tuple(values)

    if not values:

        return values

    offset %= len(values)

    return (
        values[offset:]
        + values[:offset]
    )


def validate_stage_configuration(
    stage,
    configuration,
):

    if stage == "B0":

        valid = configuration.production

    elif stage == "B1":

        valid = (
            not configuration.production
            and configuration.representation
            is not None
            and configuration.acceptance == "A0"
            and configuration.assessor is None
        )

    elif stage == "B2":

        valid = (
            not configuration.production
            and configuration.representation == "R0"
            and configuration.acceptance
            is not None
            and configuration.assessor is None
        )

    elif stage == "B3":

        valid = (
            not configuration.production
            and configuration.representation
            is not None
            and configuration.acceptance
            is not None
            and configuration.assessor is None
        )

    elif stage == "B4":

        valid = (
            not configuration.production
            and configuration.representation is None
            and configuration.acceptance is None
            and configuration.assessor is not None
        )

    elif stage == "B5":

        valid = (
            not configuration.production
            and configuration.representation
            is not None
            and configuration.acceptance
            is not None
            and configuration.assessor is not None
        )

    else:

        valid = False

    if not valid:

        raise ValueError(
            "Configuration is incompatible "
            "with benchmark stage"
        )


def build_schedule(
    cases,
    stage,
    *,
    repetitions=DEFAULT_REPETITIONS,
    configurations=None,
):

    if stage not in VALID_STAGES:

        raise ValueError(
            "Unknown benchmark stage"
        )

    if (
        type(repetitions) is not int
        or repetitions <= 0
    ):

        raise ValueError(
            "Repetitions must be a positive integer"
        )

    cases = tuple(cases)

    if not cases:

        raise ValueError(
            "At least one case is required"
        )

    case_ids = [
        case["id"]
        for case in cases
    ]

    if any(
        not isinstance(identifier, str)
        or not identifier.strip()
        for identifier in case_ids
    ):

        raise ValueError(
            "Invalid case identifier"
        )

    if len(set(case_ids)) != len(case_ids):

        raise ValueError(
            "Duplicate case identifiers"
        )

    if configurations is None:

        configurations = stage_configurations(
            stage
        )

    configurations = tuple(configurations)

    if not configurations:

        raise ValueError(
            "At least one configuration is required"
        )

    identifiers = set()
    signatures = set()

    for configuration in configurations:

        if not isinstance(
            configuration,
            ExperimentConfiguration,
        ):

            raise TypeError(
                "Invalid experiment configuration"
            )

        validate_stage_configuration(
            stage,
            configuration,
        )

        if configuration.identifier in identifiers:

            raise ValueError(
                "Duplicate configuration identifier"
            )

        signature = (
            configuration.representation,
            configuration.acceptance,
            configuration.assessor,
            configuration.production,
        )

        if signature in signatures:

            raise ValueError(
                "Duplicate effective configuration"
            )

        identifiers.add(
            configuration.identifier
        )

        signatures.add(signature)

    entries = []

    for repetition in range(
        1,
        repetitions + 1,
    ):

        ordered_cases = rotate(
            case_ids,
            repetition - 1,
        )

        for case_index, case_id in enumerate(
            ordered_cases
        ):

            original_index = (
                case_index + repetition - 1
            ) % len(case_ids)

            ordered_configurations = rotate(
                configurations,
                original_index + repetition - 1,
            )

            for configuration in ordered_configurations:

                entries.append(
                    ScheduleEntry(
                        sequence=len(entries) + 1,
                        stage=stage,
                        repetition=repetition,
                        case_id=case_id,
                        configuration=configuration,
                    )
                )

    return tuple(entries)
