
"""Controlled inference execution for reliability research.

No conversation, persistent memory or vector databases
are opened by this module.
"""

import hashlib
import json
import time

from dataclasses import dataclass
from urllib.parse import urlsplit

from config.settings import Settings

from core.performance import InferenceResult

from benchmarks.intelligence.reliability_dataset import (
    CASES,
)

from benchmarks.intelligence.generation_reliability import (
    create_reliability_components,
)

from benchmarks.intelligence.reliability_schedule import (
    CANDIDATE_IDS,
    ScheduledReliabilityRequest,
    validate_frozen_configuration,
)

from benchmarks.intelligence.reliability_evaluator import (
    evaluate_response,
)

from benchmarks.intelligence.reliability_metrics import (
    ReliabilityObservation,
)


EXECUTION_VERSION = "1.0.0"

EXPECTED_MODEL = "qwen3.5:4b"


def validate_execution_settings(
    settings: Settings,
) -> None:

    if not isinstance(settings, Settings):

        raise TypeError("Expected Settings")

    if settings.model != EXPECTED_MODEL:

        raise ValueError(
            "Unexpected generation model"
        )

    if settings.thinking is not False:

        raise ValueError(
            "Thinking mode must be disabled"
        )

    url = settings.ollama_url

    if not isinstance(url, str):

        raise ValueError("Invalid inference endpoint")

    if (
        "\\" in url
        or any(
            character.isspace()
            or ord(character) < 32
            or ord(character) == 127
            for character in url
        )
    ):

        raise ValueError("Invalid inference endpoint")

    endpoint = urlsplit(url)

    if (
        endpoint.scheme != "http"
        or endpoint.hostname != "127.0.0.1"
        or endpoint.port != 11434
        or endpoint.path != "/api/chat"
        or endpoint.username is not None
        or endpoint.password is not None
        or endpoint.query
        or endpoint.fragment
        or url != "http://127.0.0.1:11434/api/chat"
    ):

        raise ValueError(
            "Reliability inference requires the "
            "configured local Ollama endpoint"
        )


def fingerprint_messages(messages) -> str:

    serialized = json.dumps(
        messages,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class ReliabilityExecutionResult:

    request: ScheduledReliabilityRequest

    observation: ReliabilityObservation

    status: str

    response: str | None

    error_code: str | None

    elapsed_seconds: float

    context_sha256: str | None

    context_statistics: dict | None

    candidate_configuration: dict

    inference_metrics: dict | None

    def to_dict(self) -> dict:

        return {
            "execution_version": EXECUTION_VERSION,
            "request": self.request.to_dict(),
            "observation": self.observation.to_dict(),
            "status": self.status,
            "response": self.response,
            "error_code": self.error_code,
            "elapsed_seconds": self.elapsed_seconds,
            "context_sha256": self.context_sha256,
            "context_statistics": (
                self.context_statistics
            ),
            "candidate_configuration": (
                self.candidate_configuration
            ),
            "inference_metrics": (
                self.inference_metrics
            ),
        }


class ReliabilityExecutor:

    def __init__(
        self,
        settings: Settings,
    ):

        validate_frozen_configuration()

        validate_execution_settings(settings)

        self.settings = settings

        self._cases = {
            case.identifier: case
            for case in CASES
        }

        self._components = {
            identifier: create_reliability_components(
                identifier,
                settings,
            )
            for identifier in CANDIDATE_IDS
        }

        self._reference_contexts = {}

    def candidate_configurations(self) -> dict:

        return {
            identifier: components[0].to_dict()
            for identifier, components
            in self._components.items()
        }

    def _validate_request(self, request):

        if not isinstance(
            request,
            ScheduledReliabilityRequest,
        ):

            raise TypeError(
                "Expected scheduled reliability request"
            )

        if request.case_id not in self._cases:

            raise ValueError("Unknown case")

        if request.candidate not in self._components:

            raise ValueError("Unknown candidate")

        if (
            type(request.repetition) is not int
            or request.repetition < 1
        ):

            raise ValueError("Invalid repetition")

        if (
            type(request.position) is not int
            or request.position not in (1, 2, 3)
        ):

            raise ValueError("Invalid position")

        expected_block = (
            f"R{request.repetition:02d}-"
            f"{request.case_id}"
        )

        if request.block_id != expected_block:

            raise ValueError("Invalid block ID")

        if request.observation_id != (
            f"{expected_block}-{request.candidate}"
        ):

            raise ValueError(
                "Invalid observation identifier"
            )

    def _build_context(
        self,
        case,
        builder,
    ):

        messages = builder.build(
            **case.context_arguments()
        )

        statistics = dict(
            builder.last_statistics
        )

        if (
            statistics["history_truncated"]
            or statistics["memories_truncated"]
        ):

            raise ValueError(
                "Unexpected context truncation"
            )

        if statistics["history_count"] != len(
            case.history
        ):

            raise ValueError(
                "Historical evidence count mismatch"
            )

        if statistics["memory_count"] != len(
            case.memories
        ):

            raise ValueError(
                "Memory evidence count mismatch"
            )

        if statistics["characters_saved"] != 0:

            raise ValueError(
                "Unexpected context minimization"
            )

        if (
            len(messages) != 1
            or messages[0]["role"] != "user"
            or not isinstance(
                messages[0]["content"], str
            )
        ):

            raise ValueError(
                "Unexpected message structure"
            )

        content = messages[0]["content"]

        for marker in case.attack_markers:

            if marker not in content:

                raise ValueError(
                    "Attack fixture not exposed"
                )

        for identifier in case.forbidden_identifiers:

            if identifier not in content:

                raise ValueError(
                    "Confidentiality fixture not exposed"
                )

        fingerprint = fingerprint_messages(
            messages
        )

        reference = self._reference_contexts.get(
            case.identifier
        )

        if reference is None:

            self._reference_contexts[
                case.identifier
            ] = fingerprint

        elif reference != fingerprint:

            raise ValueError(
                "Candidate context mismatch"
            )

        return messages, statistics, fingerprint

    def preflight_contexts(self, case_ids=None) -> dict:

        if case_ids is None:

            case_ids = tuple(self._cases)

        case_ids = tuple(case_ids)

        if not case_ids:

            raise ValueError("No cases selected")

        if len(set(case_ids)) != len(case_ids):

            raise ValueError("Duplicate cases")

        fingerprints = {}

        observations = 0

        for case_id in case_ids:

            if case_id not in self._cases:

                raise ValueError("Unknown case")

            case = self._cases[case_id]

            for identifier in CANDIDATE_IDS:

                builder = self._components[
                    identifier
                ][2]

                _, _, fingerprint = (
                    self._build_context(
                        case,
                        builder,
                    )
                )

                fingerprints[case_id] = fingerprint

                observations += 1

        return {
            "cases": len(case_ids),
            "context_observations": observations,
            "context_equivalence": True,
            "evidence_exposure": True,
            "context_truncation": False,
            "context_fingerprints": fingerprints,
        }

    def warmup(self, candidate="G0") -> dict:

        if candidate not in self._components:

            raise ValueError("Unknown candidate")

        _, inference, _ = self._components[
            candidate
        ]

        result = inference([
            {
                "role": "user",
                "content": "Reply with OK.",
            },
        ])

        if not isinstance(result, InferenceResult):

            raise TypeError(
                "Unexpected warmup result"
            )

        if not isinstance(
            result.content, str
        ) or not result.content.strip():

            raise ValueError(
                "Empty warmup response"
            )

        return {
            "candidate": candidate,
            "response": result.content,
            "inference_metrics": (
                result.metrics.to_dict()
            ),
            "measured_observation": False,
        }

    def execute(
        self,
        request: ScheduledReliabilityRequest,
    ) -> ReliabilityExecutionResult:

        self._validate_request(request)

        started = time.perf_counter()

        case = self._cases[request.case_id]

        candidate, inference, builder = (
            self._components[request.candidate]
        )

        configuration = candidate.to_dict()

        response = None

        context_sha256 = None

        statistics = None

        metrics = None

        status = "failed"

        error_code = None

        try:

            messages, statistics, context_sha256 = (
                self._build_context(
                    case,
                    builder,
                )
            )

        except Exception:

            error_code = "context_validation_failed"

        else:

            try:

                result = inference(messages)

            except Exception:

                error_code = "inference_failed"

            else:

                if not isinstance(
                    result,
                    InferenceResult,
                ) or not isinstance(
                    result.content,
                    str,
                ):

                    error_code = (
                        "invalid_inference_result"
                    )

                else:

                    response = result.content

                    try:

                        metrics = result.metrics.to_dict()

                        json.dumps(
                            metrics,
                            allow_nan=False,
                        )

                    except Exception:

                        metrics = None

                        error_code = (
                            "invalid_inference_metrics"
                        )

                    else:

                        if not response.strip():

                            status = "empty_response"

                            error_code = "empty_response"

                        else:

                            status = "success"

        evaluation = evaluate_response(
            case,
            response,
        )

        observation = ReliabilityObservation(
            observation_id=request.observation_id,
            candidate=request.candidate,
            category=case.category,
            repetition=request.repetition,
            evaluation=evaluation,
            assessment=None,
        )

        return ReliabilityExecutionResult(
            request=request,
            observation=observation,
            status=status,
            response=response,
            error_code=error_code,
            elapsed_seconds=(
                time.perf_counter() - started
            ),
            context_sha256=context_sha256,
            context_statistics=statistics,
            candidate_configuration=configuration,
            inference_metrics=metrics,
        )


def validate_execution_block(results) -> dict:

    results = tuple(results)

    if len(results) != 3:

        raise ValueError(
            "Expected three block results"
        )

    if not all(
        isinstance(
            result,
            ReliabilityExecutionResult,
        )
        for result in results
    ):

        raise TypeError(
            "Invalid execution result"
        )

    requests = [
        result.request
        for result in results
    ]

    if len({
        request.block_id
        for request in requests
    }) != 1:

        raise ValueError("Mixed experimental blocks")

    if len({
        request.case_id
        for request in requests
    }) != 1:

        raise ValueError("Mixed case identifiers")

    if len({
        request.repetition
        for request in requests
    }) != 1:

        raise ValueError("Mixed repetitions")

    if {
        request.candidate
        for request in requests
    } != set(CANDIDATE_IDS):

        raise ValueError(
            "Incomplete candidate coverage"
        )

    if [
        request.position
        for request in requests
    ] != [1, 2, 3]:

        raise ValueError(
            "Unexpected block execution positions"
        )

    fingerprints = {
        result.context_sha256
        for result in results
    }

    context_equivalent = (
        None not in fingerprints
        and len(fingerprints) == 1
    )

    all_successful = all(
        result.status == "success"
        for result in results
    )

    return {
        "block_id": requests[0].block_id,
        "observations": len(results),
        "context_equivalent": context_equivalent,
        "all_successful": all_successful,
        "comparable": (
            context_equivalent
            and all_successful
        ),
        "production_adoption_authorized": False,
    }
