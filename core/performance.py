
import math

from dataclasses import asdict, dataclass


def duration_seconds(value: object) -> float | None:
    """
    Convert a non-negative duration in nanoseconds
    into seconds.

    Invalid or unavailable values become None.
    """

    if type(value) not in (int, float):
        return None

    try:
        seconds = value / 1_000_000_000

    except (OverflowError, ValueError):
        return None

    if not math.isfinite(seconds):
        return None

    if seconds < 0:
        return None

    return seconds


def token_count(value: object) -> int | None:
    """
    Validate a non-negative integer token count.
    """

    if type(value) is not int:
        return None

    if value < 0:
        return None

    return value


def tokens_per_second(
    count: int | None,
    duration: float | None,
) -> float | None:

    if count is None or duration is None:
        return None

    if count < 0 or duration <= 0:
        return None

    try:
        rate = count / duration

    except (OverflowError, ZeroDivisionError):
        return None

    if not math.isfinite(rate):
        return None

    return rate


@dataclass(frozen=True)
class InferenceMetrics:

    wall_seconds: float

    total_seconds: float | None = None

    load_seconds: float | None = None

    prompt_eval_seconds: float | None = None

    generation_seconds: float | None = None

    prompt_tokens: int | None = None

    generated_tokens: int | None = None

    @property
    def prompt_tokens_per_second(
        self,
    ) -> float | None:

        return tokens_per_second(
            self.prompt_tokens,
            self.prompt_eval_seconds,
        )

    @property
    def generation_tokens_per_second(
        self,
    ) -> float | None:

        return tokens_per_second(
            self.generated_tokens,
            self.generation_seconds,
        )

    @classmethod
    def from_ollama(
        cls,
        response: dict,
        wall_seconds: float,
    ) -> "InferenceMetrics":

        return cls(
            wall_seconds=wall_seconds,

            total_seconds=duration_seconds(
                response.get("total_duration")
            ),

            load_seconds=duration_seconds(
                response.get("load_duration")
            ),

            prompt_eval_seconds=duration_seconds(
                response.get("prompt_eval_duration")
            ),

            generation_seconds=duration_seconds(
                response.get("eval_duration")
            ),

            prompt_tokens=token_count(
                response.get("prompt_eval_count")
            ),

            generated_tokens=token_count(
                response.get("eval_count")
            ),
        )

    def to_dict(self) -> dict:

        result = asdict(self)

        result["prompt_tokens_per_second"] = (
            self.prompt_tokens_per_second
        )

        result["generation_tokens_per_second"] = (
            self.generation_tokens_per_second
        )

        return result


@dataclass(frozen=True)
class InferenceResult:

    content: str

    metrics: InferenceMetrics


@dataclass(frozen=True)
class RequestMetrics:

    status: str = "not_started"

    total_seconds: float | None = None

    retrieval_seconds: float | None = None

    history_seconds: float | None = None

    context_seconds: float | None = None

    inference_seconds: float | None = None

    persistence_seconds: float | None = None

    inference_metrics: InferenceMetrics | None = None

    error_code: str | None = None

    @property
    def application_overhead_seconds(
        self,
    ) -> float | None:

        if self.status != "success":
            return None

        if self.total_seconds is None:
            return None

        stages = (
            self.retrieval_seconds,
            self.history_seconds,
            self.context_seconds,
            self.inference_seconds,
            self.persistence_seconds,
        )

        measured = sum(
            value
            for value in stages
            if value is not None
        )

        return max(
            0.0,
            self.total_seconds - measured,
        )

    def to_dict(self) -> dict:

        result = asdict(self)

        if self.inference_metrics is not None:

            result["inference_metrics"] = (
                self.inference_metrics.to_dict()
            )

        result["application_overhead_seconds"] = (
            self.application_overhead_seconds
        )

        return result
