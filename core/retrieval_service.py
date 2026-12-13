
from dataclasses import asdict, dataclass
from time import perf_counter
from threading import RLock

from core.retrieval import MemoryRetriever
from core.hybrid_retrieval import HybridRetriever


@dataclass(frozen=True)
class RetrievalDiagnostics:

    configured_mode: str

    status: str = "not_started"

    result_count: int = 0

    elapsed_seconds: float = 0.0

    retrieval_methods: tuple[str, ...] = ()

    fallback_used: bool = False

    error_code: str | None = None

    def to_dict(self) -> dict:

        result = asdict(self)

        result["retrieval_methods"] = list(
            self.retrieval_methods
        )

        return result


class RetrievalService:

    def __init__(
        self,
        retriever: MemoryRetriever | HybridRetriever,
        mode: str,
    ):

        if mode not in ("lexical", "hybrid"):
            raise ValueError(
                "Unsupported retrieval mode"
            )

        if mode == "lexical":

            if not isinstance(
                retriever,
                MemoryRetriever,
            ):
                raise TypeError(
                    "Lexical mode requires "
                    "MemoryRetriever"
                )

        elif not isinstance(
            retriever,
            HybridRetriever,
        ):
            raise TypeError(
                "Hybrid mode requires "
                "HybridRetriever"
            )

        self._retriever = retriever

        self._mode = mode

        self.manager = retriever.manager

        self._lock = RLock()

        self._last_diagnostics = (
            RetrievalDiagnostics(
                configured_mode=mode,
            )
        )

    @property
    def mode(self) -> str:

        return self._mode

    @property
    def last_diagnostics(
        self,
    ) -> RetrievalDiagnostics:

        with self._lock:

            return self._last_diagnostics

    @staticmethod
    def _result_methods(
        results: list[dict],
        mode: str,
    ) -> tuple[str, ...]:

        if not results:
            return ()

        if mode == "lexical":
            return ("lexical",)

        methods = set()

        for result in results:

            for method in result.get(
                "retrieval_methods",
                [],
            ):

                if method in (
                    "lexical",
                    "semantic",
                ):
                    methods.add(method)

        return tuple(sorted(methods))

    def retrieve(
        self,
        query: str,
    ) -> list[dict]:

        with self._lock:

            started = perf_counter()

            try:

                if not isinstance(query, str):

                    raise TypeError(
                        "Retrieval query must be a string"
                    )

                if not MemoryRetriever.tokenize(
                    query
                ):

                    self._last_diagnostics = (
                        RetrievalDiagnostics(
                            configured_mode=self.mode,
                            status="skipped",
                            elapsed_seconds=(
                                perf_counter() - started
                            ),
                        )
                    )

                    return []

                results = self._retriever.retrieve(
                    query
                )

                fallback_used = (
                    self.mode == "hybrid"
                    and
                    self._retriever.last_semantic_error
                    is not None
                )

                methods = self._result_methods(
                    results,
                    self.mode,
                )

                self._last_diagnostics = (
                    RetrievalDiagnostics(
                        configured_mode=self.mode,
                        status=(
                            "degraded"
                            if fallback_used
                            else "success"
                        ),
                        result_count=len(results),
                        elapsed_seconds=(
                            perf_counter() - started
                        ),
                        retrieval_methods=methods,
                        fallback_used=fallback_used,
                        error_code=(
                            "semantic_retrieval_failed"
                            if fallback_used
                            else None
                        ),
                    )
                )

                return results

            except Exception:

                self._last_diagnostics = (
                    RetrievalDiagnostics(
                        configured_mode=self.mode,
                        status="failed",
                        elapsed_seconds=(
                            perf_counter() - started
                        ),
                        error_code="retrieval_failed",
                    )
                )

                raise
