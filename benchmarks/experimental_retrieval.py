
from contextlib import contextmanager
from dataclasses import (
    asdict,
    dataclass,
    replace,
)
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from config.settings import Settings

from core.embedding_transport import (
    validate_embedding_endpoint,
)

from core.embeddings import EmbeddingClient

from core.hybrid_retrieval import (
    HybridRetriever,
    HybridRetrievalPolicy,
)

from core.memory import MemoryManager

from core.memory_representation import (
    MemoryRepresentation,
    PRODUCTION_REPRESENTATION,
)

from core.model_identity import (
    get_embedding_model_identity,
)

from core.retrieval import (
    MemoryRetriever,
    RetrievalPolicy,
)

from core.retrieval_factory import (
    LEXICAL_ONLY_POLICY,
    HYBRID_LEXICAL_POLICY,
    PRODUCTION_SEMANTIC_POLICY,
    PRODUCTION_HYBRID_POLICY,
)

from core.retrieval_service import RetrievalService

from core.semantic_retrieval import (
    SemanticRetriever,
    SemanticRetrievalPolicy,
)

from core.vector_sync import VectorSynchronizer

from memory.database_safety import (
    validate_database_paths,
)

from memory.persistent import MemoryRepository
from memory.vectors import VectorRepository


@dataclass(frozen=True)
class ExperimentalRetrievalConfiguration:

    identifier: str = "R0"

    representation: MemoryRepresentation = (
        PRODUCTION_REPRESENTATION
    )

    lexical_only_policy: RetrievalPolicy = (
        LEXICAL_ONLY_POLICY
    )

    hybrid_lexical_policy: RetrievalPolicy = (
        HYBRID_LEXICAL_POLICY
    )

    semantic_policy: SemanticRetrievalPolicy = (
        PRODUCTION_SEMANTIC_POLICY
    )

    hybrid_policy: HybridRetrievalPolicy = (
        PRODUCTION_HYBRID_POLICY
    )

    batch_size: int = 16

    def __post_init__(self):

        if (
            not isinstance(self.identifier, str)
            or not self.identifier.strip()
        ):

            raise ValueError(
                "Configuration identifier is required"
            )

        expected_types = (
            (
                self.representation,
                MemoryRepresentation,
            ),
            (
                self.lexical_only_policy,
                RetrievalPolicy,
            ),
            (
                self.hybrid_lexical_policy,
                RetrievalPolicy,
            ),
            (
                self.semantic_policy,
                SemanticRetrievalPolicy,
            ),
            (
                self.hybrid_policy,
                HybridRetrievalPolicy,
            ),
        )

        for value, expected_type in expected_types:

            if not isinstance(value, expected_type):

                raise TypeError(
                    "Invalid experimental configuration"
                )

        if (
            type(self.batch_size) is not int
            or self.batch_size < 1
        ):

            raise ValueError(
                "Batch size must be a positive integer"
            )

    def to_dict(self) -> dict:

        return {
            "identifier": self.identifier,
            "representation_version": (
                self.representation.version
            ),
            "lexical_only_policy": asdict(
                self.lexical_only_policy
            ),
            "hybrid_lexical_policy": asdict(
                self.hybrid_lexical_policy
            ),
            "semantic_policy": asdict(
                self.semantic_policy
            ),
            "hybrid_policy": asdict(
                self.hybrid_policy
            ),
            "batch_size": self.batch_size,
        }


BASELINE_CONFIGURATION = (
    ExperimentalRetrievalConfiguration()
)


@dataclass(frozen=True)
class ExperimentalRetrievalWorkspace:

    settings: Settings

    configuration: (
        ExperimentalRetrievalConfiguration
    )

    service: RetrievalService

    synchronizer: VectorSynchronizer | None

    @property
    def manager(self) -> MemoryManager:

        return self.service.manager


@contextmanager
def open_experimental_workspace(
    settings: Settings,
    configuration: (
        ExperimentalRetrievalConfiguration
    ) = BASELINE_CONFIGURATION,
    *,
    mode: str = "hybrid",
    embedding_client_factory=EmbeddingClient,
    model_identity_provider=(
        get_embedding_model_identity
    ),
):

    if not isinstance(settings, Settings):

        raise TypeError(
            "Expected Settings instance"
        )

    if not isinstance(
        configuration,
        ExperimentalRetrievalConfiguration,
    ):

        raise TypeError(
            "Invalid experimental configuration"
        )

    if mode not in ("lexical", "hybrid"):

        raise ValueError(
            "Unsupported experimental retrieval mode"
        )

    endpoint = settings.embedding_url

    if mode == "hybrid":

        endpoint = validate_embedding_endpoint(
            endpoint,
            allow_external=False,
        )

        if urlsplit(endpoint).path != "/api/embed":

            raise ValueError(
                "Experimental hybrid retrieval requires "
                "an Ollama /api/embed endpoint"
            )

    with TemporaryDirectory(
        prefix="gaios_retrieval_experiment_"
    ) as directory:

        root = Path(directory).resolve()

        isolated = replace(
            settings,
            retrieval_mode=mode,
            embedding_url=endpoint,
            allow_external_embeddings=False,
            database_path=(
                root / "conversations.db"
            ),
            memory_database_path=(
                root / "memories.db"
            ),
            vector_database_path=(
                root / "vectors.db"
            ),
        )

        paths = validate_database_paths(
            isolated
        )

        if any(
            path.parent != root
            for path in paths
        ):

            raise RuntimeError(
                "Experimental database escaped workspace"
            )

        manager = MemoryManager(
            MemoryRepository(
                isolated.memory_database_path
            )
        )

        if mode == "lexical":

            lexical = MemoryRetriever(
                manager,
                policy=(
                    configuration.lexical_only_policy
                ),
            )

            service = RetrievalService(
                retriever=lexical,
                mode="lexical",
            )

            yield ExperimentalRetrievalWorkspace(
                settings=isolated,
                configuration=configuration,
                service=service,
                synchronizer=None,
            )

            return

        repository = VectorRepository(
            isolated.vector_database_path
        )

        client = embedding_client_factory(
            isolated
        )

        def identity_provider():

            return model_identity_provider(
                isolated
            )

        synchronizer = VectorSynchronizer(
            memory_manager=manager,
            vector_repository=repository,
            embedding_client=client,
            identity_provider=identity_provider,
            batch_size=configuration.batch_size,
            representation=configuration.representation,
        )

        lexical = MemoryRetriever(
            manager,
            policy=(
                configuration.hybrid_lexical_policy
            ),
        )

        semantic = SemanticRetriever(
            synchronizer,
            policy=configuration.semantic_policy,
        )

        hybrid = HybridRetriever(
            lexical_retriever=lexical,
            semantic_retriever=semantic,
            policy=configuration.hybrid_policy,
        )

        service = RetrievalService(
            retriever=hybrid,
            mode="hybrid",
        )

        yield ExperimentalRetrievalWorkspace(
            settings=isolated,
            configuration=configuration,
            service=service,
            synchronizer=synchronizer,
        )
