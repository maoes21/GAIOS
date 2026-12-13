
from dataclasses import replace
from urllib.parse import urlsplit

from config.settings import Settings

from core.embedding_transport import (
    validate_embedding_endpoint,
    EmbeddingEndpointError,
)

from core.embeddings import EmbeddingClient

from core.memory import MemoryManager

from core.model_identity import (
    get_embedding_model_identity,
)

from core.retrieval import (
    MemoryRetriever,
    RetrievalPolicy,
)

from core.semantic_retrieval import (
    SemanticRetriever,
    SemanticRetrievalPolicy,
)

from core.hybrid_retrieval import (
    HybridRetriever,
    HybridRetrievalPolicy,
)

from core.vector_sync import VectorSynchronizer

from core.retrieval_service import RetrievalService

from memory.database_safety import (
    validate_database_paths,
)

from memory.persistent import MemoryRepository

from memory.vectors import VectorRepository


# Production policy established in ADR-0001.

LEXICAL_ONLY_POLICY = RetrievalPolicy(
    max_memories=5,
    min_score=1,
)

HYBRID_LEXICAL_POLICY = RetrievalPolicy(
    max_memories=10,
    min_score=1,
)

PRODUCTION_SEMANTIC_POLICY = (
    SemanticRetrievalPolicy(
        max_memories=10,
        min_similarity=0.63,
    )
)

PRODUCTION_HYBRID_POLICY = (
    HybridRetrievalPolicy(
        max_memories=5,
        rank_constant=10,
        lexical_weight=1.0,
        semantic_weight=1.0,
    )
)


def create_retrieval_service(
    settings: Settings,
) -> RetrievalService:

    if settings.retrieval_mode not in (
        "lexical",
        "hybrid",
    ):

        raise ValueError(
            "Unsupported retrieval mode"
        )

    paths = validate_database_paths(
        settings
    )

    (
        conversation_path,
        memory_path,
        vector_path,
    ) = paths

    resolved_settings = replace(
        settings,
        database_path=conversation_path,
        memory_database_path=memory_path,
        vector_database_path=vector_path,
    )

    if settings.retrieval_mode == "hybrid":

        endpoint = validate_embedding_endpoint(
            settings.embedding_url,
            allow_external=(
                settings.allow_external_embeddings
            ),
        )

        if urlsplit(endpoint).path != "/api/embed":

            raise EmbeddingEndpointError(
                "Hybrid retrieval requires "
                "an Ollama /api/embed endpoint"
            )

        resolved_settings = replace(
            resolved_settings,
            embedding_url=endpoint,
        )

    memory_repository = MemoryRepository(
        memory_path
    )

    memory_manager = MemoryManager(
        memory_repository
    )

    if settings.retrieval_mode == "lexical":

        lexical = MemoryRetriever(
            memory_manager,
            policy=LEXICAL_ONLY_POLICY,
        )

        return RetrievalService(
            retriever=lexical,
            mode="lexical",
        )

    vector_repository = VectorRepository(
        vector_path
    )

    embedding_client = EmbeddingClient(
        resolved_settings
    )

    def identity_provider() -> str:

        return get_embedding_model_identity(
            resolved_settings
        )

    synchronizer = VectorSynchronizer(
        memory_manager=memory_manager,
        vector_repository=vector_repository,
        embedding_client=embedding_client,
        identity_provider=identity_provider,
    )

    lexical = MemoryRetriever(
        memory_manager,
        policy=HYBRID_LEXICAL_POLICY,
    )

    semantic = SemanticRetriever(
        synchronizer,
        policy=PRODUCTION_SEMANTIC_POLICY,
    )

    hybrid = HybridRetriever(
        lexical_retriever=lexical,
        semantic_retriever=semantic,
        policy=PRODUCTION_HYBRID_POLICY,
    )

    return RetrievalService(
        retriever=hybrid,
        mode="hybrid",
    )
