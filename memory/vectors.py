
import math
import sqlite3
import struct

from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path


VECTOR_SCHEMA_VERSION = 1

# ASCII identifier: GAIV
VECTOR_APPLICATION_ID = 0x47414956


def encode_vector(vector: list[float]) -> bytes:
    if not vector:
        raise ValueError("Vector cannot be empty")

    if any(
        type(value) not in (int, float)
        for value in vector
    ):
        raise ValueError(
            "Vector values must be numeric"
        )

    try:
        values = [float(value) for value in vector]

        if not all(map(math.isfinite, values)):
            raise ValueError(
                "Vector values must be finite"
            )

        encoded = struct.pack(
            f"<{len(values)}f",
            *values,
        )

    except (OverflowError, struct.error) as exc:
        raise ValueError(
            "Vector cannot be encoded as Float32"
        ) from exc

    # Validate the actual stored representation.
    decode_vector(encoded, len(values))

    return encoded


def decode_vector(
    data: bytes,
    dimensions: int,
) -> list[float]:

    if dimensions <= 0:
        raise ValueError(
            "Vector dimensions must be positive"
        )

    if len(data) != dimensions * 4:
        raise ValueError(
            "Invalid vector binary length"
        )

    values = list(
        struct.unpack(
            f"<{dimensions}f",
            data,
        )
    )

    if not all(map(math.isfinite, values)):
        raise ValueError(
            "Vector contains nonfinite values"
        )

    if not any(value != 0.0 for value in values):
        raise ValueError(
            "Vector cannot be zero"
        )

    return values


@dataclass(frozen=True)
class VectorRecord:
    memory_id: str
    fingerprint: str
    model_identity: str
    vector: list[float]

    @property
    def dimensions(self) -> int:
        return len(self.vector)


class VectorRepository:

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize()

    @contextmanager
    def _connection(self):
        with closing(
            sqlite3.connect(self.db_path)
        ) as conn:

            conn.row_factory = sqlite3.Row

            with conn:
                yield conn

    def _initialize(self):
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")

            version = conn.execute(
                "PRAGMA user_version"
            ).fetchone()[0]

            application_id = conn.execute(
                "PRAGMA application_id"
            ).fetchone()[0]

            tables = {
                row[0]
                for row in conn.execute("""
                    SELECT name
                    FROM sqlite_master
                    WHERE type = 'table'
                    AND name NOT LIKE 'sqlite_%'
                """)
            }

            if (
                version == VECTOR_SCHEMA_VERSION
                and application_id
                == VECTOR_APPLICATION_ID
                and tables == {"memory_vectors"}
            ):
                return

            if (
                version != 0
                or application_id != 0
                or tables
            ):
                raise RuntimeError(
                    "Not a supported vector database"
                )

            conn.execute("""
                CREATE TABLE memory_vectors (
                    memory_id TEXT PRIMARY KEY,
                    fingerprint TEXT NOT NULL,
                    model_identity TEXT NOT NULL,
                    dimensions INTEGER NOT NULL
                        CHECK (dimensions > 0),
                    vector BLOB NOT NULL,
                    CHECK (
                        length(vector) = dimensions * 4
                    )
                )
            """)

            conn.execute(
                f"PRAGMA application_id = "
                f"{VECTOR_APPLICATION_ID}"
            )

            conn.execute(
                f"PRAGMA user_version = "
                f"{VECTOR_SCHEMA_VERSION}"
            )

    def list_vectors(self) -> list[VectorRecord]:
        with self._connection() as conn:
            rows = conn.execute("""
                SELECT *
                FROM memory_vectors
                ORDER BY memory_id
            """).fetchall()

        return [
            VectorRecord(
                memory_id=row["memory_id"],
                fingerprint=row["fingerprint"],
                model_identity=row["model_identity"],
                vector=decode_vector(
                    row["vector"],
                    row["dimensions"],
                ),
            )
            for row in rows
        ]

    def replace_all(
        self,
        records: list[VectorRecord],
    ) -> None:

        ids = {
            record.memory_id
            for record in records
        }

        if len(ids) != len(records):
            raise ValueError(
                "Duplicate memory vector IDs"
            )

        identities = {
            record.model_identity
            for record in records
        }

        if len(identities) > 1:
            raise ValueError(
                "Mixed embedding model identities"
            )

        dimensions = {
            record.dimensions
            for record in records
        }

        if len(dimensions) > 1:
            raise ValueError(
                "Mixed vector dimensions"
            )

        rows = [
            (
                record.memory_id,
                record.fingerprint,
                record.model_identity,
                record.dimensions,
                encode_vector(record.vector),
            )
            for record in records
        ]

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")

            conn.execute(
                "DELETE FROM memory_vectors"
            )

            conn.executemany("""
                INSERT INTO memory_vectors (
                    memory_id,
                    fingerprint,
                    model_identity,
                    dimensions,
                    vector
                )
                VALUES (?, ?, ?, ?, ?)
            """, rows)
