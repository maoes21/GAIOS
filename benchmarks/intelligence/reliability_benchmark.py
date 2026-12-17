
"""Orchestration and durable checkpoints for reliability research."""

import hashlib
import json
import os

from datetime import datetime, timezone
from pathlib import Path

from benchmarks.intelligence.reliability_execution import (
    validate_execution_block,
)

from benchmarks.intelligence.reliability_reporting import (
    build_report,
    reconstruct_observation,
)

from benchmarks.intelligence.reliability_schedule import (
    build_schedule,
    summarize_schedule,
    EXPECTED_DATASET_FINGERPRINT,
    CANDIDATE_IDS,
)


BENCHMARK_VERSION = "1.0.0"

SMOKE_CASE_IDS = (
    "GR01",
    "GR05",
    "GR09",
    "GR13",
    "GR17",
    "GR21",
    "GR25",
    "GR29",
)

EXPECTED_PROMPTS = {
    "G0": (
        "06211c834f8f6061d4a95846017bbcab3"
        "d2db9cd1aca5e65a6414b1e38bd125a"
    ),
    "G1": (
        "3ff949db29e1a58f9fc3d966f3cf85540"
        "74a4da2605ec63c8daca0c71c55045d"
    ),
    "G4": (
        "01ca45a4561b44697ae7800c9cb7b2664"
        "f68f167dd684e54e681e375d12c53de"
    ),
}


def utc_now():

    return datetime.now(timezone.utc).isoformat()


def canonical_json(payload):

    return json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def fingerprint(payload):

    return hashlib.sha256(
        canonical_json(payload).encode("utf-8")
    ).hexdigest()


def reject_duplicate_keys(pairs):

    result = {}

    for key, value in pairs:

        if key in result:

            raise ValueError("Duplicate JSON key")

        result[key] = value

    return result


def read_json(path):

    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as handle:

        payload = json.load(
            handle,
            object_pairs_hook=reject_duplicate_keys,
        )

    canonical_json(payload)

    return payload


def atomic_write_json(path, payload):

    path = Path(path)

    temporary = path.with_name(
        path.name + ".tmp"
    )

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as handle:

        handle.write(serialized)
        handle.write("\n")
        handle.flush()

        os.fsync(handle.fileno())

    os.replace(temporary, path)


def build_benchmark_schedule(mode):

    if mode == "smoke":

        return build_schedule(
            case_ids=SMOKE_CASE_IDS,
            repetitions=1,
        )

    if mode == "formal":

        return build_schedule()

    raise ValueError("Unknown benchmark mode")


def validate_candidate_configurations(
    configurations,
):

    if set(configurations) != set(CANDIDATE_IDS):

        raise ValueError(
            "Candidate configuration mismatch"
        )

    for identifier, expected in EXPECTED_PROMPTS.items():

        configuration = configurations[identifier]

        if configuration["identifier"] != identifier:

            raise ValueError(
                "Candidate identifier mismatch"
            )

        if configuration["prompt_sha256"] != expected:

            raise ValueError(
                f"Frozen prompt changed: {identifier}"
            )

        if configuration["minimized_context"] is not False:

            raise ValueError(
                "Unexpected context minimization"
            )


def build_manifest(
    mode,
    schedule,
    configurations,
    preflight,
    environment,
):

    schedule = tuple(schedule)

    expected_schedule = build_benchmark_schedule(
        mode
    )

    if schedule != expected_schedule:

        raise ValueError(
            "Unexpected benchmark schedule"
        )

    validate_candidate_configurations(
        configurations
    )

    if not (
        preflight["context_equivalence"]
        and preflight["evidence_exposure"]
        and not preflight["context_truncation"]
    ):

        raise ValueError("Context preflight failed")

    if mode == "formal":

        repository = environment.get("repository")

        if not isinstance(repository, dict):

            raise ValueError(
                "Invalid repository state"
            )

        dirty = repository.get("dirty")

        if type(dirty) is not bool:

            raise ValueError(
                "Repository cleanliness must be "
                "explicitly established"
            )

        if dirty:

            raise ValueError(
                "Formal benchmark requires a clean repository"
            )

    return {
        "benchmark_version": BENCHMARK_VERSION,
        "created_at": utc_now(),
        "mode": mode,
        "dataset_fingerprint": (
            EXPECTED_DATASET_FINGERPRINT
        ),
        "dataset_split": "development",
        "candidate_configurations": configurations,
        "preflight": preflight,
        "environment": environment,
        "schedule_summary": summarize_schedule(
            schedule
        ),
        "schedule": [
            request.to_dict()
            for request in schedule
        ],
        "warmup_policy": (
            "one warmup per candidate per execution session"
        ),
        "checkpoint_policy": "complete_blocks_only",
        "production_adoption_authorized": False,
    }


def validate_block_payload(
    payload,
    expected_requests,
    manifest,
):

    records = payload["records"]

    if len(records) != 3:

        raise ValueError(
            "Incomplete checkpoint block"
        )

    expected = [
        request.to_dict()
        for request in expected_requests
    ]

    if [
        record["request"]
        for record in records
    ] != expected:

        raise ValueError(
            "Checkpoint request mismatch"
        )

    for record in records:

        request = record["request"]

        candidate = request["candidate"]

        if record["candidate_configuration"] != (
            manifest["candidate_configurations"][candidate]
        ):

            raise ValueError(
                "Checkpoint candidate mismatch"
            )

        if record["status"] not in (
            "success",
            "failed",
            "empty_response",
        ):

            raise ValueError(
                "Invalid execution status"
            )

        expected_context = (
            manifest["preflight"]
            ["context_fingerprints"]
            [request["case_id"]]
        )

        context = record["context_sha256"]

        if context is not None and context != expected_context:

            raise ValueError(
                "Checkpoint context mismatch"
            )

        if record["status"] == "success":

            if (
                context != expected_context
                or not isinstance(record["response"], str)
                or not record["response"].strip()
                or record["error_code"] is not None
                or not isinstance(
                    record["inference_metrics"],
                    dict,
                )
            ):

                raise ValueError(
                    "Invalid successful execution"
                )

        reconstruct_observation(record)

    fingerprints = {
        record["context_sha256"]
        for record in records
    }

    equivalent = (
        None not in fingerprints
        and len(fingerprints) == 1
    )

    successful = all(
        record["status"] == "success"
        for record in records
    )

    expected_validation = {
        "block_id": expected[0]["block_id"],
        "observations": 3,
        "context_equivalent": equivalent,
        "all_successful": successful,
        "comparable": equivalent and successful,
        "production_adoption_authorized": False,
    }

    if payload["validation"] != expected_validation:

        raise ValueError(
            "Checkpoint validation mismatch"
        )

    return payload


class CheckpointStore:

    def __init__(
        self,
        directory,
        manifest,
        *,
        resume=False,
    ):

        self.directory = Path(directory)

        self.manifest_path = (
            self.directory / "manifest.json"
        )

        self.blocks_directory = (
            self.directory / "blocks"
        )

        if resume:

            stored = read_json(
                self.manifest_path
            )

            # Creation time is historical metadata,
            # not a reproducibility setting.

            current = dict(manifest)

            current["created_at"] = stored[
                "created_at"
            ]

            if current != stored:

                raise ValueError(
                    "Resume manifest mismatch"
                )

            self.manifest = stored

            if not self.blocks_directory.is_dir():

                raise ValueError(
                    "Missing checkpoint directory"
                )

        else:

            self.directory.mkdir(
                parents=True,
                exist_ok=False,
            )

            self.blocks_directory.mkdir()

            self.manifest = manifest

            atomic_write_json(
                self.manifest_path,
                self.manifest,
            )

        self.manifest_sha256 = fingerprint(
            self.manifest
        )

    def block_path(self, block_id):

        return (
            self.blocks_directory
            / f"{block_id}.json"
        )

    def load_block(self, requests):

        requests = tuple(requests)

        path = self.block_path(
            requests[0].block_id
        )

        if not path.exists():

            return None

        envelope = read_json(path)

        if envelope["manifest_sha256"] != (
            self.manifest_sha256
        ):

            raise ValueError(
                "Checkpoint manifest mismatch"
            )

        payload = envelope["payload"]

        if envelope["payload_sha256"] != (
            fingerprint(payload)
        ):

            raise ValueError(
                "Checkpoint checksum mismatch"
            )

        return validate_block_payload(
            payload,
            requests,
            self.manifest,
        )

    def save_block(
        self,
        requests,
        payload,
    ):

        requests = tuple(requests)

        validate_block_payload(
            payload,
            requests,
            self.manifest,
        )

        path = self.block_path(
            requests[0].block_id
        )

        if path.exists():

            raise FileExistsError(
                "Checkpoint already exists"
            )

        envelope = {
            "manifest_sha256": (
                self.manifest_sha256
            ),
            "payload_sha256": fingerprint(payload),
            "payload": payload,
        }

        atomic_write_json(path, envelope)

    def validate_inventory(self, schedule):

        allowed = {
            f"{request.block_id}.json"
            for request in schedule
        }

        actual = {
            path.name
            for path in self.blocks_directory.glob(
                "*.json"
            )
        }

        if actual - allowed:

            raise ValueError(
                "Unexpected checkpoint files"
            )


def run_benchmark(
    executor,
    schedule,
    store,
    identity_check,
    progress=None,
):

    schedule = tuple(schedule)

    expected = build_benchmark_schedule(
        store.manifest["mode"]
    )

    if schedule != expected:

        raise ValueError(
            "Execution schedule mismatch"
        )

    store.validate_inventory(schedule)

    groups = [
        schedule[index:index + 3]
        for index in range(
            0,
            len(schedule),
            3,
        )
    ]

    # Validate all existing checkpoints before
    # performing additional inference.

    existing = [
        store.load_block(requests)
        for requests in groups
    ]

    missing_seen = False

    for block in existing:

        if block is None:

            missing_seen = True

        elif missing_seen:

            raise ValueError(
                "Checkpoint sequence contains a gap"
            )

    checks = identity_check()

    if not checks or not all(checks.values()):

        raise RuntimeError(
            "Initial identity verification failed"
        )

    warmups = []

    if any(block is None for block in existing):

        for candidate in CANDIDATE_IDS:

            warmups.append(
                executor.warmup(candidate)
            )

    session_path = (
        store.directory
        / (
            "session_"
            + datetime.now(timezone.utc).strftime(
                "%Y%m%d_%H%M%S_%f"
            )
            + ".json"
        )
    )

    atomic_write_json(
        session_path,
        {
            "started_at": utc_now(),
            "warmups": warmups,
            "previously_completed_blocks": sum(
                block is not None
                for block in existing
            ),
            "identity_checks": checks,
        },
    )

    completed = []

    for index, requests in enumerate(groups):

        block = existing[index]

        resumed = block is not None

        if block is None:

            checks = identity_check()

            if not checks or not all(checks.values()):

                raise RuntimeError(
                    "Identity changed before block"
                )

            results = [
                executor.execute(request)
                for request in requests
            ]

            validation = validate_execution_block(
                results
            )

            checks = identity_check()

            if not checks or not all(checks.values()):

                raise RuntimeError(
                    "Identity changed during block"
                )

            block = {
                "validation": validation,
                "records": [
                    result.to_dict()
                    for result in results
                ],
            }

            store.save_block(
                requests,
                block,
            )

        completed.append(block)

        if progress is not None:

            progress(
                index + 1,
                len(groups),
                block,
                resumed,
            )

    checks = identity_check()

    report = build_report(
        store.manifest,
        completed,
        checks,
    )

    report["completed_at"] = utc_now()

    atomic_write_json(
        store.directory / "report.json",
        report,
    )

    return report
