
"""Persistent controlled retrieval benchmark reports."""

import json
import os

from datetime import datetime, timezone
from pathlib import Path


REPORT_VERSION = "1.0.0"

REPORT_DIRECTORY = Path(
    r"E:\GAIOS-Data\Benchmarks\Retrieval\Controlled"
)


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def serialize_json(value, *, indent=None):

    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        indent=indent,
    )


def write_json_exclusive(path, value):

    path = Path(path)

    serialized = serialize_json(
        value,
        indent=2,
    )

    with path.open(
        "x",
        encoding="utf-8",
        newline="\n",
    ) as handle:

        handle.write(serialized)
        handle.write("\n")
        handle.flush()

        os.fsync(handle.fileno())


class BenchmarkReportStore:

    def __init__(
        self,
        stage,
        mode,
        manifest,
        *,
        report_directory=REPORT_DIRECTORY,
    ):

        if stage not in {
            "B0", "B1", "B2",
            "B3", "B4", "B5",
        }:

            raise ValueError(
                "Unknown report stage"
            )

        if mode not in {"smoke", "full"}:

            raise ValueError(
                "Unknown report mode"
            )

        root = Path(report_directory)

        root.mkdir(
            parents=True,
            exist_ok=True,
        )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        self.directory = root / (
            f"{stage}_{mode}_{timestamp}"
        )

        self.directory.mkdir(
            exist_ok=False
        )

        self.manifest_path = (
            self.directory / "manifest.json"
        )

        self.checkpoint_path = (
            self.directory / "observations.jsonl"
        )

        self.report_path = (
            self.directory / "report.json"
        )

        self.failure_path = (
            self.directory / "failure.json"
        )

        self._count = 0
        self._closed = False

        self.manifest = {
            **manifest,
            "report_version": REPORT_VERSION,
            "created_at": utc_now(),
            "stage": stage,
            "mode": mode,
        }

        write_json_exclusive(
            self.manifest_path,
            self.manifest,
        )

        with self.checkpoint_path.open(
            "x",
            encoding="utf-8",
        ):

            pass

    @property
    def observation_count(self):

        return self._count

    def append(self, observation):

        if self._closed:

            raise RuntimeError(
                "Report store is closed"
            )

        expected_sequence = self._count + 1

        sequence = observation[
            "schedule"
        ]["sequence"]

        if sequence != expected_sequence:

            raise ValueError(
                "Unexpected observation sequence"
            )

        serialized = serialize_json(
            observation
        )

        with self.checkpoint_path.open(
            "a",
            encoding="utf-8",
            newline="\n",
        ) as handle:

            handle.write(serialized)
            handle.write("\n")
            handle.flush()

            os.fsync(handle.fileno())

        self._count += 1

    def read_observations(self):

        with self.checkpoint_path.open(
            "r",
            encoding="utf-8",
        ) as handle:

            return [
                json.loads(line)
                for line in handle
                if line.strip()
            ]

    def finalize(self, report):

        if self._closed:

            raise RuntimeError(
                "Report store is closed"
            )

        observations = report["benchmark"][
            "observations"
        ]

        if len(observations) != self._count:

            raise RuntimeError(
                "Checkpoint observation count mismatch"
            )

        if self.read_observations() != observations:

            raise RuntimeError(
                "Checkpoint contents differ from report"
            )

        if self._count != self.manifest[
            "schedule_count"
        ]:

            raise RuntimeError(
                "Benchmark schedule is incomplete"
            )

        payload = {
            **report,
            "report_version": REPORT_VERSION,
            "completed_at": utc_now(),
            "checkpoint_observations": self._count,
        }

        write_json_exclusive(
            self.report_path,
            payload,
        )

        self._closed = True

        return self.report_path

    def record_failure(self, error_type):

        if self._closed:

            return

        write_json_exclusive(
            self.failure_path,
            {
                "report_version": REPORT_VERSION,
                "failed_at": utc_now(),
                "error_type": error_type,
                "completed_observations": (
                    self._count
                ),
                "expected_observations": (
                    self.manifest["schedule_count"]
                ),
            },
        )

        self._closed = True
