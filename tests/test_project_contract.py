"""Release-level checks that do not require optional RT dependencies."""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WHEEL = ROOT / "deeptelecom-0.3.0-py3-none-any.whl"


def test_signal_channel_example_matches_schema_required_fields() -> None:
    example = json.loads(
        (ROOT / "examples/signal_channel_demo/signal-channel-v0.example.json").read_text()
    )
    schema = json.loads((ROOT / "schemas/signal-channel-v0.schema.json").read_text())
    assert set(schema["required"]) <= set(example)


def test_wheel_record_hashes_match_payloads() -> None:
    with zipfile.ZipFile(WHEEL) as archive:
        rows = csv.reader(
            archive.read("deeptelecom-0.3.0.dist-info/RECORD").decode().splitlines()
        )
        for filename, digest, size in rows:
            if not digest:
                continue
            payload = archive.read(filename)
            algorithm, encoded = digest.split("=", 1)
            actual = base64.urlsafe_b64encode(
                hashlib.new(algorithm, payload).digest()
            ).rstrip(b"=").decode()
            assert actual == encoded, filename
            assert len(payload) == int(size), filename


def test_wheel_contains_managed_worker_and_metadata() -> None:
    with zipfile.ZipFile(WHEEL) as archive:
        names = set(archive.namelist())
    assert "deeptelecom/managed_worker.py" in names
    assert "deeptelecom/managed_audit.py" in names
    assert "deeptelecom-0.3.0.dist-info/METADATA" in names
