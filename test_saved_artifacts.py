from __future__ import annotations

import json
from pathlib import Path

from energy_market.reporting import file_sha256, source_tree_sha256

ROOT = Path(__file__).resolve().parents[1]


def test_committed_evidence_matches_source_and_input() -> None:
    manifest_path = ROOT / "outputs" / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["source_tree_sha256"] == source_tree_sha256(ROOT)
    input_path = ROOT / manifest["input"]["path"]
    assert manifest["input"]["sha256"] == file_sha256(input_path)


def test_committed_artifact_hashes_are_valid() -> None:
    manifest = json.loads((ROOT / "outputs" / "run_manifest.json").read_text(encoding="utf-8"))
    for name, metadata in manifest["artifacts"].items():
        path = ROOT / "outputs" / name
        assert path.stat().st_size == metadata["bytes"]
        assert file_sha256(path) == metadata["sha256"]
