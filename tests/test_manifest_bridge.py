import json
import tempfile
import unittest
from pathlib import Path

from agentic_gateway import gateway_state_from_manifest
from agentic_gateway.allocator import TaskRequest, allocate_tasks


class ManifestBridgeTests(unittest.TestCase):
    def test_live_manifest_becomes_auditable_allocator_state(self) -> None:
        manifest = {
            "experiment": "real_sionna_rt_rfgpt_e2e",
            "waveforms": {"independent_mat_files": True},
            "propagation": {"live_sionna_rt": True},
            "scene": {"transmitters": ["bs-001", "bs-002"], "receivers": ["point-001"]},
            "metrics": {"point-001": {"sources": {
                "bs-001": {"evm_rms": 0.01},
                "bs-002": {"evm_rms": 0.05},
            }}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            state, provenance = gateway_state_from_manifest(path)
        self.assertEqual(len(state.base_stations), 2)
        self.assertEqual(len(state.signal_channel_manifest_hash), 64)
        self.assertTrue(provenance["live_sionna_rt"])
        self.assertEqual(provenance["quality_source"]["bs-001"]["point-001"], "evm_rms_proxy_db")
        result = allocate_tasks(state, [TaskRequest(
            task_id="estimate-001", task_type="estimate_channel", receiver_id="point-001",
            required_capabilities=frozenset({"estimate_channel"}), min_sinr_db=20.0,
        )])
        self.assertEqual(result["assignments"][0]["base_station_id"], "bs-001")
        self.assertEqual(result["signal_channel_manifest_hash"], state.signal_channel_manifest_hash)

    def test_replay_manifest_is_rejected_by_default(self) -> None:
        manifest = {
            "experiment": "replay",
            "waveforms": {"independent_mat_files": True},
            "propagation": {"live_sionna_rt": False},
            "scene": {"transmitters": ["bs-001"], "receivers": ["point-001"]},
            "metrics": {"point-001": {"sources": {"bs-001": {"evm_rms": 0.01}}}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "replay.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "live_sionna_rt"):
                gateway_state_from_manifest(path)


if __name__ == "__main__":
    unittest.main()
