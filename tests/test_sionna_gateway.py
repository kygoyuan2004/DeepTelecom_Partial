from pathlib import Path
import unittest
from importlib.metadata import PackageNotFoundError, version

from agentic_gateway.sionna_gateway import GatewayLayout, build_command


try:
    version("sionna-rt")
except PackageNotFoundError:
    HAS_SIONNA_RT = False
else:
    HAS_SIONNA_RT = True


class GatewayInterfaceTests(unittest.TestCase):
    @unittest.skipUnless(HAS_SIONNA_RT, "optional sionna-rt dependency is not installed")
    def test_gateway_layout_resolves_checked_in_runtime(self) -> None:
        layout = GatewayLayout.from_file()
        self.assertTrue(layout.runner.is_file())
        self.assertTrue(layout.python_executable.is_file())
        self.assertTrue(layout.scene_source.is_file())

    def test_gateway_command_contains_reproducible_scene_options(self) -> None:
        layout = GatewayLayout(
            workspace_root=Path("/workspace"),
            deeptelecom_root=Path("/workspace/deeptelecom"),
            runner=Path("/workspace/runner.py"),
            python_executable=Path("/workspace/python"),
            scene_source=Path("/workspace/scene.xml"),
        )
        command = build_command(
            layout,
            Path("a.mat"),
            Path("b.mat"),
            Path("out"),
            num_samples=1024,
            pilot_length=128,
            max_depth=2,
            scene_profile="bridge",
        )
        self.assertIn("--waveform-a", command)
        self.assertIn("--waveform-b", command)
        self.assertIn("--scene-source", command)
        self.assertIn("/workspace/scene.xml", command)
        self.assertEqual(command[command.index("--num-samples") + 1], "1024")
        self.assertEqual(command[command.index("--pilot-length") + 1], "128")

    def test_gateway_command_forwards_weather_config(self) -> None:
        layout = GatewayLayout(
            workspace_root=Path("/workspace"),
            deeptelecom_root=Path("/workspace/deeptelecom"),
            runner=Path("/workspace/runner.py"),
            python_executable=Path("/workspace/python"),
            scene_source=Path("/workspace/scene.xml"),
        )
        command = build_command(
            layout, Path("a.mat"), Path("b.mat"), Path("out"),
            weather_config=Path("generator/config/weather-rain25.json"),
        )
        self.assertIn("--weather-config", command)
        self.assertTrue(command[command.index("--weather-config") + 1].endswith(
            "generator/config/weather-rain25.json"))
