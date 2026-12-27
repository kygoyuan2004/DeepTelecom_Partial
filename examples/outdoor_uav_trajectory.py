"""02 · 四旋翼的同步双站观测。28 GHz、25 mm/h 降雨和 10 m/s 直线运动。两个站分别收发单站回波，共享同一条轨迹。模型采用直达路径和运动点散射体。"""

from pathlib import Path
from uuid import uuid4

import numpy as np

import deeptelecom as dt

root = Path.cwd()
if root.name in ("examples", "notebooks"):
    root = root.parent
out = root / "outputs" / ("example-" + uuid4().hex)
print("Result folder", out.name)


def run(name: str) -> dt.DatasetBundle:
    config = dt.load_config(root / "configs" / (name + ".yaml"))
    dt.validate(config)
    result = dt.generate(config)
    folder = out / name
    result.export(folder)
    check = dt.verify(folder)
    assert check["integrity"] == "PASS"
    print(name, check["run_id"], check["integrity"])
    return dt.load(folder)


bundle = run("uav")
data = bundle.data
print("Shared positions (m)", data["trajectory_m"][[0, -1]])


assert data["echo"].shape == (2, 2048)
assert data["stft"].shape == (2, 512, 167)
np.testing.assert_allclose(np.diff(data["time_s"]), 1 / 20000)
recomputed = (data["one_way"] ** 2 * data["scatterer_weight"]).sum(-1)
np.testing.assert_allclose(recomputed, data["echo"], atol=1e-24, rtol=1e-10)
print("Window (ms)", 1000 * data["time_s"].size / bundle.config.radio.sample_rate_hz)
print("Doppler spacing (Hz)", np.diff(data["stft_frequency_hz"])[0])
print("First body Doppler (Hz)", data["doppler_hz"][:, 0, 0])
