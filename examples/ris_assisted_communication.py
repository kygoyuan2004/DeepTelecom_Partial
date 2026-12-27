"""03 · 反射面辅助链路。固定 3.5 GHz 几何，比较 16 × 16 单元的关断、随机、量化和连续相位聚焦。采用标量无源孔径与一次级联近似。"""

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


bundle = run("ris")
data = bundle.data
panel = bundle.config.ris
print("Panel shape", data["phase_rad"].shape)


phase = np.exp(1j * data["phase_rad"].ravel())
fields = data["h_br"] * data["h_ru"] * panel.amplitude * phase
np.testing.assert_allclose(data["direct"] + fields.sum(-1), data["cfr"], atol=1e-14)
centre = np.argmin(abs(data["offsets_hz"]))
power = data["strategy_dbm"][:, centre]
labels = ("off", "random", "1-bit", "2-bit", "focus", "configured")
for label, value in zip(labels, power, strict=True):
    print(f"{label:10s} {value:.4f} dBm")
assert power[4] > power[3] > power[2] > power[0]
assert data["coverage_dbm"].shape == (2, 21)
print(f"Centre improvement  {power[4] - power[0]:.4f} dB")
