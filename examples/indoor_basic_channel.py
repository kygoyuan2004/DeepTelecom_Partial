"""01 · 室内多径与遮挡。用 3.5 GHz 各向同性链路检验绝对时延和功率增益。需要安装 RT 2.2.1。合成室内平面用于检查传播机制，不能代替实测校准。"""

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


direct = run("indoor").data
blocked = run("blocked").data
reflected = run("reflector").data


assert direct["valid"].sum() == 1
delay_ns = direct["tau_s"][direct["valid"]].item() * 1e9
gain_db = direct["path_gain_db"].item()
assert abs(delay_ns - 33.3564) < 0.01 and abs(gain_db + 63.3291) < 0.01
assert not blocked["valid"].any()
assert not np.any(blocked["cfr"])
assert reflected["valid"].sum() == 2
print(f"Direct  {delay_ns:.5f} ns, {gain_db:.5f} dB")
print("Reflected case delays (ns)", np.sort(reflected["tau_s"][reflected["valid"]]) * 1e9)
for key in ("cir", "cfr", "pdp", "power_dbm"):
    print(key, reflected[key].shape)
