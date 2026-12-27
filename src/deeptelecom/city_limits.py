"""XY bounds of the cropped Sionna RT 2.2.1 meshes, in metres."""

import numpy as np

# Each value was read from scene.mi_scene.bbox(), after loading the packaged XML.
BOUNDS = {
    "etoile": ([-426.8314208984375, -338.0602722167969], [426.8314208984375, 338.0602722167969]),
    "munich": ([-805.5836791992188, -688.6006469726562], [669.8827514648438, 517.0350952148438]),
    "florence": ([-478.708740234375, -550.0], [521.291259765625, 550.0]),
}


# Active RadioMaterial names from the 2.2.1 XML meshes after loading.
MATERIALS = {
    "etoile": frozenset(("concrete", "marble", "metal", "wood")),
    "munich": frozenset(("brick", "concrete", "marble", "metal", "wood")),
    "florence": frozenset(("concrete", "marble", "metal")),
}


def check_crop(city, positions, margin=0.0):
    if city not in BOUNDS:
        return
    low, high = BOUNDS[city]
    xy = np.asarray(positions)[..., :2]
    if np.any(xy - margin < low) or np.any(xy + margin > high):
        raise ValueError("position outside the supported city XY crop")


def match_crop(city, scene):
    box = scene.mi_scene.bbox()
    actual = [np.asarray(box.min)[:2], np.asarray(box.max)[:2]]
    if not np.allclose(actual, BOUNDS[city], rtol=0, atol=0.001):
        raise ValueError("installed city extents differ from Sionna RT 2.2.1")
