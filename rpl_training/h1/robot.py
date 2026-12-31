"""Unitree H1 training profile in FGN's 19-motor order.

All joint vectors use radians, rad/s or Nm as appropriate. MuJoCo is loaded
only when building or resetting a simulator, so the profile also works on
its own for PyTorch policies.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import numpy as np

from rpl_training.paths import DATA_DIR

if TYPE_CHECKING:
    import mujoco

_ROOT = DATA_DIR / "robots" / "h1"
XML_PATH = _ROOT / "mjcf" / "h1_training.xml"
_TRAINING = ET.parse(XML_PATH).getroot()

SIM_DT = 0.005
DECIMATION = 4
CONTROL_DT = SIM_DT * DECIMATION
JOINT_NAMES = tuple(m.attrib["joint"] for m in _TRAINING.findall("actuator/motor"))
# Only the two legs and waist receive policy actions.
UPPER_NAMES = tuple(n for n in JOINT_NAMES if "shoulder" in n or "elbow" in n)
LOWER_NAMES = tuple(n for n in JOINT_NAMES if n not in UPPER_NAMES)
MASS = sum(float(body.attrib["mass"]) for body in _TRAINING.iter("inertial"))


def joint_indices(source_names: Sequence[str], target_names: Sequence[str] = JOINT_NAMES) -> np.ndarray:
    """Return indices for selecting target joints from a named array's last axis."""
    lookup = {name: i for i, name in enumerate(source_names)}
    if len(lookup) != len(source_names) or len(set(target_names)) != len(target_names):
        raise ValueError("Duplicate joint names would make the mapping ambiguous")
    missing = set(target_names).difference(lookup)
    if missing:
        raise ValueError(f"Missing joint names: {sorted(missing)}")
    return np.array([lookup[name] for name in target_names], dtype=np.intp)


def _joint_parameters():
    nominal = ET.parse(_ROOT / "mjcf" / "h1.xml")
    names = [j.attrib["name"] for j in nominal.findall("worldbody//joint")]
    home = np.fromstring(nominal.find("keyframe/key[@name='home']").attrib["qpos"], sep=" ")
    limits = {
        j.attrib["name"]: j.find("limit").attrib
        for j in ET.parse(_ROOT / "urdf" / "h1.urdf").findall("joint[@type='revolute']")
    }
    position = ET.parse(_ROOT / "mjcf" / "h1_position.xml")
    kp = {p.attrib["joint"]: p.attrib["kp"] for p in position.findall("actuator/position")}
    if (
        len(JOINT_NAMES) != 19
        or len(names) != 19
        or home.size != 26
        or set(JOINT_NAMES) != set(limits)
        or set(JOINT_NAMES) != set(kp)
    ):
        raise ValueError("H1 MJCFs and URDF must describe the same 19 joints")

    # FGN's simulated derivative gains, separate from the MJCF's passive damping.
    kd = {
        "hip_yaw": 5,
        "hip_roll": 10,
        "hip_pitch": 10,
        "knee": 10,
        "ankle": 2.5,
        "torso": 5,
        "shoulder_pitch": 3,
        "shoulder_roll": 1.5,
        "shoulder_yaw": 1,
        "elbow": 1,
    }
    kinds = [n.replace("left_", "").replace("right_", "").replace("_joint", "") for n in JOINT_NAMES]

    def column(key):
        return np.array([limits[n][key] for n in JOINT_NAMES], dtype=np.float32)

    return (
        float(home[2]),
        home[7:][joint_indices(names)].astype(np.float32),
        np.array([kp[n] for n in JOINT_NAMES], dtype=np.float32),
        np.array([kd[kind] for kind in kinds], dtype=np.float32),
        column("lower"),
        column("upper"),
        column("effort"),
        column("velocity"),
    )


BASE_HEIGHT, DEFAULT_Q, KP, KD, Q_MIN, Q_MAX, EFFORT, VELOCITY = _joint_parameters()
LOWER_IDX = joint_indices(JOINT_NAMES, LOWER_NAMES)
ARM_IDX = joint_indices(JOINT_NAMES, UPPER_NAMES)
# Median of H1 stairs reference_in_obstacle frames, pooling both arms
# after mirroring roll and yaw. Stored here so training needs no motion files.
_LEFT_ARM = {"shoulder_pitch": 0.112320, "shoulder_roll": 0.128902, "shoulder_yaw": -0.026077, "elbow": 1.020557}
for _side in ("left", "right"):
    for _axis, _angle in _LEFT_ARM.items():
        _sign = -1 if _side == "right" and _axis in ("shoulder_roll", "shoulder_yaw") else 1
        DEFAULT_Q[JOINT_NAMES.index(f"{_side}_{_axis}_joint")] = _sign * _angle
if not np.all((DEFAULT_Q >= Q_MIN) & (DEFAULT_Q <= Q_MAX)):
    raise ValueError("H1 default position outside URDF joint limits")

ACTION_SCALE = np.full(len(LOWER_NAMES), 0.25, dtype=np.float32)
ACTION_CLIP = 100.0


def motor_targets(action: np.ndarray) -> np.ndarray:
    """Map 11 policy outputs to 19 motor targets. Arm targets always stay at home."""
    if action.shape != (len(LOWER_NAMES),):
        raise ValueError("Expected 11 actions for the H1 legs and waist")
    target = DEFAULT_Q.copy()
    target[LOWER_IDX] += ACTION_SCALE * np.clip(action, -ACTION_CLIP, ACTION_CLIP)
    return target


# Local coordinates in each ankle frame. The two midfoot capsules sit 11 mm
# above the support plane, so only the heel and toe touch a flat floor.
SOLE_POINTS = np.array(
    [
        (0.20, 0, -0.07),
        (-0.10, 0, -0.07),
        (0.195, 0.015, -0.07),
        (0.195, -0.015, -0.07),
        (-0.095, 0.015, -0.07),
        (-0.095, -0.015, -0.07),
        (0.05, 0.015, -0.07),
        (0.05, -0.015, -0.07),
        (0.05, 0, -0.07),
    ],
    dtype=np.float32,
)


def _sole_rails():
    rails = []
    for i in (1, 2, 5, 6):
        geom = _TRAINING.find(f".//geom[@name='left_foot{i}_collision']")
        endpoints = np.fromstring(geom.attrib["fromto"], sep=" ").reshape(2, 3)
        endpoints[:, 2] -= float(geom.attrib["size"])
        rails.append(endpoints)
    return np.array(rails, dtype=np.float32)


SOLE_RAILS = _sole_rails()
CAMERA_NAME = "head_depth"
CAMERA_WIDTH, CAMERA_HEIGHT = 72, 42
CAMERA_FOVY = 58.0
CAMERA_HZ = 10
_IMAGER = _TRAINING.find(".//body[@name='torso_link']/site[@name='d435_left_imager_link']")
CAMERA_POS = np.fromstring(_IMAGER.attrib["pos"], sep=" ")
# Rotate about optical X by pi to convert +Z forward, +Y down to MuJoCo's
# -Z forward, +Y up. Both the site and camera use wxyz.
_w, _x, _y, _z = np.fromstring(_IMAGER.attrib["quat"], sep=" ")
CAMERA_QUAT = np.array([-_x, _w, _z, -_y])


def model_xml(*, floor: bool = False, visuals: bool = True) -> ET.Element:
    """Return a fresh, editable MJCF tree for adding fixed terrain and obstacles."""
    root = deepcopy(_TRAINING)
    root.find("compiler").set("meshdir", str(_ROOT / "meshes"))
    ET.SubElement(root, "option", timestep=str(SIM_DT))
    # Exclude robot-robot pairs while retaining contacts with world bit 1.
    root.find(".//default[@class='collision']/geom").attrib.update(contype="2", conaffinity="1")
    if not visuals:
        asset = root.find("asset")
        for mesh in asset.findall("mesh"):
            asset.remove(mesh)
        for body in root.iter("body"):
            for geom in body.findall("geom[@class='visual']"):
                body.remove(geom)
    world = root.find("worldbody")
    ET.SubElement(
        world.find(".//body[@name='torso_link']"),
        "camera",
        name=CAMERA_NAME,
        pos=" ".join(map(str, CAMERA_POS)),
        quat=" ".join(map(str, CAMERA_QUAT)),
        fovy=str(CAMERA_FOVY),
        resolution=f"{CAMERA_WIDTH} {CAMERA_HEIGHT}",
    )
    if floor:
        ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.1")
    return root


def validate_model(model: mujoco.MjModel) -> None:
    """Guard direct qpos[7:], qvel[6:] and ctrl[:] access in the simulator."""
    import mujoco

    if (model.nq, model.nv, model.nu, model.njnt) != (26, 25, 19, 20):
        raise ValueError("Expected a floating H1 with 19 motors and fixed terrain")
    if (
        model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE
        or tuple(model.joint(i).name for i in range(1, 20)) != JOINT_NAMES
        or tuple(model.actuator(i).name for i in range(19)) != JOINT_NAMES
        or not np.array_equal(model.actuator_trnid[:, 0], np.arange(1, 20))
    ):
        raise ValueError("H1 joint and actuator order must match JOINT_NAMES")
    if not np.allclose(model.jnt_range[1:], np.column_stack((Q_MIN, Q_MAX))):
        raise ValueError("H1 position ranges disagree with URDF limits")
    if not np.allclose(model.actuator_ctrlrange, np.column_stack((-EFFORT, EFFORT))):
        raise ValueError("H1 motor ranges disagree with URDF effort limits")


def build_model(*, floor: bool = True, visuals: bool = True) -> mujoco.MjModel:
    """Compile the H1 with optional ground plane and visual STL meshes."""
    import mujoco

    xml = ET.tostring(model_xml(floor=floor, visuals=visuals), encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml)
    validate_model(model)
    return model


def reset_home(
    model: mujoco.MjModel, data: mujoco.MjData, *, x: float = 0.0, y: float = 0.0, z: float = BASE_HEIGHT
) -> None:
    """Reset to the flexed-leg stance with both arms in the fixed stair posture."""
    import mujoco

    mujoco.mj_resetData(model, data)
    data.qpos[:7] = (x, y, z, 1, 0, 0, 0)
    data.qpos[7:] = DEFAULT_Q
    mujoco.mj_forward(model, data)
