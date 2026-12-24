"""Which body frame the VR wrist pose is mapped onto (the IK end effector).

Every robot hands :class:`TeleopArmController` one body: the IK drives that
body's origin/orientation to the hand. On the CVTE D3 robot that frame is the
gripper's grasp centre (between the jaws) or, with the Sharpa Wave hands, the
hand's own wrist -- never the bare flange, so a VR wrist twist pivots where the
tool actually works instead of sweeping the end effector around the mounting
face.
"""

import mujoco
import numpy as np
import pytest

from utils.robots.cvte_carm_d3 import GRIPPER_TCP_OFFSET, CVTECArmD3Spec
from utils.robots.cvte_carm_d3_sharpa import CVTECArmD3SharpaSpec

SIDES = ("left", "right")


@pytest.fixture(scope="module")
def home_models() -> dict:
    models = {}
    for key, spec in (("gripper", CVTECArmD3Spec()), ("sharpa", CVTECArmD3SharpaSpec())):
        model = mujoco.MjModel.from_xml_path(str(spec.scene_path))
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        mujoco.mj_forward(model, data)
        models[key] = (model, data)
    return models


def _parent_chain(model: mujoco.MjModel, body_id: int) -> list[str]:
    chain = []
    while body_id > 0:
        chain.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id))
        body_id = model.body_parentid[body_id]
    return chain


@pytest.mark.parametrize("side", SIDES)
def test_gripper_tracks_the_grasp_centre(side: str) -> None:
    spec = CVTECArmD3Spec()
    assert spec.ee_body_name(side) == f"gripper_tcp-{side.upper()}"
    assert spec.flange_body_name(side) == f"link8-{side.upper()}"
    assert spec.ee_body_name(side) != spec.flange_body_name(side)


@pytest.mark.parametrize("side", SIDES)
def test_sharpa_hand_tracks_its_wrist(side: str) -> None:
    spec = CVTECArmD3SharpaSpec()
    assert spec.ee_body_name(side) == f"{side}_hand_wrist"
    assert spec.flange_body_name(side) == f"{side}_arm_flange_link"
    assert spec.ee_body_name(side) != spec.flange_body_name(side)


@pytest.mark.parametrize(
    "spec_factory,flange_name,min_offset",
    [
        # Sharpa's wrist sits 17.7 mm ahead of the flange through the adapter chain.
        (CVTECArmD3SharpaSpec, lambda side: f"{side}_arm_flange_link", 0.017),
        # The gripper's grasp centre is 127 mm ahead of the flange.
        (CVTECArmD3Spec, lambda side: f"link8-{side.upper()}", 0.12),
    ],
)
def test_ik_frame_is_a_rigid_child_ahead_of_the_flange(
    home_models, spec_factory, flange_name, min_offset
) -> None:
    spec = spec_factory()
    key = "gripper" if isinstance(spec, CVTECArmD3Spec) else "sharpa"
    model, data = home_models[key]

    for side in SIDES:
        ee_name = spec.ee_body_name(side)
        ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ee_name)
        assert ee_id != -1, f"missing body {ee_name}"
        flange_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, flange_name(side))
        assert flange_id != -1, f"missing body {flange_name(side)}"

        # Welded downstream of the flange: no joints in between, so the frame
        # rides the tool rigidly.
        assert flange_name(side) in _parent_chain(model, ee_id)[1:]
        assert model.body_jntnum[ee_id] == 0

        distance = float(np.linalg.norm(data.xpos[ee_id] - data.xpos[flange_id]))
        assert distance >= min_offset, f"{ee_name} is {distance * 1000:.2f} mm from the flange"
        assert distance < 0.25


@pytest.mark.parametrize("side", SIDES)
def test_flange_offsets_match_the_scene(side: str) -> None:
    # Controller-side pose teleoperation converts the ee target back to the
    # flange with this offset, so it must equal the scene's flange->ee vector.
    assert np.allclose(CVTECArmD3Spec().ee_flange_offset(side), GRIPPER_TCP_OFFSET)
    spec = CVTECArmD3SharpaSpec()
    model = mujoco.MjModel.from_xml_path(str(spec.scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    flange = model.body(spec.flange_body_name(side)).id
    ee = model.body(spec.ee_body_name(side)).id
    local = data.xmat[flange].reshape(3, 3).T @ (data.xpos[ee] - data.xpos[flange])
    np.testing.assert_allclose(spec.ee_flange_offset(side), local, atol=1e-6)
