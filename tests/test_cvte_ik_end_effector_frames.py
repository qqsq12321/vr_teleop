"""Which body frame the VR wrist pose is mapped onto (the IK end effector).

Every CVTE D3 variant drives the arm flange centre: the frame the vendor
controller reports and accepts for ``track_*_pose``. The gripper grasp centre,
Sharpa hand wrist and Revo3 hand base remain in the scene as rigid child
frames, but are no longer the IK end effector.
"""

import mujoco
import numpy as np
import pytest

from utils.robots.cvte_carm_d3 import CVTECArmD3Spec
from utils.robots.cvte_carm_d3_revo3 import CVTECArmD3Revo3Spec
from utils.robots.cvte_carm_d3_sharpa import CVTECArmD3SharpaSpec

SIDES = ("left", "right")
SPECS = (CVTECArmD3Spec, CVTECArmD3SharpaSpec, CVTECArmD3Revo3Spec)


@pytest.mark.parametrize("side", SIDES)
def test_gripper_ik_tracks_the_flange(side: str) -> None:
    spec = CVTECArmD3Spec()
    assert spec.flange_body_name(side) == f"link8-{side.upper()}"
    assert spec.ee_body_name(side) == spec.flange_body_name(side)
    np.testing.assert_allclose(spec.ee_flange_offset(side), np.zeros(3), atol=1e-12)


@pytest.mark.parametrize("side", SIDES)
def test_sharpa_ik_tracks_the_flange(side: str) -> None:
    spec = CVTECArmD3SharpaSpec()
    assert spec.flange_body_name(side) == f"{side}_arm_flange_link"
    assert spec.ee_body_name(side) == spec.flange_body_name(side)
    np.testing.assert_allclose(spec.ee_flange_offset(side), np.zeros(3), atol=1e-12)


@pytest.mark.parametrize("side", SIDES)
def test_revo3_ik_tracks_the_flange(side: str) -> None:
    spec = CVTECArmD3Revo3Spec()
    assert spec.flange_body_name(side) == f"{side}_arm_flange_link"
    assert spec.ee_body_name(side) == spec.flange_body_name(side)
    np.testing.assert_allclose(spec.ee_flange_offset(side), np.zeros(3), atol=1e-12)


@pytest.mark.parametrize("spec_factory", SPECS)
def test_ik_frame_exists_and_matches_the_flange_in_the_scene(spec_factory) -> None:
    spec = spec_factory()
    model = mujoco.MjModel.from_xml_path(str(spec.scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)

    for side in SIDES:
        ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.ee_body_name(side))
        flange_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.flange_body_name(side))
        assert ee_id != -1 and flange_id == ee_id
        local = data.xmat[flange_id].reshape(3, 3).T @ (data.xpos[ee_id] - data.xpos[flange_id])
        np.testing.assert_allclose(spec.ee_flange_offset(side), local, atol=1e-9)
