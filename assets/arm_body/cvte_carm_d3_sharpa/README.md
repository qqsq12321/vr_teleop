# CVTE CARM D3 + Sharpa Wave assets

This directory holds the CVTE "CARM D3" dual-arm body with a Sharpa Wave hand
on each flange, used by `scene_cvte_carm_d3_sharpa.xml`. Geometry and mass
properties come from the reference assembly study `D3_Sharpa_B_Down`
(D3-SB-01, adapter Rev A / assembly A.1). That study is a fit and interference
review, not a production drawing and not validated on hardware.

## Fixed wrench-to-hand chain

Per side, all along the local +Z, in mm:

```
arm flange  ->  3.19  ->  d3 tool plate
            ->  rotate 180 deg about Z
            ->  14    ->  adapter (one part shared by both wrists)
            ->  0.5   ->  Sharpa B flange
            ->  29    ->  hand wrist
            ->         hand palm (hand_C_MC)
```

With both arms at the elbows-90 home pose this puts the fingertips forward
(+X), the palms down and the thumbs inboard. The 3.19 mm tool-plate seating
offset is inferred from the vendor meshes (the vendor model has no quick
release male insert); it is a model offset, not a measured TCP.

## Source and generated files

- `source/urdf/D3_Sharpa_B.urdf`: the reference combined URDF, with two edits
  only:
  - mesh paths rewritten to this project's layout;
  - the D3 base, arm and tool-side meshes reference the vendor files already in
    `assets/arm_body/cvte_carm_d3/meshes/` (`base_link.STL`, `link1..7-{LEFT,RIGHT}.STL`).
    The reference copies were verified geometrically identical (max vertex
    deviation 1e-8 m) to the vendor meshes, so only one copy is kept.
  Link topology, joint frames, limits, inertials and the 180 deg adapter clock
  are untouched.
- `meshes/`: the 46 meshes the reference adds: Sharpa hand set, adapter, tool
  plate, B flange, wrist, and the screw/pin clearance envelopes (visual only,
  no mass or collision). The 30 arm/base meshes were not copied.
- `licenses/`: Sharpa attribution and the Apache-2.0 license carried over from
  the reference package.

## Collision and actuators

The URDF keeps the reference `<collision>` elements, but
`tools/build_cvte_carm_d3_sharpa_scene.py` strips them: this project's CVTE
scenes run with all robot collisions disabled, and every link carries an
explicit `<inertial>`, so dropping the simplified collision hulls changes no
mass or inertia. The scene ships visuals only plus a 22-joint position
actuator per hand.

## Rebuild and checks

```bash
python tools/build_cvte_carm_d3_sharpa_scene.py           # rewrite the scene
python tools/build_cvte_carm_d3_sharpa_scene.py --check   # validate the checked-in one
```

`--check` verifies the chain offsets above, the 180 deg adapter clock, the
reference study's own forward kinematics at elbows 90 (0.000 mm here), the
10 deg index-MCP flexion displacement (-18.15 mm) and the tool-side mass per
arm (1.4486 / 1.4466 kg).

## License

Sharpa Group (c) 2025, Apache-2.0; see `licenses/`. The CVTE arm meshes are the
vendor files already used by `scene_cvte_carm_d3.xml`.
