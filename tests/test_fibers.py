# This file is part of biomesh licensed under the MIT License.
#
# See the LICENSE file in the top-level for license information.
#
# SPDX-License-Identifier: MIT
"""Tests for the rule-based fiber orientation."""

import pathlib

import meshio
import numpy as np
import pytest

import biomesh


def _helix_angle(fiber, ab, trans):
    """Helix angle (degrees, in [-90, 90)) of the fibers in the wall frame."""
    circ = np.cross(ab, trans)
    alpha = np.degrees(
        np.arctan2(np.sum(fiber * ab, axis=1), np.sum(fiber * circ, axis=1))
    )
    return (alpha + 90.0) % 180.0 - 90.0


def _free_wall_helix(phi, wall, method):
    """Helix angles of ldrb_frames across an idealized free wall at the depths
    phi_epi = phi, for alpha_endo = 60° and alpha_epi = -60°."""
    n = len(phi)
    ab = np.tile([0.0, 1.0, 0.0], (n, 1))
    out = np.tile([0.0, 0.0, 1.0], (n, 1))

    # left free wall: t = 0, -grad(phi_lv) points outwards
    # right free wall: t = 1, grad(phi_rv) points into the right ventricle
    phi_endo, zero = 1.0 - phi, np.zeros(n)
    phi_lv, phi_rv = (phi_endo, zero) if wall == "lv" else (zero, phi_endo)

    frames = biomesh.fibers.ldrb_frames(
        phi, phi_lv, phi_rv, out, -out, -out, ab, 60.0, -60.0, method
    )
    return _helix_angle(frames[:, :, 0], ab, out)


def _free_wall_mesh(shape):
    """Mesh of a flat free wall [0, 3] x [0, 1] x [0, 1] (endocardium at x = 0,
    epicardium at x = 3, apex at y = 0, base at y = 1), from the test data."""
    return meshio.read(
        pathlib.Path(__file__).parent / "data" / f"test_strip_{shape}.vtu"
    )


@pytest.mark.parametrize("wall", ["lv", "rv"])
def test_ldrb_frames_free_wall(wall):
    """Test that the adapted algorithm gives a linear helix angle profile
    across an idealized free wall."""
    phi = np.linspace(0.0, 1.0, 5)

    np.testing.assert_allclose(
        _free_wall_helix(phi, wall, "kovacheva-et-al"), 60.0 - 120.0 * phi, atol=1e-8
    )


@pytest.mark.parametrize("wall", ["lv", "rv"])
def test_ldrb_frames_free_wall_jump(wall):
    """Test that the original algorithm makes the fibers jump by 45° at phi_epi =
    0.75 (for ±60°), where bislerp switches to the other copy of the endocardial
    frame, and that the adapted algorithm is continuous there."""
    # test points just below and above the jump
    phi = np.array([0.75 - 1e-6, 0.75 + 1e-6])

    np.testing.assert_allclose(
        _free_wall_helix(phi, wall, "bayer-et-al"), [-7.5, -52.5], atol=1e-3
    )
    np.testing.assert_allclose(
        _free_wall_helix(phi, wall, "kovacheva-et-al"), [-30.0, -30.0], atol=1e-3
    )


@pytest.mark.parametrize("shape", ["hex", "hex27", "tet", "tet10"])
@pytest.mark.parametrize("location", ["nodes", "elements"])
def test_ldrb_free_wall_mesh(shape, location):
    """Test the fibers on the mesh of a flat free wall."""
    mesh = _free_wall_mesh(shape)
    x, y = mesh.points[:, 0], mesh.points[:, 1]

    frames, fields = biomesh.fibers.ldrb(
        mesh,
        epi=np.flatnonzero(np.isclose(x, 3.0)),
        endo_lv=np.flatnonzero(np.isclose(x, 0.0)),
        endo_rv=np.array([], dtype=int),  # no right ventricle in this mesh
        base=np.flatnonzero(np.isclose(y, 1.0)),
        apex=np.flatnonzero(np.isclose(y, 0.0)),
        location=location,
    )

    np.testing.assert_allclose(fields["phi_epi"], x / 3.0, atol=1e-10)
    np.testing.assert_allclose(fields["phi_ab"], y, atol=1e-10)

    if location == "nodes":
        depth = x / 3.0
    else:
        depth = mesh.points[mesh.cells[0].data].mean(axis=1)[:, 0] / 3.0
    assert frames.shape == (len(depth), 3, 3)

    # linear helix angle profile through the wall
    alpha = _helix_angle(
        frames[:, :, 0], np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    )
    np.testing.assert_allclose(alpha, 60.0 - 120.0 * depth, atol=1e-6)


def test_ldrb_overlapping_node_sets():
    """Test that overlapping node sets are resolved as in KIT-IBT/LDRB_Fibers.

    The endocardia take precedence over the epicardium, the right
    endocardium over the left one and the apex over the base.
    """
    mesh = _free_wall_mesh("tet")
    x, y = mesh.points[:, 0], mesh.points[:, 1]
    endo = np.flatnonzero(np.isclose(x, 0.0))
    shared_rv = endo[:3]
    top = np.flatnonzero(np.isclose(y, 1.0))

    _, fields = biomesh.fibers.ldrb(
        mesh,
        epi=np.concatenate([np.flatnonzero(np.isclose(x, 3.0)), endo]),
        endo_lv=endo,
        endo_rv=shared_rv,
        base=top,
        apex=np.concatenate([np.flatnonzero(np.isclose(y, 0.0)), top[:2]]),
    )

    lv_only = np.setdiff1d(endo, shared_rv)
    np.testing.assert_allclose(fields["phi_lv"][lv_only], 1.0)
    np.testing.assert_allclose(fields["phi_rv"][shared_rv], 1.0)
    np.testing.assert_allclose(fields["phi_epi"][endo], 0.0, atol=1e-12)
    np.testing.assert_allclose(fields["phi_ab"][top[:2]], 0.0)
    np.testing.assert_allclose(fields["phi_ab"][top[2:]], 1.0)
