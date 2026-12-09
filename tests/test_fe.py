# This file is part of biomesh licensed under the MIT License.
#
# See the LICENSE file in the top-level for license information.
#
# SPDX-License-Identifier: MIT
"""Tests for small finite element ulitities."""

import pathlib

import meshio
import numpy as np
import pytest

import biomesh


@pytest.mark.parametrize("shape", ["tetra", "tetra10"])
def test_node_ordering_tet(shape):
    """Test node ordering for tetrahedral elements."""
    mesh_tet = meshio.Mesh(
        points=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        cells=[("tetra", [[0, 1, 2, 3]])],
    )

    if shape == "tetra10":
        mesh_tet = biomesh.lin_to_quad(mesh_tet)

    ref_points = mesh_tet.points[mesh_tet.cells_dict[shape]].reshape((-1, 3))

    np.testing.assert_allclose(ref_points, biomesh.fe.ref_coords(shape))


@pytest.mark.parametrize("shape", ["hexahedron", "hexahedron27"])
def test_node_ordering_hex(shape):
    """Test node ordering for hexahedral elements."""
    mesh_hex = meshio.Mesh(
        points=[
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        cells=[("hexahedron", [[0, 1, 2, 3, 4, 5, 6, 7]])],
    )

    if shape == "hexahedron27":
        mesh_hex = biomesh.lin_to_quad(mesh_hex)

    ref_points = mesh_hex.points[mesh_hex.cells_dict[shape]].reshape((-1, 3))

    np.testing.assert_allclose(ref_points, biomesh.fe.ref_coords(shape))


@pytest.mark.parametrize("shape", ["hex", "hex27", "tet", "tet10"])
def test_grad(shape):
    """Test computing the gradient of a scalar field."""
    _my_script_dir = pathlib.Path(__file__).parent

    mesh = meshio.read(_my_script_dir / "data" / f"test_strip_{shape}.vtu")

    phi = mesh.points[:, 0]

    grad = biomesh.fe.grad(mesh, phi)

    assert grad.shape == (mesh.points.shape[0], 3)

    assert grad[:, 0] == pytest.approx(1.0)
    assert grad[:, 1] == pytest.approx(0.0)
    assert grad[:, 2] == pytest.approx(0.0)


@pytest.mark.parametrize("shape", ["tetra", "tetra10", "hexahedron", "hexahedron27"])
def test_shape_functions(shape):
    """Test that each shape function is 1 at its own node and 0 at the
    others."""
    coords = biomesh.fe.ref_coords(shape)

    for i, xi in enumerate(coords):
        np.testing.assert_allclose(
            biomesh.fe.shape_functions(shape, xi), np.eye(len(coords))[i], atol=1e-12
        )


@pytest.mark.parametrize("shape", ["hex", "hex27", "tet", "tet10"])
def test_value_and_grad_at_centroids(shape):
    """Test evaluating a linear field and its gradient at the cell
    centroids."""
    _my_script_dir = pathlib.Path(__file__).parent

    mesh = meshio.read(_my_script_dir / "data" / f"test_strip_{shape}.vtu")

    slope = np.array([2.0, -3.0, 1.0])
    values, grads = biomesh.fe.value_and_grad_at_centroids(mesh, mesh.points @ slope)

    centroids = np.concatenate([mesh.points[c.data].mean(axis=1) for c in mesh.cells])
    np.testing.assert_allclose(values, centroids @ slope)
    np.testing.assert_allclose(grads, np.tile(slope, (len(centroids), 1)))


@pytest.mark.parametrize("shape", ["tetra10", "hexahedron27"])
def test_value_and_grad_at_centroids_quadratic(shape):
    """Test that a quadratic field is evaluated exactly in a quadratic cell."""
    if shape == "tetra10":
        lin_mesh = meshio.Mesh(
            points=[[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 3]],
            cells=[("tetra", [[0, 1, 2, 3]])],
        )
    else:
        lin_mesh = meshio.Mesh(
            points=[
                [0, 0, 0],
                [2, 0, 0],
                [2, 1, 0],
                [0, 1, 0],
                [0, 0, 3],
                [2, 0, 3],
                [2, 1, 3],
                [0, 1, 3],
            ],
            cells=[("hexahedron", [[0, 1, 2, 3, 4, 5, 6, 7]])],
        )
    mesh = biomesh.lin_to_quad(lin_mesh)
    x, y, z = mesh.points.T

    values, grads = biomesh.fe.value_and_grad_at_centroids(mesh, x**2 + y * z)

    xc, yc, zc = lin_mesh.points.mean(axis=0)
    np.testing.assert_allclose(values, [xc**2 + yc * zc])
    np.testing.assert_allclose(grads, [[2 * xc, zc, yc]])
