# This file is part of biomesh licensed under the MIT License.
#
# See the LICENSE file in the top-level for license information.
#
# SPDX-License-Identifier: MIT
"""Rule-based fiber orientation for biventricular meshes.

Implements the Laplace-Dirichlet rule-based (LDRB) algorithm of Bayer et al.
(2012, https://doi.org/10.1007/s10439-012-0593-5, algorithm "DefineFibers" in
the supplement) and the adapted variant of Kovacheva et al. (2021,
https://doi.org/10.1186/s12938-021-00900-9), whose reference implementation is
https://github.com/KIT-IBT/LDRB_Fibers (``ldrb_main_adapted.m``).

The original algorithm ("bayer-et-al") blends the endocardial and the epicardial
frame with bislerp. If ``alpha_endo - alpha_epi > 90°`` (e.g. ±60°), the fiber
direction jumps inside the free walls (by 45° at ``phi_epi = 0.75`` for ±60°),
and the helix angle changes quadratically instead of linearly across the wall.
The adapted variant ("kovacheva-et-al") weights with ``sqrt(phi_epi)``, uses a
plain slerp instead of bislerp and turns the endocardial frame on the
right-ventricular side by a fixed rule. It has no jump and a linear helix angle profile.

The sheet angle (beta in Bayer et al.) is zero.
"""

import meshio
import numpy as np
import scipy.spatial as sp

from . import fe, laplace, utils


def axis(grad_ab: np.ndarray, grad_trans: np.ndarray) -> np.ndarray:
    """Local orthonormal frames from an apicobasal and a transmural direction
    (function "axis" in the supplement of Bayer et al. 2012).

    Args:
        grad_ab: Apicobasal directions (n, 3). Must not vanish.
        grad_trans: Transmural directions (n, 3). Where their component
            perpendicular to ``grad_ab`` vanishes, any perpendicular direction
            is used.

    Returns:
        Frames (n, 3, 3) with the columns circumferential, apicobasal and
        transmural direction.
    """
    e_1 = grad_ab / np.linalg.norm(grad_ab, axis=1)[:, None]

    e_2 = grad_trans - np.sum(e_1 * grad_trans, axis=1)[:, None] * e_1
    norm = np.linalg.norm(e_2, axis=1)
    degenerate = norm <= 1e-9 * np.linalg.norm(grad_trans, axis=1)
    if np.any(degenerate):
        helper = np.eye(3)[np.argmin(np.abs(e_1[degenerate]), axis=1)]
        e_1_d = e_1[degenerate]
        e_2[degenerate] = helper - np.sum(e_1_d * helper, axis=1)[:, None] * e_1_d
        norm = np.linalg.norm(e_2, axis=1)
    e_2 = e_2 / norm[:, None]

    e_0 = np.cross(e_1, e_2)
    return np.stack([e_0, e_1, e_2], axis=2)


def orient(frames: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Rotate each frame by the helix angle ``alpha`` (degrees) about its own
    transmural axis (function "orient" in Bayer et al. 2012 with beta = 0).

    Args:
        frames: Frames (n, 3, 3) as returned by :func:`axis`.
        alpha: Helix angles (n,) in degrees.

    Returns:
        The rotated frames (n, 3, 3). The first column is the fiber direction.
    """
    sin_a = np.sin(np.radians(alpha))
    cos_a = np.cos(np.radians(alpha))
    R = np.zeros((len(alpha), 3, 3))
    R[:, 0, 0] = cos_a
    R[:, 0, 1] = -sin_a
    R[:, 1, 0] = sin_a
    R[:, 1, 1] = cos_a
    R[:, 2, 2] = 1.0
    return np.matmul(frames, R)


def slerp(
    Q_A: sp.transform.Rotation, Q_B: sp.transform.Rotation, t: np.ndarray
) -> sp.transform.Rotation:
    """Spherical linear interpolation on the shortest arc between two sets of
    rotations.

    Args:
        Q_A: The first set of rotations.
        Q_B: The second set of rotations.
        t: The interpolation parameters (n,).

    Returns:
        The interpolated rotations.
    """
    return Q_A * sp.transform.Rotation.from_rotvec(
        t[:, None] * (Q_A.inv() * Q_B).as_rotvec()
    )


def align_signs(
    frames: np.ndarray, grad_ab: np.ndarray, grad_trans: np.ndarray
) -> np.ndarray:
    """Fix the signs of the frame axes against a smooth reference frame (in
    place).

    The frames are only defined up to the signs of their axes, so neighbouring
    points can carry ``f`` and ``-f``. Physically, that is the same fiber, but a
    solver that interpolates nodal vectors to the integration points averages
    them to a short or wrong vector. Here, each column is flipped to point along
    the corresponding column of ``axis(grad_ab, grad_trans)``.

    Args:
        frames: Frames (n, 3, 3).
        grad_ab: Apicobasal reference directions (n, 3).
        grad_trans: Transmural reference directions (n, 3), consistently oriented
            over the whole mesh.

    Returns:
        The frames with aligned signs.
    """
    reference = axis(grad_ab, grad_trans)
    for col in range(3):
        flip = np.sum(frames[:, :, col] * reference[:, :, col], axis=1) < 0
        frames[flip, :, col] *= -1
    return frames


def ldrb_frames(
    phi_epi: np.ndarray,
    phi_lv: np.ndarray,
    phi_rv: np.ndarray,
    grad_epi: np.ndarray,
    grad_lv: np.ndarray,
    grad_rv: np.ndarray,
    grad_ab: np.ndarray,
    alpha_endo: float = 60.0,
    alpha_epi: float = -60.0,
    method: str = "kovacheva-et-al",
) -> np.ndarray:
    """Fiber frames from the values and gradients of the Laplace solutions at n
    points.

    Args:
        phi_epi: Transmural field (1 on the epicardium, 0 on the endocardia).
        phi_lv: Field with 1 on the left and 0 on the right endocardium and the epicardium.
        phi_rv: Field with 1 on the right and 0 on the left endocardium and the epicardium.
        grad_epi: Gradient of ``phi_epi`` (n, 3).
        grad_lv: Gradient of ``phi_lv`` (n, 3).
        grad_rv: Gradient of ``phi_rv`` (n, 3).
        grad_ab: Gradient of the apicobasal field (n, 3). Must not vanish.
        alpha_endo: Helix angle at the endocardium in degrees.
        alpha_epi: Helix angle at the epicardium in degrees.
        method: "kovacheva-et-al" (adapted algorithm, default) or
            "bayer-et-al" (original).

    Returns:
        Frames (n, 3, 3). Columns: fiber, sheet-normal (in the wall) and sheet
        (transmural, assuming transmural sheets as in LeGrice et al. 1995).
    """

    sum_lv_rv = phi_lv + phi_rv
    # fallback for phi_lv = phi_rv = 0 (e.g. on the epicardium)
    t = np.full(len(phi_lv), 0.5)
    np.divide(phi_rv, sum_lv_rv, out=t, where=sum_lv_rv >= 1e-12)
    t = np.clip(t, 0.0, 1.0)

    d = np.clip(phi_epi, 0.0, 1.0)
    if method == "kovacheva-et-al":
        d = np.sqrt(d)  # yields a linear instead of a quadratic helix profile
    elif method != "bayer-et-al":
        raise ValueError(
            f"Unknown method {method!r}, expected 'kovacheva-et-al' or 'bayer-et-al'."
        )

    alpha_septum = alpha_endo * (1 - t) - alpha_endo * t
    alpha_wall = alpha_endo * (1 - d) + alpha_epi * d

    R = sp.transform.Rotation
    Q_lv = R.from_matrix(orient(axis(grad_ab, -grad_lv), alpha_septum))
    Q_rv = R.from_matrix(orient(axis(grad_ab, grad_rv), alpha_septum))
    Q_epi = R.from_matrix(orient(axis(grad_ab, grad_epi), alpha_wall))

    if method == "bayer-et-al":
        Q_endo = utils.bislerp(Q_lv, Q_rv, t)
        frames = utils.bislerp(Q_endo, Q_epi, d).as_matrix()
    else:
        # On the right-ventricular side, turn the endocardial frame by 180°
        # about its own apicobasal axis, so that its transmural axis points away
        # from the nearer endocardium like grad_epi and the plain slerp towards
        # the epicardial frame takes the short way. Together with the plain slerp,
        # this replaces the bislerp of Bayer et al., whose switch to the closest
        # symmetric copy makes the fibers jump inside the free walls (by 45° at
        # phi_epi = 0.75 for ±60°).
        Q_endo = slerp(Q_lv, Q_rv, t).as_matrix()
        Q_endo[t > 0.5] *= [-1.0, 1.0, -1.0]
        frames = slerp(R.from_matrix(Q_endo), Q_epi, d).as_matrix()

    # transmural reference: gradient of the Laplace solution with 0 on the left
    # endocardium, 0.5 on the right endocardium and 1 on the epicardium. It
    # points from left to right in the septum and outwards in both free walls.
    return align_signs(frames, grad_ab, grad_epi + 0.5 * grad_rv)


def ldrb(
    mesh: meshio.Mesh,
    epi: np.ndarray,
    endo_lv: np.ndarray,
    endo_rv: np.ndarray,
    base: np.ndarray,
    apex: np.ndarray,
    alpha_endo: float = 60.0,
    alpha_epi: float = -60.0,
    method: str = "kovacheva-et-al",
    location: str = "nodes",
    long_axis: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute rule-based fiber frames of a biventricular mesh.

    Args:
        mesh: Mesh with volume cells only.
        epi: Node ids of the epicardium.
        endo_lv: Node ids of the left-ventricular endocardium.
        endo_rv: Node ids of the right-ventricular endocardium.
        base: Node ids where the apicobasal field is 1.
        apex: Node id(s) where the apicobasal field is 0.

        Overlapping node sets are resolved as in KIT-IBT/LDRB_Fibers: the
        endocardia take precedence over the epicardium, the right endocardium
        over the left one and the apex over the base. In typical meshes these sets
        do not overlap, so this rarely has an effect.

        alpha_endo: Helix angle at the endocardium in degrees.
        alpha_epi: Helix angle at the epicardium in degrees.
        method: "kovacheva-et-al" (adapted algorithm of Kovacheva et al. 2021, default)
             or "bayer-et-al" (original algorithm of Bayer et al. 2012).
        location: "nodes" (one frame per node, from nodal averaged gradients)
               or "elements" (one frame per cell, at its centroid);
        long_axis: Apicobasal direction used where the gradient of the
            apicobasal field vanishes.

    Returns:
        The frames (n, 3, 3) at the nodes or cells (see :func:`ldrb_frames`)
        and the nodal Laplace solutions ``phi_epi``, ``phi_lv``, ``phi_rv`` and
        ``phi_ab``.
    """
    endo_rv = np.unique(np.asarray(list(endo_rv), dtype=int))
    endo_lv = np.setdiff1d(np.asarray(list(endo_lv), dtype=int), endo_rv)
    epi = np.setdiff1d(
        np.asarray(list(epi), dtype=int), np.concatenate([endo_lv, endo_rv])
    )
    apex = np.unique(np.asarray(list(apex), dtype=int))
    base = np.setdiff1d(np.asarray(list(base), dtype=int), apex)

    phi_lv = laplace.solve_onezero(mesh, endo_lv, np.concatenate([endo_rv, epi]))
    phi_rv = laplace.solve_onezero(mesh, endo_rv, np.concatenate([endo_lv, epi]))
    phi_ab = laplace.solve_onezero(mesh, base, apex)
    # by linearity, this is the solution with 1 on epi and 0 on both endocardia
    phi_epi = 1.0 - phi_lv - phi_rv

    # v_ coressponds to the scalar value and g_ to gradient
    if location == "nodes":
        v_lv, v_rv = phi_lv, phi_rv
        g_lv, g_rv, g_ab = (fe.grad(mesh, phi) for phi in (phi_lv, phi_rv, phi_ab))
    elif location == "elements":
        v_lv, g_lv = fe.value_and_grad_at_centroids(mesh, phi_lv)
        v_rv, g_rv = fe.value_and_grad_at_centroids(mesh, phi_rv)
        _, g_ab = fe.value_and_grad_at_centroids(mesh, phi_ab)
    else:
        raise ValueError(
            f"Unknown location {location!r}, expected 'nodes' or 'elements'."
        )

    vanishing = np.linalg.norm(g_ab, axis=1) < 1e-12
    if np.any(vanishing):
        # Without a given long axis, fall back to the mean apicobasal gradient over
        # all points where it does not vanish.
        if long_axis is None:
            long_axis = np.mean(g_ab[~vanishing], axis=0)
        g_ab[vanishing] = np.asarray(long_axis) / np.linalg.norm(long_axis)

    frames = ldrb_frames(
        1.0 - v_lv - v_rv,  # v_epi
        v_lv,
        v_rv,
        -(g_lv + g_rv),  # g_epi
        g_lv,
        g_rv,
        g_ab,
        alpha_endo,
        alpha_epi,
        method,
    )
    fields = {"phi_epi": phi_epi, "phi_lv": phi_lv, "phi_rv": phi_rv, "phi_ab": phi_ab}
    return frames, fields
