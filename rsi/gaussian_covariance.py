"""Convert world-space Gaussian covariance to standard 3DGS parameters.

Some reconstruction models expose camera-space quaternion parameters alongside
world-space covariance matrices.  The covariance is authoritative here: the
returned rotations are world-space quaternions in 3DGS's (w, x, y, z) order.
"""

from __future__ import annotations

import numpy as np


def covariance_to_scale_rotation(covariances, *, rotation=None, scale=1.0):
    """Return linear scales and unit quaternions for world-space covariances.

    ``rotation`` and ``scale`` optionally apply the similarity transform
    ``C' = scale**2 * rotation @ C @ rotation.T``. Tiny negative eigenvalues
    caused by floating-point roundoff are clamped, but materially non-PSD
    matrices are rejected. Input and output are independent arrays.
    """
    cov = np.asarray(covariances, dtype=np.float64)
    if cov.ndim != 3 or cov.shape[1:] != (3, 3) or not np.isfinite(cov).all():
        raise ValueError('covariances must be a finite (N, 3, 3) array')
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('scale must be finite and positive')
    if rotation is not None:
        rotation = np.asarray(rotation, dtype=np.float64)
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
            raise ValueError('rotation must be a finite (3, 3) matrix')
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or np.linalg.det(rotation) <= 0:
            raise ValueError('rotation must be a proper orthogonal matrix')
        cov = rotation[None] @ cov @ rotation.T[None]
    cov = (cov + cov.transpose(0, 2, 1)) * (0.5 * scale**2)
    values, basis = np.linalg.eigh(cov)
    tol = np.maximum(np.max(np.abs(values), axis=1), 1e-30) * 1e-5
    if np.any(values[:, 0] < -tol):
        raise ValueError('covariance must be positive semidefinite')
    values = np.maximum(values, 1e-16)
    basis[np.linalg.det(basis) < 0, :, 0] *= -1
    scales = np.sqrt(values)
    if len(values) == 0:
        return scales, np.empty((0, 4), dtype=np.float64)

    # Choose the largest quaternion component to avoid numerical cancellation.
    m = basis
    candidates = np.stack((1+m[:, 0, 0]+m[:, 1, 1]+m[:, 2, 2],
                           1+m[:, 0, 0]-m[:, 1, 1]-m[:, 2, 2],
                           1-m[:, 0, 0]+m[:, 1, 1]-m[:, 2, 2],
                           1-m[:, 0, 0]-m[:, 1, 1]+m[:, 2, 2]), axis=1)
    which = np.argmax(candidates, axis=1)
    q = np.zeros((len(values), 4), dtype=np.float64)
    for k in range(4):
        idx = np.flatnonzero(which == k)
        if not len(idx):
            continue
        b = m[idx]
        root = np.sqrt(np.maximum(candidates[idx, k], 0)) * 0.5
        den = 4 * root
        q[idx, k] = root
        if k == 0:
            q[idx, 1] = (b[:, 2, 1]-b[:, 1, 2])/den
            q[idx, 2] = (b[:, 0, 2]-b[:, 2, 0])/den
            q[idx, 3] = (b[:, 1, 0]-b[:, 0, 1])/den
        elif k == 1:
            q[idx, 0] = (b[:, 2, 1]-b[:, 1, 2])/den
            q[idx, 2] = (b[:, 0, 1]+b[:, 1, 0])/den
            q[idx, 3] = (b[:, 0, 2]+b[:, 2, 0])/den
        elif k == 2:
            q[idx, 0] = (b[:, 0, 2]-b[:, 2, 0])/den
            q[idx, 1] = (b[:, 0, 1]+b[:, 1, 0])/den
            q[idx, 3] = (b[:, 1, 2]+b[:, 2, 1])/den
        else:
            q[idx, 0] = (b[:, 1, 0]-b[:, 0, 1])/den
            q[idx, 1] = (b[:, 0, 2]+b[:, 2, 0])/den
            q[idx, 2] = (b[:, 1, 2]+b[:, 2, 1])/den
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return scales, q
