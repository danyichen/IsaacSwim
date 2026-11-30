"""Splitting a multi-part mesh into closed parts for the default USD ingestion."""
import numpy as np

from isaacswim.meshvolume import TriMesh, connected_parts, weld
from isaacswim.shapes import DEFAULT_COEF
from isaacswim.usd import _part_shapes

IDQ = np.array([1.0, 0.0, 0.0, 0.0])


def box(half, centre):
    m = TriMesh.box(np.asarray(half, dtype=float), check_watertight=False)
    return np.asarray(m.points) + np.asarray(centre, dtype=float), np.asarray(m.faces)


def combine(*meshes, duplicate_vertices=False):
    pts, faces, off = [], [], 0
    for p, f in meshes:
        if duplicate_vertices:
            p, f = p[f].reshape(-1, 3), np.arange(3 * len(f)).reshape(-1, 3)
        pts.append(p)
        faces.append(f + off)
        off += len(p)
    return np.concatenate(pts), np.concatenate(faces)


def test_weld_merges_duplicates_and_keeps_shape():
    pts, faces = combine(box([0.1, 0.1, 0.1], [0, 0, 0]), duplicate_vertices=True)
    w_pts, w_faces = weld(pts, faces)
    assert len(w_pts) == 8 and len(w_faces) == 12


def test_connected_parts_and_closedness():
    a = box([0.1, 0.05, 0.05], [0, 0, 0])
    b = box([0.05, 0.05, 0.05], [1, 0, 0])
    open_p, open_f = box([0.05, 0.05, 0.05], [2, 0, 0])
    pts, faces = combine(a, b, (open_p, open_f[:-1]))
    parts = connected_parts(*weld(pts, faces))
    assert len(parts) == 3
    assert sorted(c for _, _, c in parts) == [False, True, True]


def test_part_shapes_fits_closed_parts_drops_small_open_and_inner():
    frame = box([0.20, 0.05, 0.05], [0.0, 0.0, 0.0])
    side = box([0.05, 0.20, 0.02], [0.5, 0.0, 0.0])
    inner = box([0.01, 0.01, 0.01], [0.05, 0.0, 0.0])
    tiny = box([0.005, 0.005, 0.005], [1.0, 0.0, 0.0])
    open_p, open_f = box([0.05, 0.05, 0.05], [-0.6, 0, 0])
    pts, faces = combine(frame, side, inner, tiny, (open_p, open_f[:-1]), duplicate_vertices=True)
    shapes = _part_shapes("base", pts, faces, np.zeros(3), IDQ, np.ones(3),
                          np.asarray(DEFAULT_COEF), 0.03)
    assert len(shapes) == 2
    big = shapes[0]
    np.testing.assert_allclose(sorted(big.semiaxes), sorted([0.20, 0.05, 0.05]), atol=1e-9)
    np.testing.assert_allclose(big.pos, [0, 0, 0], atol=1e-9)
    for s in shapes:
        assert s.coef[3] == 0.0
        assert s.volume == 0.0 and s.mesh is None


def test_part_shapes_respects_scale_and_pose():
    pts, faces = combine(box([4.0, 2.0, 2.0], [0, 0, 0]), box([2.0, 2.0, 2.0], [20.0, 0, 0]))
    q = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
    shapes = _part_shapes("base", pts, faces, np.array([1.0, 0.0, 0.0]), q, np.full(3, 0.025),
                          np.asarray(DEFAULT_COEF), 0.03)
    assert len(shapes) == 2
    np.testing.assert_allclose(sorted(shapes[0].semiaxes), [0.05, 0.05, 0.1], atol=1e-9)
    np.testing.assert_allclose(shapes[1].pos, [1.0, 0.5, 0.0], atol=1e-9)
