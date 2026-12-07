"""perception/world.py: the board at its true resolution, as named objects."""

import numpy as np

from arcagi3.perception.world import world, world_changes


def board(cells: np.ndarray, k: int = 3, off: tuple[int, int] = (1, 2)) -> np.ndarray:
    """A 64x64 screen: native cells scaled up by k at a pixel offset, black around it."""
    b = np.full((64, 64), 5, dtype=np.int16)
    up = np.repeat(np.repeat(cells, k, axis=0), k, axis=1)
    b[off[0] : off[0] + up.shape[0], off[1] : off[1] + up.shape[1]] = up
    return b


def native() -> np.ndarray:
    c = np.full((20, 20), 5, dtype=np.int16)
    c[2:4, 2:5] = [[9, 9, 4], [9, 9, 9]]  # a two-colour sprite
    c[10:13, 10:12] = [[9, 9], [9, 9], [4, 9]]  # the same picture rotated 90 degrees clockwise
    c[15, 15] = 11  # a single yellow cell
    return c


def test_world_reads_the_scale_and_the_objects():
    b = board(native())
    w = world(b)
    assert w.scale == 3 and w.offset == (1, 2) and w.background == 5
    assert w.cells[2, 2] == 9 and w.cells[2, 4] == 4 and w.cells[15, 15] == 11
    pics = {o.at: o for o in w.objects}
    a, rot = pics[(2, 2)], pics[(10, 10)]
    assert a.colours == (4, 9) and a.size == 6 and a.symbol != rot.symbol
    assert a.family == rot.family and a.pose != rot.pose  # (one shape: the same family)
    assert world(b).objects[0].symbol == a.symbol  # (stable: the same name every time)
    assert w.to_screen(2, 2) == (1 + 6 + 1, 2 + 6 + 1)
    assert w.to_native(*w.to_screen(15, 15)) == (15, 15)
    assert "world 21x20 cells of 3x3 px" in w.text()


def test_paint_and_move_work_on_cells():
    b = board(native())
    w = world(b)
    assert (w.paint(b, w.cells) == b).all()
    a = next(o for o in w.objects if o.at == (2, 2))
    moved = w.move(a, 0, 3)
    after = w.paint(b, moved)
    assert world(after).find(a.symbol)[0].at in {(2, 5)}
    assert world_changes(b, after).startswith(f"{a.symbol} moved (2, 2)->(2, 5) (+0 rows, +3 cols)")
    assert world_changes(b, b) == "no object changed"


def test_the_cell_size_ignores_markers_and_sparse_boards():
    from arcagi3.perception.world import native_grid

    cells = np.full((21, 21), 9, dtype=np.int16)
    cells[2:12, 3] = 10  # a line and some blocks drawn in 3-px cells
    cells[5, 6:15] = 11
    cells[15:18, 8:10] = 4
    b = np.repeat(np.repeat(cells, 3, axis=0), 3, axis=1)
    b = np.pad(b, ((0, 1), (0, 1)), constant_values=9)
    for r in range(7, 34, 3):
        b[r, 10] = 0  # markers drawn over it in screen pixels (ar25's dots)
    assert native_grid(b)[:2] == (3, (0, 0))
    sparse = np.full((64, 64), 5, dtype=np.int16)
    sparse[10:13, 20:22] = 9  # a few small sprites drawn at 1 px per cell
    sparse[40, 7:12] = 3
    sparse[30:32, 50] = 8
    assert native_grid(sparse)[0] == 1
