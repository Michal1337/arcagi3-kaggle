"""perception/scene.py: a level's objects with stable names, frame to frame."""

import numpy as np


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


def test_a_scene_keeps_names_through_moves_turns_and_changes():
    from arcagi3.perception.scene import Scene

    cells = native()
    sc = Scene(board(cells))
    assert sc.grid == (3, (1, 2)) and sc.background == 5
    names = {t.obj.at: t.name for t in sc.things}
    a, rot, dot = names[(2, 2)], names[(10, 10)], names[(15, 15)]
    assert len({a, rot, dot}) == 3  # (one name each, the copies of one shape too)
    moved = cells.copy()
    moved[2:4, 2:5] = 5
    moved[2:4, 3:6] = [[9, 9, 4], [9, 9, 9]]  # the sprite one cell right
    ev = sc.update(board(moved))
    assert [(e.kind, e.name, e.dr, e.dc) for e in ev] == [("moved", a, 0, 1)]
    turned = moved.copy()
    turned[10:13, 10:12] = 5
    turned[10:12, 10:13] = [[4, 9, 9], [9, 9, 9]]  # the rotated copy turned back over
    ev = sc.update(board(turned))
    assert [(e.kind, e.name) for e in ev] == [("turned", rot)]
    recolour = turned.copy()
    recolour[15, 15] = 8  # the dot changes colour in place
    ev = sc.update(board(recolour))
    assert [(e.kind, e.name) for e in ev] == [("changed", dot)]
    gone = recolour.copy()
    gone[15, 15] = 5
    ev = sc.update(board(gone))
    assert [(e.kind, e.name) for e in ev] == [("disappeared", dot)]
    new = gone.copy()
    new[5, 15] = 11  # something new: a new name, never one used before
    ev = sc.update(board(new))
    assert len(ev) == 1 and ev[0].kind == "appeared" and ev[0].name not in {a, rot, dot}
    back = new.copy()
    back[15, 15] = 8  # the lost dot back where it was: its name again
    ev = sc.update(board(back))
    assert [(e.kind, e.name) for e in ev] == [("appeared", dot)]


def test_a_scene_matches_identical_pieces_and_sees_through_cover():
    from arcagi3.perception.scene import Scene

    cells = np.full((20, 20), 5, dtype=np.int16)
    for c in (2, 6, 10, 14):  # a row of tiles, two of each colour
        cells[3:5, c : c + 2] = 9 if c in (2, 10) else 12
    sc = Scene(board(cells))
    k = sc.grid[0]  # (3 - or 6: every edge here is on a 6-px grid too)
    row = sorted(sc.things, key=lambda t: t.obj.at[1])
    shifted = np.full((20, 20), 5, dtype=np.int16)
    for c in (2, 6, 10, 14):  # every tile one slot right, the last back to the first slot
        src = 14 if c == 2 else c - 4
        shifted[3:5, c : c + 2] = cells[3, src]
    ev = sc.update(board(shifted))
    moves = {e.name: (e.dr * k, e.dc * k) for e in ev if e.kind == "moved"}
    # (each one slot = 12 px, the least total way - not one far and its twin staying)
    assert len(moves) == 4 and all(abs(dc) == 12 and dr == 0 for dr, dc in moves.values()), ev
    assert moves[row[0].name] == (0, 12)  # (the blues: one slot right each)
    cover = np.full((20, 20), 5, dtype=np.int16)
    cover[10:14, 10:14] = 9  # a big block
    cover[16, 0:3] = 11  # and a bar below it
    sc = Scene(board(cover))
    over = cover.copy()
    over[16, 0:3] = 5
    over[11:13, 12:15] = 11  # the bar moves over the block's corner, hiding part of it
    ev = sc.update(board(over))
    assert [e.kind for e in ev] == ["moved"], ev  # (the block is still there, partly hidden)


def test_shape_and_colour_words():
    from arcagi3.perception.scene import colour_word, shape_word

    def pic(rows):
        return tuple(tuple(-1 if ch == "." else int(ch, 16) for ch in r) for r in rows)

    assert shape_word(pic(["9"])) == "dot"
    assert shape_word(pic(["999"])) == "bar" and shape_word(pic(["9", "9"])) == "bar"
    assert shape_word(pic(["99", "99"])) == "square"
    assert shape_word(pic(["999", "999"])) == "rectangle"
    assert shape_word(pic(["444", "4f4", "444"])) == "box"  # (a border round another colour)
    assert shape_word(pic(["444", "4.4", "444"])) == "frame"
    assert shape_word(pic([".9.", "999", ".9."])) == "cross"
    assert shape_word(pic(["9..", ".9.", "..9"])) == "diagonal"
    assert shape_word(pic(["9.", "99"])) == "shape"
    assert colour_word(pic(["999", "999"])) == "blue"
    assert colour_word(pic(["9999", "9955"])) == "blue/black"  # (a second colour of a quarter+)


def test_an_object_that_jumps_and_changes_keeps_its_name_and_reads_as_a_move():
    from arcagi3.perception.scene import Scene, Words

    cells = np.full((20, 20), 5, dtype=np.int16)
    cells[2:4, 2:4] = 9  # a blue square
    cells[15, 15] = 11  # and a yellow dot
    sc = Scene(board(cells))
    name = next(t.name for t in sc.things if t.obj.colours == (9,))
    assert name in ("A", "B") and {t.name for t in sc.things} == {"A", "B"}
    w = Words(sc)
    assert f"blue square {name} (" in w.listing()
    jumped = cells.copy()
    jumped[2:4, 2:4] = 5
    jumped[10:12, 2:4] = [[9, 9], [9, 8]]  # 8 cells down and one cell red: farther than near
    ev = sc.update(board(jumped))
    assert [(e.kind, e.name) for e in ev] == [("changed", name)], ev
    k = sc.grid[0]
    text = w.events_text(ev)
    assert text.startswith(f"blue square {name} moved by ({8 * k:+d},+0)"), text
    assert "and changed" in text and "9->8 x1" in text
