import numpy as np
import pytest

from arcagi3 import ENV_DIR, make_arcade
from arcagi3.perception import describe_change, detect_scale, to_text


def blank(color=0):
    return np.full((64, 64), color, dtype=np.int8)


def test_no_change():
    f = blank()
    assert describe_change(f, f.copy()).text() == "no change"


def test_single_move():
    a, b = blank(), blank()
    a[10:12, 10:12] = 5
    b[10:12, 12:14] = 5
    rep = describe_change(a, b)
    assert [(m.dr, m.dc, m.ambiguous) for m in rep.moved] == [(0, 2, False)]
    assert not rep.unexplained


def test_two_colour_object_moves_as_one():
    a, b = blank(), blank()
    a[20:22, 5:10], a[22:25, 5:10] = 12, 9
    b[15:17, 5:10], b[17:20, 5:10] = 12, 9
    (m,) = describe_change(a, b).moved
    assert (m.dr, m.dc, m.colors, len(m.parts)) == (-5, 0, [9, 12], 2)
    assert "moved: colour 9+c object" in describe_change(a, b).text()  # hex, as everywhere


def test_bar_shrinks_along_edge():
    a, b = blank(3), blank(3)
    a[62:64, 10:50] = 11
    b[62:64, 11:50] = 11
    rep = describe_change(a, b)
    (r,) = rep.resized
    assert (r.before.n, r.after.n) == (80, 78)
    assert "line along bottom edge" in rep.text()


def test_recolor_appear_disappear():
    a, b = blank(), blank()
    a[5:8, 5:8] = 4
    b[5:8, 5:8] = 7
    a[30, 30] = 2
    b[40:42, 40] = 6
    rep = describe_change(a, b)
    assert [(x.before.color, x.after.color) for x in rep.recolored] == [(4, 7)]
    assert [c.color for c in rep.disappeared] == [2]
    assert [c.color for c in rep.appeared] == [6]
    assert not rep.unexplained


def test_identical_objects_are_flagged_ambiguous():
    a, b = blank(), blank()
    a[10, 10] = a[10, 20] = 1
    b[12, 11] = b[12, 21] = 1
    rep = describe_change(a, b)
    assert rep.moved and all(m.ambiguous for m in rep.moved)
    assert "moved?" in rep.text()


def test_detect_scale_and_text():
    small = np.random.default_rng(0).integers(0, 16, size=(32, 32)).astype(np.int8)
    big = np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)
    assert detect_scale(big).s == 2
    text = to_text(big, detect_scale(big))
    assert text.count("\n") == 33  # header + ruler + 32 rows


@pytest.mark.skipif(not ENV_DIR.exists(), reason="competition data not downloaded")
def test_groundtruth_reconstructs_frame():
    from arcagi3.groundtruth import sprite_views

    env = make_arcade().make("ls20")
    game = env._game
    views, hud = sprite_views(game)
    frame = env.observation_space.frame[-1]
    assert np.array_equal(game.camera.render(game.current_level.get_sprites()), frame)
    assert views and hud.shape == (64, 64)


def test_vertical_edge_line_is_left_not_bottom():
    a, b = blank(3), blank(3)
    a[0:64, 0] = 0
    b[1:64, 0] = 0
    assert "line along left edge" in describe_change(a, b).text()


def test_changes_groups_changed_cells_into_regions():
    import numpy as np

    from arcagi3.model.helpers import changes

    a = np.zeros((64, 64), np.int8)
    b = a.copy()
    b[10:12, 20:23] = 9  # a 2x3 block appears
    b[63, 5] = 11  # a step-counter cell
    out = changes(a, b)
    assert out.splitlines()[0] == "7 cells changed in 2 region(s):"
    assert "rows 10-11, cols 20-22: 6 cells, 0->9 x6" in out
    assert "rows 63-63, cols 5-5 (frame edge): 1 cells, 0->b x1: (63,5) 0->b" in out
    assert len(out.regions) == 2 and out.regions[0].cells[0] == (10, 20, 0, 9)
    assert changes(a, a) == "no change" and changes(a, a).regions == []


def test_changes_has_the_cells_the_objects_and_the_attributes_models_used():
    from arcagi3.model.helpers import changes

    a, b = blank(), blank()
    a[10:12, 10:12] = 5
    b[10:12, 12:14] = 5  # a 2x2 object moves 2 columns right
    b[63, 5] = 11  # a step-counter cell
    out = changes(a, b)
    lines = out.splitlines()
    assert lines[:3] == [
        "9 cells changed in 2 region(s):",
        "  rows 10-11, cols 10-13: 8 cells, 5->0 x4, 0->5 x4",
        "  rows 63-63, cols 5-5 (frame edge): 1 cells, 0->b x1: (63,5) 0->b",
    ]
    assert lines[3:] == [
        "objects:",
        "  moved: colour 5 object (4 cells, 2x2) at (10,10) by (+0,+2)",
        "  appeared: colour b object (1 cells, 1x1) at (63, 5)",
    ]
    # it is the text (a str), and what models called on it works
    assert type(out.text()) is str and out.text() == out and out[:9] == "9 cells c"
    assert out and out.count == out.n_changed == 9 and len(out.cells) == 9
    assert out.bbox == (10, 5, 63, 13) and all(type(v) is int for v in out.bbox)
    assert [(m.dr, m.dc) for m in out.moved] == [(0, 2)] and len(out.appeared) == 1
    r = out.regions[0]
    assert r.bbox == r["bbox"] == (10, 10, 11, 13) and r.count == r["count"] == 8
    assert r.transitions == {(5, 0): 4, (0, 5): 4} and r[0] == r.row == 10
    with pytest.raises(KeyError, match="a Region has"):
        r["colour"]
    assert changes(a.tolist(), b.tolist()) == out  # lists of rows work too
    none = changes(a, a)
    assert none == "no change" and not none and none.count == 0 and none.bbox is None
    assert none.regions == [] and none.moved == [] and none.cells == []
    with pytest.raises(ValueError, match="compares two frames"):
        changes(a, np.stack([a, b]))  # e.g. anims[k], a list of frames
    c = a.astype(np.int16)
    c[30, 30] = -1  # not a colour (a mask value): shown as-is, no crash
    assert "0->-1 x1" in changes(a, c) and "colour -1" in changes(a, c)
    many = blank()
    for k in range(10):
        many[30, 3 + 6 * k] = k + 1  # 10 one-cell objects of different colours appear
    out = changes(blank(), many)
    assert out.count == 10 and len(out.appeared) == 10
    assert out.splitlines()[-1] == "  ... 2 more (.moved, .appeared, ...)"  # 8 object lines shown
    noise = np.random.default_rng(0).integers(0, 16, (64, 64)).astype(np.int8)
    out = changes(noise, np.roll(noise, 3, axis=0))  # thousands of parts: not grouped (seconds)
    assert out.count > 3000 and "not grouped into objects:" in out and out.moved == []


def test_crop_text_rows_name_their_first_column_and_group_by_4():
    from arcagi3.perception import crop_text

    H = " (each row: its number, then groups of 4 cells, each after its first column):"
    g = blank()
    g[10:12, 20:25] = 11
    assert crop_text(g, 10, 16, 11, 31).splitlines() == [
        "rows 10-11, cols 16-31" + H,
        "10: @16 0000 @20 bbbb @24 b000 @28 0000",
        "11: @16 0000 @20 bbbb @24 b000 @28 0000",
    ]
    # groups start at the region's first column, whatever it is: no short first group
    assert crop_text(g, 10, 18, 10, 27).splitlines()[1:] == ["10: @18 00bb @22 bbb0 @26 00"]
    assert crop_text(g, 5, 0, 5, 3).splitlines()[1:] == ["5: @0 0000"]
    mask = g == 11
    assert crop_text(mask, 10, 20, 10, 25).splitlines()[1] == "10: @20 #### @24 #."
    odd = g.astype(np.int16)
    odd[0, 0] = 20
    assert crop_text(odd, 0, 0, 0, 3).splitlines()[1:] == [
        "0: @0 ?000",
        "(? = a value outside 0-15)",
    ]
    full = crop_text(g).splitlines()
    assert full[0] == "rows 0-63, cols 0-63" + H and len(full) == 65
    assert len(full[1]) == len("63: ") + 64 + 15 + sum(len(f"@{c} ") for c in range(0, 64, 4))
    assert "empty region" in crop_text(g, 5, 9, 5, 8)


def test_the_looking_helpers_print_exact_positions(capsys):
    from arcagi3.model.helpers import colors, objects, runs, show, timeline

    g = blank()
    g[10:12, 20:25] = 11
    g[30, 5] = 9
    show(g, 10, 18, 11, 26)
    runs(g, 9, 0, 12, 63, bg=0)
    colors(g)
    (o,) = objects(g, colors=11)
    show(o)  # an object: its cells over its bounding box
    show([(30, 5), (31, 6)])  # cells
    out = capsys.readouterr().out.splitlines()
    H = " (each row: its number, then groups of 4 cells, each after its first column):"
    assert out[:3] == [
        "rows 10-11, cols 18-26" + H,
        "10: @18 00bb @22 bbb0 @26 0",
        "11: @18 00bb @22 bbb0 @26 0",
    ]
    assert out[3:6] == [
        "rows 9-12, cols 0-63: runs (columns colour), 0 left out (2 rows with nothing else not shown)",
        "10: 20-24 b",
        "11: 20-24 b",
    ]
    assert out[6:10] == [
        "rows 0-63, cols 0-63: 3 colour(s)",
        "0: 4085 cells, rows 0-63, cols 0-63, 1 part(s)",
        "b: 10 cells, rows 10-11, cols 20-24, 1 part(s)",
        "9: 1 cells, rows 30-30, cols 5-5, 1 part(s): (30,5)",
    ]
    assert out[10:12] == ["rows 10-11, cols 20-24" + H, "10: @20 #### @24 #"]
    assert out[13:] == ["rows 30-31, cols 5-6" + H, "30: @5 #.", "31: @5 .#"]
    # objects print short, and have the fields models used
    assert repr(o) == "Obj(colour b, 2x5 at (10,20), 10 cells)" and (o.h, o.w) == (2, 5)
    assert o.cells[0] == (10, 20) and o.cells[:2] == [(10, 20), (10, 21)] and (10, 20) in o.cells
    # timeline: frame to frame, unchanged runs in one line, numbered from start
    f1, f2 = g.copy(), g.copy()
    f2[30, 5] = 3
    timeline([g, f1, f1, f2], start=7)
    assert capsys.readouterr().out.splitlines() == [
        "4 frames, 7-10:",
        "7->9: no change",
        "9->10: 1 cells changed (rows 30-30, cols 5-5): 9->3 x1",
    ]
    with pytest.raises(TypeError, match="list of frames"):
        timeline({1: [g]})
    with pytest.raises(ValueError, match="anims"):
        show(np.stack([g, g]))


def test_the_frame_image_fits_the_encoder_without_a_resize():
    # (the vision encoder takes 32 px units up to max_pixels; any other size was resampled - the
    # old 662 px image went to 640, cells 9.7 px; build_notebook.py MAX_PIXELS must allow it)
    from arcagi3.perception.image import FRAME_STYLE, UNIT, frame_image, image_size

    for scale in (8, 10, 15):
        w, h = image_size(scale=scale, **FRAME_STYLE)
        assert w % UNIT == 0 and h % UNIT == 0 and w * h == (64 * scale + 64) ** 2
        assert frame_image(blank(), scale=scale, **FRAME_STYLE).size == (w, h)


def test_an_image_counts_as_its_encoder_tokens_in_the_context_estimate():
    from arcagi3.agent.loop import est_tokens, user_message
    from arcagi3.perception.image import FRAME_STYLE, frame_data_url

    url = frame_data_url(blank(), scale=15, **FRAME_STYLE)  # 1024 x 1024: 32 x 32 units
    msg = user_message("x", [url])
    assert est_tokens(msg) * 3 >= 3 * (1024 + 2)  # (not the flat ~300 of the old 8 px frame)
