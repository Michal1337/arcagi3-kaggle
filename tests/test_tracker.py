"""Object tracking on made-up frames: what scripts/object_bench.py measures on the public games,
here on cases no public game has to have (a turning two-colour player on a corridor floor,
mirrored twins, a striped floor, a letterboxed 3-pixel world)."""

from itertools import pairwise

import numpy as np

from arcagi3.perception.tracker import Change, ObjectIds, detect_camera, object_lines, track_change


def board() -> np.ndarray:
    f = np.full((64, 64), 5, np.int16)  # black background
    f[20:40, 10:50] = 2  # a grey corridor floor (a sprite under the player)
    return f


def player(f: np.ndarray, r: int, c: int, facing_up: bool = True) -> np.ndarray:
    f = f.copy()
    top, bottom = (10, 9) if facing_up else (9, 10)
    f[r : r + 2, c : c + 4] = top
    f[r + 2 : r + 4, c : c + 4] = bottom
    return f


def test_a_two_colour_player_turning_in_place_is_one_turn_not_two_moves():
    before = player(board(), 26, 20, facing_up=True)
    after = player(board(), 26, 20, facing_up=False)
    change = track_change(before, after)
    assert not change.moved
    assert [e.kind for e in change.events] == ["turned"]


def test_a_player_moving_on_a_corridor_floor_is_one_move():
    change = track_change(player(board(), 26, 20), player(board(), 22, 20))
    assert [(e.kind, e.dr, e.dc) for e in change.events] == [("moved", -4, 0)]


def test_a_player_moving_and_turning_is_one_move_with_its_turn():
    change = track_change(player(board(), 26, 20), player(board(), 26, 24, facing_up=False))
    (e,) = change.events
    assert (e.kind, e.dr, e.dc) == ("moved", 0, 4) and e.transform


def test_mirrored_twins_are_paired_by_the_nearest_match():
    def twins(dc: int) -> np.ndarray:
        f = np.full((64, 64), 5, np.int16)
        f[30:35, 20 - dc : 25 - dc] = 10
        f[30:35, 40 + dc : 45 + dc] = 10
        return f

    change = track_change(twins(0), twins(5))
    shifts = sorted((e.dr, e.dc) for e in change.moved)
    assert shifts == [(0, -5), (0, 5)] and not any(e.ambiguous for e in change.moved)


def test_a_striped_floor_does_not_move_against_the_object():
    def frame(c: int) -> np.ndarray:
        f = np.full((64, 64), 5, np.int16)
        f[20:40, 10:50] = 2
        f[20:40:2, 10:50] = 3  # stripes: the floor has a pattern
        f[28:32, c : c + 4] = 12  # an orange block on it
        return f

    change = track_change(frame(20), frame(24))
    assert [(e.dr, e.dc) for e in change.moved] == [(0, 4)]


def test_the_camera_cell_size_and_letterbox_offset_are_found_despite_a_hud_line():
    world = np.full((20, 20), 5, np.int16)
    world[4:9, 3:12] = 9
    world[12:15, 10:18] = 14
    world[0:20, 0] = 3
    frame = np.full((64, 64), 4, np.int16)  # the letterbox
    frame[2:62, 2:62] = np.repeat(np.repeat(world, 3, axis=0), 3, axis=1)  # k = 3, offset 2
    frame[63, 5:30] = 11  # a HUD line drawn in screen pixels
    cam = detect_camera(frame)
    assert (cam.k, cam.row0 % 3, cam.col0 % 3) == (3, 2, 2)


def test_ids_follow_an_object_and_name_the_one_the_direction_keys_move():
    ids = ObjectIds()
    # ACTION4 = right, ACTION2 = down, alternately: each key always the same way
    path = [(26, 20), (26, 24), (30, 24), (30, 28), (34, 28)]
    frames = [player(board(), r, c) for r, c in path]
    labels = []
    for i, (b, a) in enumerate(pairwise(frames)):
        labels.append(ids.label(track_change(b, a), key=4 if i % 2 == 0 else 2))
    assert {oid for lab in labels for _, oid in lab} == {1}
    assert ids.controlled() == [1]
    assert "#1 4x4 colours 9+a moved by (+4,+0) to rows 34-37, cols 28-31" in object_lines(
        labels[-1]
    )
    assert ObjectIds().label(Change()) == []


def test_a_chaser_that_moves_on_every_key_is_not_the_controlled_object():
    ids = ObjectIds()
    # the same key (ACTION1) moves it right, then down, then right: it follows something else
    path = [(26, 20), (26, 24), (30, 24), (30, 28), (34, 28)]
    frames = [player(board(), r, c) for r, c in path]
    for b, a in pairwise(frames):
        ids.label(track_change(b, a), key=1)
    assert ids.controlled() == []
