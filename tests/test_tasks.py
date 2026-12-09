import numpy as np
import torch

from ctxtransport import tasks


def test_group_has_24_elements_and_closes():
    assert tasks.ELEMENTS.shape == (24, 3, 3)
    assert np.array_equal(tasks.ELEMENTS[0], np.eye(3))
    for g in tasks.ELEMENTS:
        assert round(np.linalg.det(g)) == 1
    # Left multiplication by a generator permutes the group.
    for row in tasks.LEFT_MUL:
        assert sorted(row) == list(range(24))


def test_tokens_come_in_inverse_pairs_and_permute_states():
    table = tasks.cube_task().table
    assert table.shape == (6, 6)
    for t in range(0, 6, 2):
        assert np.array_equal(tasks.GENERATORS[t] @ tasks.GENERATORS[t + 1], np.eye(3))
        assert np.array_equal(table[table[:, t], t + 1], np.arange(6))
    for t in range(6):
        assert sorted(table[:, t]) == list(range(6))


def test_lab_frame_rotation_fixes_its_own_axis_only():
    table = tasks.cube_task().table
    for axis in range(3):
        for t in (2 * axis, 2 * axis + 1):
            fixed = [s for s in range(6) if table[s, t] == s]
            assert fixed == [2 * axis, 2 * axis + 1]


def test_x_rotation_sends_plus_z_to_minus_y():
    # Right-handed 90 degrees about x: y -> z, z -> -y.
    assert tasks.cube_task().table[4, 0] == 3


def test_stabiliser_is_c4_with_each_turn_once():
    for s in range(6):
        turns = tasks.STABILISER_TURNS[s]
        assert sorted(turns[turns >= 0]) == [0, 1, 2, 3]
        assert tasks.STABILISER_TURNS[s, 0] == 0


def test_stabiliser_turns_compose_additively():
    # Applying the rotation about +z twice is a half turn about +z.
    z = 4
    one = tasks.word_element([4])
    two = tasks.word_element([4, 4])
    assert tasks.STABILISER_TURNS[z, one] == 1
    assert tasks.STABILISER_TURNS[z, two] == 2
    assert tasks.STABILISER_TURNS[z, tasks.word_element([5])] == 3


def test_word_element_matches_matrix_product_and_table():
    rng = np.random.default_rng(0)
    table = tasks.cube_task().table
    for _ in range(50):
        word = rng.integers(0, 6, size=rng.integers(1, 9))
        g = np.eye(3, dtype=np.int64)
        s = tasks.START
        for t in word:
            g = tasks.GENERATORS[t] @ g
            s = table[s, t]
        assert np.array_equal(tasks.ELEMENTS[tasks.word_element(word)], g)
        assert np.array_equal(g @ tasks.NORMALS[tasks.START], tasks.NORMALS[s])


def test_reset_task():
    table = tasks.reset_task().table
    assert table.shape == (6, 7)
    assert (table[:, :6] == np.arange(6)).all()
    assert np.array_equal(table[:, 6], np.arange(6))


def test_sampler_follows_the_table():
    task = tasks.cube_task()
    tokens, states = tasks.sample(task, 32, 10, torch.Generator().manual_seed(0))
    for b in range(32):
        s = task.start
        for t in range(10):
            s = task.table[s, tokens[b, t]]
            assert states[b, t] == s


def test_class_words_cover_the_five_classes_and_characters_are_orthonormal():
    assert set(tasks.CLASS_WORDS) == set(tasks.CLASSES)
    counts = {c: 0 for c in tasks.CLASSES}
    for g in tasks.ELEMENTS:
        counts[tasks.conjugacy_class(g)] += 1
    assert tuple(counts[c] for c in tasks.CLASSES) == tasks.CLASS_SIZES
    for a, chi_a in tasks.CHARACTERS.items():
        for b, chi_b in tasks.CHARACTERS.items():
            inner = sum(n * x * y for n, x, y in zip(tasks.CLASS_SIZES, chi_a, chi_b)) / 24
            assert inner == (1 if a == b else 0)
    # The rotations themselves have character rho3.
    for g in tasks.ELEMENTS:
        i = tasks.CLASSES.index(tasks.conjugacy_class(g))
        assert np.trace(g) == tasks.CHARACTERS["rho3"][i]
