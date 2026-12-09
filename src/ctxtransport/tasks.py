"""Tasks: the cube task (a group) and the reset monoid (the control).

Cube task. A cube has one marked face. Each token rotates the cube by 90 degrees
about a fixed lab axis. The task state is the lab direction the marked face
points along, one of +x, -x, +y, -y, +z, -z (indices 0..5). The rotations
generate the rotation group of the cube (24 elements, isomorphic to S4); the
stabiliser of a state is C4, the rotations about the marked face's axis.

Reset monoid. Tokens 0..5 set the state to that value, token 6 keeps it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

N_STATES = 6
START = 4  # +z

#: Lab directions, in output order +x, -x, +y, -y, +z, -z.
NORMALS = np.array(
    [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int64
)


def rotation(axis: int, quarter_turns: int) -> np.ndarray:
    """Right-handed rotation by quarter_turns * 90 degrees about lab axis 0, 1 or 2."""
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][quarter_turns % 4]
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r = np.eye(3, dtype=np.int64)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


#: Token order x, x^-1, y, y^-1, z, z^-1.
GENERATORS = np.stack([rotation(axis, k) for axis in range(3) for k in (1, 3)])


def _state_of(vector: np.ndarray) -> int:
    return int(np.argmax(NORMALS @ vector))


def _close_group() -> np.ndarray:
    elems = [np.eye(3, dtype=np.int64)]
    frontier = [elems[0]]
    while frontier:
        new = []
        for g in frontier:
            for gen in GENERATORS:
                h = gen @ g
                if not any(np.array_equal(h, e) for e in elems):
                    elems.append(h)
                    new.append(h)
        frontier = new
    return np.stack(elems)


#: The 24 rotations as integer matrices; index 0 is the identity.
ELEMENTS = _close_group()


def _index_of(matrix: np.ndarray) -> int:
    hits = np.flatnonzero((ELEMENTS == matrix).all(axis=(1, 2)))
    assert len(hits) == 1
    return int(hits[0])


#: LEFT_MUL[token, g] is the index of GENERATORS[token] @ ELEMENTS[g].
LEFT_MUL = np.array(
    [[_index_of(gen @ g) for g in ELEMENTS] for gen in GENERATORS], dtype=np.int64
)


def _quarter_turns_about(state: int, g: np.ndarray) -> int:
    """For g fixing NORMALS[state]: its rotation about that normal in quarter turns, else -1."""
    n = NORMALS[state]
    if not np.array_equal(g @ n, n):
        return -1
    u = np.eye(3, dtype=np.int64)[(state // 2 + 1) % 3]
    v = np.cross(n, u)
    gu = g @ u
    for k, target in enumerate((u, v, -u, -v)):
        if np.array_equal(gu, target):
            return k
    raise AssertionError("not a rotation about the normal")


#: STABILISER_TURNS[state, g]: quarter turns of g about the state's normal, or -1 if g moves it.
STABILISER_TURNS = np.array(
    [[_quarter_turns_about(s, g) for g in ELEMENTS] for s in range(N_STATES)], dtype=np.int64
)


#: Conjugacy classes of the cube's rotation group, their sizes, and the irreducible characters.
CLASSES = ("identity", "quarter_turn", "half_turn_face", "third_turn", "half_turn_edge")
CLASS_SIZES = (1, 6, 3, 8, 6)
CHARACTERS = {
    "trivial": (1, 1, 1, 1, 1),
    "sign": (1, -1, 1, 1, -1),
    "two": (2, 0, 2, -1, 0),
    "rho3": (3, 1, -1, 0, -1),  # the rotations themselves
    "rho3_sign": (3, -1, -1, 0, 1),
}


def conjugacy_class(g: np.ndarray) -> str:
    trace = int(np.trace(g))
    if trace == -1:
        return "half_turn_face" if np.count_nonzero(g) == 3 and np.array_equal(g, np.diag(np.diag(g))) else "half_turn_edge"
    return {3: "identity", 1: "quarter_turn", 0: "third_turn"}[trace]


def _class_words() -> dict:
    """A shortest token word for each conjugacy class."""
    words, frontier = {"identity": ()}, [()]
    while len(words) < len(CLASSES):
        frontier = [w + (t,) for w in frontier for t in range(len(GENERATORS))]
        for w in frontier:
            g = np.eye(3, dtype=np.int64)
            for t in w:
                g = GENERATORS[t] @ g
            words.setdefault(conjugacy_class(g), w)
    return words


CLASS_WORDS = _class_words()


@dataclass(frozen=True)
class Task:
    name: str
    table: np.ndarray  # table[state, token] -> next state
    start: int = START

    @property
    def n_tokens(self) -> int:
        return self.table.shape[1]

    @property
    def n_states(self) -> int:
        return self.table.shape[0]

    @property
    def is_group(self) -> bool:
        return self.name == "cube"


def cube_task() -> Task:
    table = np.array(
        [[_state_of(gen @ NORMALS[s]) for gen in GENERATORS] for s in range(N_STATES)],
        dtype=np.int64,
    )
    return Task("cube", table)


def reset_task() -> Task:
    table = np.zeros((N_STATES, N_STATES + 1), dtype=np.int64)
    for s in range(N_STATES):
        table[s, :N_STATES] = np.arange(N_STATES)
        table[s, N_STATES] = s
    return Task("reset", table)


def word_element(word) -> int:
    """Index in ELEMENTS of the rotation a cube-token word applies, first token first."""
    g = 0
    for token in word:
        g = LEFT_MUL[token, g]
    return int(g)


def sample(task: Task, batch: int, length: int, generator: torch.Generator):
    """Random token sequences and the task state after each token.

    Returns tokens (batch, length) and states (batch, length), both int64.
    """
    tokens = torch.randint(0, task.n_tokens, (batch, length), generator=generator)
    table = torch.as_tensor(task.table)
    state = torch.full((batch,), task.start, dtype=torch.int64)
    states = []
    for t in range(length):
        state = table[state, tokens[:, t]]
        states.append(state)
    return tokens, torch.stack(states, dim=1)


#: ELEMENT_PERM[g, y] is the output that rotation g carries output y to.
ELEMENT_PERM = np.array([[_state_of(g @ NORMALS[y]) for y in range(N_STATES)] for g in ELEMENTS], dtype=np.int64)
