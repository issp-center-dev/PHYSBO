# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2020- The University of Tokyo
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The History classes of the six search modules: what they record, export,
print, save and load.

The observations are those of _history_data.py: seven of them in steps of
1, 3, 2 and 1 points, with and without failed ones.
"""

import copy
import copyreg
import gc
import inspect
import io
import os
import pathlib
import pickle
import struct
import warnings
import zipfile

import numpy as np
import numpy.testing
import pytest

physbo = pytest.importorskip("physbo")

from physbo.search import utility  # noqa: E402
from physbo.search.pareto import Pareto  # noqa: E402

from . import _history_data as D  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "history")
#: the versions that wrote the files of tests/unit/data/history
VERSIONS = ["v3.2.1", "develop_619d68fe"]

FAILED = [False, True]


def history_class(kind):
    return getattr(physbo.search, kind).History


def written(kind, failed=False, **kwargs):
    return D.write_steps(D.new_history(kind), kind, failed=failed, **kwargs)


def recorded_inputs(history, kind):
    N = history.total_num_search
    if D.is_range(kind):
        return history.action_X[0:N, :]
    return history.chosen_actions[0:N]


def best_indices(fx):
    """The index of the best valid observation after each observation: -1
    before the first valid one, and the earlier of equal values."""
    best = []
    b = -1
    for n, value in enumerate(fx):
        if np.isfinite(value) and (b < 0 or value > fx[b]):
            b = n
        best.append(b)
    return np.array(best)


def front_indices(fx):
    """The valid observations that no other one dominates (larger is
    better), in ascending order of the first objective."""
    valid = np.all(np.isfinite(fx), axis=1)

    def dominated(i):
        return any(
            valid[j] and np.all(fx[j] >= fx[i]) and np.any(fx[j] > fx[i])
            for j in range(len(fx))
        )

    front = [i for i in range(len(fx)) if valid[i] and not dominated(i)]
    return np.array(sorted(front, key=lambda i: fx[i, 0]))


def assert_record(history, kind, failed=False):
    """The counters and the observations are those of _history_data."""
    N = D.TOTAL
    assert history.num_runs == D.NUM_RUNS
    assert history.total_num_search == N
    numpy.testing.assert_array_equal(
        history.terminal_num_run[0 : D.NUM_RUNS], D.TERMINAL
    )
    numpy.testing.assert_array_equal(history.fx[0:N], D.objective(kind, failed))
    numpy.testing.assert_array_equal(recorded_inputs(history, kind), D.inputs(kind))


def assert_summary(history, kind, failed=False):
    """The best value so far, or the Pareto front, follows the observations."""
    fx = D.objective(kind, failed)
    if D.is_multi(kind):
        front, front_num = history.export_pareto_front()
        expected = front_indices(fx)
        numpy.testing.assert_array_equal(front_num, expected)
        numpy.testing.assert_array_equal(front, fx[expected])
        return

    best = best_indices(fx)
    best_fx, best_inputs = history.export_all_sequence_best_fx()
    expected_fx = np.where(best >= 0, fx[best], np.nan)
    numpy.testing.assert_array_equal(best_fx, expected_fx)
    if D.is_range(kind):
        expected_inputs = np.where((best >= 0)[:, None], D.X[best], np.nan)
    else:
        expected_inputs = np.where(best >= 0, D.ACTIONS[best], -1)
    numpy.testing.assert_array_equal(best_inputs, expected_inputs)

    # at the end of each step
    step_fx, step_inputs = history.export_sequence_best_fx()
    numpy.testing.assert_array_equal(step_fx, expected_fx[D.TERMINAL - 1])
    numpy.testing.assert_array_equal(step_inputs, expected_inputs[D.TERMINAL - 1])


# ---------------------------------------------------------------------------
# the classes


@pytest.mark.parametrize("kind", D.KINDS)
def test_each_module_has_its_own_class(kind):
    cls = history_class(kind)
    assert cls.__name__ == "History"
    assert cls.__module__ == f"physbo.search.{kind}._history"
    for other in D.KINDS:
        if other != kind:
            assert not issubclass(cls, history_class(other))


def test_constructors():
    assert physbo.search.discrete.History().total_num_search == 0
    assert physbo.search.range.History(dim=3).dim == 3
    assert physbo.search.range.History(3).dim == 3
    for kind in ["discrete_multi", "discrete_unified"]:
        assert history_class(kind)(num_objectives=3).num_objectives == 3
        assert history_class(kind)(3).num_objectives == 3
    for kind in ["range_multi", "range_unified"]:
        history = history_class(kind)(num_objectives=3, dim=4)
        assert (history.num_objectives, history.dim) == (3, 4)
        history = history_class(kind)(3, 4)
        assert (history.num_objectives, history.dim) == (3, 4)


@pytest.mark.parametrize("kind", D.KINDS)
def test_a_new_history_is_empty(kind):
    history = D.new_history(kind)
    assert history.num_runs == 0
    assert history.total_num_search == 0
    assert history.valid_mask.shape == (0,)
    points, fx = history.export_valid()
    assert len(points) == 0 and len(fx) == 0
    for name in D.TIMES:
        assert getattr(history, name).shape == (0,)
    if D.is_multi(kind):
        assert isinstance(history.pareto, Pareto)
        front, front_num = history.export_pareto_front()
        assert front.shape == (0, D.NUM_OBJECTIVES)
        assert front_num.shape == (0,)
    else:
        best_fx, best_inputs = history.export_all_sequence_best_fx()
        assert len(best_fx) == 0 and len(best_inputs) == 0
        best_fx, best_inputs = history.export_sequence_best_fx()
        assert len(best_fx) == 0 and len(best_inputs) == 0


# ---------------------------------------------------------------------------
# write and the exports


@pytest.mark.parametrize("failed", FAILED)
@pytest.mark.parametrize("kind", D.KINDS)
def test_write_records_the_observations(kind, failed):
    history = written(kind, failed)
    assert_record(history, kind, failed)

    fx = D.objective(kind, failed)
    assert history.fx.dtype == float
    if D.is_range(kind):
        assert history.action_X.dtype == float
        assert history.action_X.shape[1] == D.DIM
    else:
        assert history.chosen_actions.dtype == int
    if D.is_multi(kind):
        assert history.fx.shape[1] == D.NUM_OBJECTIVES

    valid = np.isfinite(fx) if fx.ndim == 1 else np.all(np.isfinite(fx), axis=1)
    numpy.testing.assert_array_equal(history.valid_mask, valid)
    assert history.valid_mask.dtype == bool
    points, values = history.export_valid()
    numpy.testing.assert_array_equal(points, D.inputs(kind)[valid])
    numpy.testing.assert_array_equal(values, fx[valid])


@pytest.mark.parametrize("failed", FAILED)
@pytest.mark.parametrize("kind", D.KINDS)
def test_summary_follows_the_observations(kind, failed):
    assert_summary(written(kind, failed), kind, failed)


@pytest.mark.parametrize("failed", FAILED)
def test_range_keeps_the_index_of_the_best(failed):
    history = written("range", failed)
    numpy.testing.assert_array_equal(
        history.best_index[0 : D.TOTAL], best_indices(D.objective("range", failed))
    )


@pytest.mark.parametrize("failed", FAILED)
def test_discrete_keeps_the_index_of_the_best_as_well(failed):
    history = written("discrete", failed)
    numpy.testing.assert_array_equal(
        history.best_index[0 : D.TOTAL], best_indices(D.objective("discrete", failed))
    )


@pytest.mark.parametrize("kind", D.SINGLE)
def test_arrays_of_the_times_under_their_earlier_names(kind):
    # the arrays themselves, with one entry per observation
    history = written(kind)
    for name, values in D.TIMES.items():
        numpy.testing.assert_array_equal(
            getattr(history, name + "_")[0 : D.TOTAL], np.repeat(values, D.STEPS)
        )

    # what is written to them is in the history
    history.time_total_[0] = 99.0
    assert history.time_total[0] == 99.0
    # and they can be replaced
    history.time_get_action_ = np.full(len(history.time_get_action_), 7.0)
    numpy.testing.assert_array_equal(history.time_get_action, np.full(D.NUM_RUNS, 7.0))


@pytest.mark.parametrize("kind", D.SINGLE)
def test_index_of_the_best_of_random_histories(kind):
    # equal values, failed observations (some, most, all), steps of any size
    rng = np.random.default_rng(0)
    for _ in range(300):
        total = int(rng.integers(0, 40))
        fx = np.round(rng.normal(size=total), 1)
        failed = rng.random(total) < rng.choice([0.0, 0.3, 0.9, 1.0])
        fx[failed] = rng.choice([np.nan, np.inf, -np.inf], size=failed.sum())
        points = np.zeros((total, D.DIM)) if D.is_range(kind) else np.arange(total)
        history = D.new_history(kind)
        st = 0
        while st < total:
            en = min(total, st + int(rng.integers(0, 6)))
            history.write(fx[st:en], points[st:en])
            st = en
        numpy.testing.assert_array_equal(history.best_index, best_indices(fx))


@pytest.mark.parametrize("kind", D.MULTI)
def test_front_after_each_step(kind):
    history = D.new_history(kind)
    updated = []
    st = 0
    for N in D.STEPS:
        en = st + N
        history.write(D.FX_MULTI[st:en], D.inputs(kind)[st:en])
        front, front_num = history.export_pareto_front()
        numpy.testing.assert_array_equal(front_num, front_indices(D.FX_MULTI[0:en]))
        updated.append(history.pareto.front_updated)
        st = en
    # the last observation is dominated
    assert updated == [True, True, True, False]


@pytest.mark.parametrize("kind", D.KINDS)
def test_elapsed_times_of_one_point_per_step(kind):
    history = D.new_history(kind)
    fx = D.objective(kind)
    points = D.inputs(kind)
    for n in range(D.NUM_RUNS):
        t = fx[n : n + 1]
        if kind == "discrete":
            t = t.reshape(-1, 1)
        times = {name: [values[n]] for name, values in D.TIMES.items()}
        history.write(t, points[n : n + 1], **times)
    for name, values in D.TIMES.items():
        numpy.testing.assert_array_equal(getattr(history, name), values)

    # a copy, not the array of the history
    history.time_total[0] = -1.0
    assert history.time_total[0] == D.TIMES["time_total"][0]


@pytest.mark.parametrize("kind", D.KINDS)
def test_elapsed_times_default_to_zero(kind):
    history = written(kind, with_times=False)
    for name in D.TIMES:
        numpy.testing.assert_array_equal(getattr(history, name), np.zeros(D.NUM_RUNS))


@pytest.mark.parametrize("kind", D.KINDS)
def test_elapsed_times_of_several_points_per_step(kind):
    # one value per step, whatever the number of its points (#156, A-1)
    history = written(kind)
    for name, values in D.TIMES.items():
        numpy.testing.assert_array_equal(getattr(history, name), values)


@pytest.mark.parametrize("kind", D.KINDS)
def test_elapsed_time_of_a_step_is_that_of_its_first_observation(kind):
    # the policies give the same value for the observations of a step
    history = D.new_history(kind)
    history.write(D.objective(kind)[0:1], D.inputs(kind)[0:1], time_total=[1.0])
    history.write(
        D.objective(kind)[1:4], D.inputs(kind)[1:4], time_total=[2.0, 3.0, 4.0]
    )
    numpy.testing.assert_array_equal(history.time_total, [1.0, 2.0])


@pytest.mark.parametrize("kind", D.KINDS)
def test_elapsed_time_of_a_step_without_observations(kind):
    history = D.new_history(kind)
    fx = D.objective(kind)
    points = D.inputs(kind)
    as_t = (lambda t: t.reshape(-1, 1)) if kind == "discrete" else (lambda t: t)
    history.write(as_t(fx[0:2]), points[0:2], time_total=[3.0, 3.0])
    history.write(as_t(fx[0:0]), points[0:0], time_total=[])
    history.write(as_t(fx[2:3]), points[2:3], time_total=[5.0])
    history.write(as_t(fx[0:0]), points[0:0])
    assert history.num_runs == 4
    assert history.total_num_search == 3
    numpy.testing.assert_array_equal(history.time_total, [3.0, 0.0, 5.0, 0.0])


# ---------------------------------------------------------------------------
# the arguments of write


def state_of(history, kind):
    """What a write that is refused must leave as it is."""
    N = history.total_num_search
    M = history.num_runs
    state = [N, M, history.fx[0:N].copy(), recorded_inputs(history, kind).copy()]
    state.append(history.terminal_num_run[0:M].copy())
    state.extend(getattr(history, name) for name in D.TIMES)
    if D.is_multi(kind):
        state.extend(history.export_pareto_front())
    else:
        state.extend(history.export_all_sequence_best_fx())
    return state


def assert_same_state(history, kind, state):
    for now, before in zip(state_of(history, kind), state):
        numpy.testing.assert_array_equal(now, before)


@pytest.mark.parametrize("kind", D.SINGLE)
def test_single_objective_write_takes_a_vector_or_a_column(kind):
    # the discrete class took only the column, the range class only the vector
    for as_t in (lambda t: t, lambda t: t.reshape(-1, 1), lambda t: t.tolist()):
        history = D.new_history(kind)
        history.write(as_t(D.FX_SINGLE[0:3]), D.inputs(kind)[0:3])
        assert history.total_num_search == 3
        numpy.testing.assert_array_equal(history.fx[0:3], D.FX_SINGLE[0:3])
        numpy.testing.assert_array_equal(
            recorded_inputs(history, kind), D.inputs(kind)[0:3]
        )


@pytest.mark.parametrize("kind", D.SINGLE)
def test_single_objective_write_takes_one_observation(kind):
    # a value and a point, not arrays of them
    history = D.new_history(kind)
    history.write(1.5, D.inputs(kind)[0])
    history.write(np.array([2.5]), D.inputs(kind)[1].tolist())
    assert history.num_runs == 2
    assert history.total_num_search == 2
    numpy.testing.assert_array_equal(history.fx[0:2], [1.5, 2.5])
    numpy.testing.assert_array_equal(
        recorded_inputs(history, kind), D.inputs(kind)[0:2]
    )


@pytest.mark.parametrize("kind", D.SINGLE)
def test_single_objective_write_checks_the_shape_of_t(kind):
    history = written(kind, steps=D.STEPS[0:2])
    state = state_of(history, kind)
    for t in [np.zeros((2, 2)), np.zeros((1, 2)), np.zeros((2, 1, 1))]:
        with pytest.raises(ValueError, match="t must be N values"):
            history.write(t, D.inputs(kind)[0:2])
    assert_same_state(history, kind, state)


@pytest.mark.parametrize("kind", D.KINDS)
def test_write_checks_the_shape_of_the_points(kind):
    history = written(kind, steps=D.STEPS[0:2])
    state = state_of(history, kind)
    t = D.objective(kind)[0:2]
    if D.is_range(kind):
        # points of another dimension, and too many axes
        bad = [np.zeros((2, D.DIM + 1)), np.zeros(D.DIM + 1), np.zeros((2, 1, D.DIM))]
        match = "action_X must be"
    else:
        bad = [np.zeros((2, 1), dtype=int), np.zeros((1, 2), dtype=int)]
        match = "action must be"
    for points in bad:
        with pytest.raises(ValueError, match=match):
            history.write(t, points)
    assert_same_state(history, kind, state)


@pytest.mark.parametrize("kind", D.KINDS)
def test_write_checks_the_numbers_of_values_and_points(kind):
    # the range and the multi-objective classes recorded the one point twice
    history = written(kind, steps=D.STEPS[0:2])
    state = state_of(history, kind)
    t = D.objective(kind)
    points = D.inputs(kind)
    for num_t, num_points in [(2, 1), (1, 2), (3, 2), (0, 1), (1, 0)]:
        with pytest.raises(ValueError, match=f"{num_t} != {num_points}"):
            history.write(t[0:num_t], points[0:num_points])
    assert_same_state(history, kind, state)


@pytest.mark.parametrize("kind", D.KINDS)
def test_write_checks_the_elapsed_times(kind):
    history = written(kind, steps=D.STEPS[0:2])
    state = state_of(history, kind)
    t = D.objective(kind)[0:2]
    points = D.inputs(kind)[0:2]
    for name in D.TIMES:
        for values in (
            [1.0, 2.0, 3.0],
            np.zeros((2, 1)),
            np.zeros((1, 2)),
            [[1.0]],
            [],
        ):
            with pytest.raises(ValueError, match=name + " must have"):
                history.write(t, points, **{name: values})
        for values in ([None, 1.0], "12", ["1.0", "2.0"]):
            with pytest.raises(ValueError, match=name + " must be numbers"):
                history.write(t, points, **{name: values})
    # the counters used to be raised before the times were looked at
    assert_same_state(history, kind, state)

    # one value is that of the step
    history.write(t, points, time_total=7.0, time_get_action=[0.5])
    assert history.time_total[-1] == 7.0
    assert history.time_get_action[-1] == 0.5
    assert history.time_run_simulator[-1] == 0.0


@pytest.mark.parametrize("kind", D.KINDS)
def test_write_refuses_what_is_not_a_number(kind):
    # numpy would make NaN of None, numbers of strings and integers of floats
    history = written(kind, steps=D.STEPS[0:2])
    state = state_of(history, kind)
    t = D.objective(kind)[0:2]
    points = D.inputs(kind)[0:2]
    for bad in (None, [None, None], t.astype(str), t.astype(object), "1.5", t > 0):
        with pytest.raises(ValueError, match="t must be numbers"):
            history.write(bad, points)
    name = "action_X" if D.is_range(kind) else "action"
    for bad in (None, points.astype(str), points.astype(object), [None, None]):
        with pytest.raises(ValueError, match=name + " must be"):
            history.write(t, bad)
    if not D.is_range(kind):
        for bad in (points.astype(float), points + 0.7, points > 0):
            with pytest.raises(ValueError, match="action must be integers"):
                history.write(t, bad)
    assert_same_state(history, kind, state)


@pytest.mark.parametrize("kind", D.KINDS)
def test_write_takes_integers_as_objective_values(kind):
    t = np.array([[1, 5], [2, 2]]) if D.is_multi(kind) else np.array([3, -4])
    for values in (t, t.tolist(), t.astype(np.float32)):
        history = D.new_history(kind)
        history.write(values, D.inputs(kind)[0:2])
        assert history.fx.dtype == float
        numpy.testing.assert_array_equal(history.fx, t)
    if D.is_range(kind):
        history = D.new_history(kind)
        history.write(t, np.array([[1, 2], [3, 4]]))
        assert history.action_X.dtype == float
        numpy.testing.assert_array_equal(history.action_X, [[1.0, 2.0], [3.0, 4.0]])


def test_message_names_the_shape_that_was_given():
    history = physbo.search.range.History(dim=2)
    with pytest.raises(ValueError, match=r"its shape is \(3,\)"):
        history.write(np.zeros(1), np.zeros(3))
    with pytest.raises(ValueError, match=r"its shape is \(2, 1, 1\)"):
        history.write(np.zeros((2, 1, 1)), np.zeros((2, 2)))


@pytest.mark.parametrize("kind", D.MULTI)
def test_multi_write_takes_one_point_as_a_vector(kind):
    history = D.new_history(kind)
    history.write(D.FX_MULTI[0], D.inputs(kind)[0])
    history.write(D.FX_MULTI[1:3], D.inputs(kind)[1:3])
    assert history.num_runs == 2
    assert history.total_num_search == 3
    numpy.testing.assert_array_equal(history.fx[0:3], D.FX_MULTI[0:3])
    numpy.testing.assert_array_equal(
        recorded_inputs(history, kind), D.inputs(kind)[0:3]
    )


@pytest.mark.parametrize("kind", D.MULTI)
def test_multi_write_checks_the_number_of_objectives(kind):
    history = D.new_history(kind)
    with pytest.raises(ValueError, match="number of objectives"):
        history.write(np.zeros(3), D.inputs(kind)[0])
    with pytest.raises(ValueError, match="number of objectives"):
        history.write(np.zeros((2, 3)), D.inputs(kind)[0:2])
    with pytest.raises(ValueError, match="number of objectives"):
        history.write(np.zeros((2, 1, D.NUM_OBJECTIVES)), D.inputs(kind)[0:2])
    assert history.total_num_search == 0
    assert history.num_runs == 0


# ---------------------------------------------------------------------------
# the messages

SINGLE_MESSAGES = {
    # (kind, failed, number of steps written): the message of the last step
    ("discrete", False, 1): (
        "0001-th step: f(x) = 1.500000 (action=4)\n"
        "   current best f(x) = 1.500000 (best action=4) \n\n"
    ),
    ("discrete", False, 2): (
        "current best f(x) = 2.500000 (best action=7) \n"
        "list of simulation results\n"
        "f(x)=-0.500000 (action = 0)\n"
        "f(x)=2.500000 (action = 7)\n"
        "f(x)=2.500000 (action = 2)\n"
        "\n\n"
    ),
    ("discrete", False, 4): (
        "0007-th step: f(x) = 2.000000 (action=1)\n"
        "   current best f(x) = 2.500000 (best action=7) \n\n"
    ),
    ("discrete", True, 1): (
        "0001-th step: f(x) = nan (action=4)\n"
        "   current best f(x) = (no valid observation yet) \n\n"
    ),
    ("range", False, 1): (
        "0001-th step: f(x) = 1.500000 (action=[0.5 1. ])\n"
        "   current best f(x) = 1.500000 (best action=[0.5 1. ]) \n\n"
    ),
    ("range", False, 2): (
        "current best f(x) = 2.500000 (best action=[2. 0.])\n"
        "list of simulation results\n"
        "f(x)=-0.500000 (action = [ 0.25 -1.  ])\n"
        "f(x)=2.500000 (action = [2. 0.])\n"
        "f(x)=2.500000 (action = [-0.75   0.125])\n"
        "\n\n"
    ),
    ("range", False, 4): (
        "0007-th step: f(x) = 2.000000 (action=[-2.     0.375])\n"
        "   current best f(x) = 2.500000 (best action=[2. 0.]) \n\n"
    ),
    ("range", True, 1): (
        "0001-th step: f(x) = nan (action=[0.5 1. ])\n"
        "   current best f(x) = (no valid observation yet) \n\n"
    ),
}

#: how the multi-objective classes print the points of _history_data
MULTI_POINTS = {
    "discrete": ["(action = 4)", "(action = 0)", "(action = 7)", "(action = 2)"]
    + ["(action = 9)", "(action = 5)", "(action = 1)"],
    "range": ["(X = [0.5 1. ])", "(X = [ 0.25 -1.  ])", "(X = [2. 0.])"]
    + ["(X = [-0.75   0.125])", "(X = [1.5 1.5])", "(X = [0. 3.])"]
    + ["(X = [-2.     0.375])"],
}


def multi_messages(points):
    """The messages of the multi-objective classes, by (failed, number of
    steps written, disp_pareto_set)."""
    p = points
    return {
        (False, 1, False): (
            f"0001-th step: f(x) = [1. 5.] {p[0]}\n"
            "   Pareto set updated.\n"
            "   the number of Pareto frontiers = 1 \n\n"
        ),
        (False, 1, True): (
            f"0001-th step: f(x) = [1. 5.] {p[0]}\n"
            "   Pareto set updated.\n"
            "   current Pareto set = [[1. 5.]] (steps = [1]) \n\n"
        ),
        (False, 2, False): (
            "Pareto set updated.\n"
            "the number of Pareto frontiers = 3 \n\n"
            "list of simulation results\n"
            f"f(x) = [2. 2.] {p[1]}\n"
            f"f(x) = [3. 4.] {p[2]}\n"
            f"f(x) = [0. 6.] {p[3]}\n"
            "\n\n"
        ),
        (False, 2, True): (
            "Pareto set updated.\n"
            "current Pareto set = [[0. 6.]\n [1. 5.]\n [3. 4.]] (steps = [4 1 3]) \n\n"
            "list of simulation results\n"
            f"f(x) = [2. 2.] {p[1]}\n"
            f"f(x) = [3. 4.] {p[2]}\n"
            f"f(x) = [0. 6.] {p[3]}\n"
            "\n\n"
        ),
        # the last observation does not change the front
        (False, 4, False): f"0007-th step: f(x) = [2. 3.] {p[6]}\n",
        (False, 4, True): f"0007-th step: f(x) = [2. 3.] {p[6]}\n",
        (True, 2, True): (
            "Pareto set updated.\n"
            "current Pareto set = [[0. 6.]\n [1. 5.]\n [2. 2.]] (steps = [4 1 2]) \n\n"
            "list of simulation results\n"
            f"f(x) = [2. 2.] {p[1]}\n"
            f"f(x) = [nan  4.] {p[2]}\n"
            f"f(x) = [0. 6.] {p[3]}\n"
            "\n\n"
        ),
        (True, 4, True): (
            f"0007-th step: f(x) = [2. 3.] {p[6]}\n"
            "   Pareto set updated.\n"
            "   current Pareto set = [[0. 6.]\n [1. 5.]\n [2. 3.]\n [4. 1.]]"
            " (steps = [4 1 7 6]) \n\n"
        ),
    }


@pytest.mark.parametrize("case", sorted(SINGLE_MESSAGES))
def test_messages_of_the_single_objective_classes(case, capsys):
    kind, failed, num_steps = case
    history = written(kind, failed, steps=D.STEPS[0:num_steps])
    capsys.readouterr()
    history.show_search_results(D.STEPS[num_steps - 1])
    assert capsys.readouterr().out == SINGLE_MESSAGES[case]


@pytest.mark.parametrize("case", sorted(multi_messages(MULTI_POINTS["discrete"])))
@pytest.mark.parametrize("kind", D.MULTI)
def test_messages_of_the_multi_objective_classes(kind, case, capsys):
    failed, num_steps, disp_pareto_set = case
    points = MULTI_POINTS["range" if D.is_range(kind) else "discrete"]
    history = written(kind, failed, steps=D.STEPS[0:num_steps])
    capsys.readouterr()
    history.show_search_results_mo(
        D.STEPS[num_steps - 1], disp_pareto_set=disp_pareto_set
    )
    assert capsys.readouterr().out == multi_messages(points)[case]


@pytest.mark.parametrize("kind", D.KINDS)
def test_functions_of_utility_print_the_same(kind, capsys):
    history = written(kind)
    if D.is_multi(kind):
        history.show_search_results_mo(1, disp_pareto_set=True)
        expected = capsys.readouterr().out
        utility.show_search_results_mo(history, 1, disp_pareto_set=True)
    else:
        history.show_search_results(1)
        expected = capsys.readouterr().out
        utility.show_search_results(history, 1)
    assert expected != ""
    assert capsys.readouterr().out == expected


# ---------------------------------------------------------------------------
# save and load


def assert_times_after_load(history, kind, version=None):
    """The times are saved with the history. Before the classes had one file
    format, only the single-objective range class saved them (#156, A-4)."""
    for name, values in D.TIMES.items():
        if version is None or kind == "range":
            expected = values
        else:
            expected = np.zeros(D.NUM_RUNS)
        numpy.testing.assert_array_equal(getattr(history, name), expected)


@pytest.mark.parametrize("failed", FAILED)
@pytest.mark.parametrize("kind", D.KINDS)
def test_save_and_load(kind, failed, tmp_path):
    history = written(kind, failed)
    if D.is_multi(kind):
        history.pareto.set_reference_min(D.REFERENCE_MIN)
    file_name = str(tmp_path / D.file_name(kind))
    history.save(file_name)
    assert os.listdir(tmp_path) == [D.file_name(kind)]

    loaded = D.new_history(kind)
    loaded.load(file_name)
    assert_record(loaded, kind, failed)
    assert_summary(loaded, kind, failed)
    assert_times_after_load(loaded, kind)
    if D.is_multi(kind):
        assert isinstance(loaded.pareto, Pareto)
        numpy.testing.assert_array_equal(loaded.pareto.reference_min, D.REFERENCE_MIN)
        assert loaded.pareto.reference_max is None
    else:
        numpy.testing.assert_array_equal(
            loaded.best_index, best_indices(D.objective(kind, failed))
        )
    assert_same_pickled_state(loaded, history)


@pytest.mark.parametrize("kind", D.SINGLE)
def test_save_appends_the_suffix_of_numpy(kind, tmp_path):
    written(kind).save(str(tmp_path / "history"))
    assert os.listdir(tmp_path) == ["history.npz"]
    # load finds the file under the name given to save, and under its own
    for name in ("history", "history.npz"):
        loaded = D.new_history(kind)
        loaded.load(str(tmp_path / name))
        assert_record(loaded, kind)
    with pytest.raises(FileNotFoundError):
        D.new_history(kind).load(str(tmp_path / "another"))


@pytest.mark.parametrize("kind", D.MULTI)
def test_multi_save_keeps_the_name_of_the_file(kind, tmp_path):
    for name in ("history", "history.pkl", "history.npz"):
        written(kind).save(str(tmp_path / name))
        loaded = D.new_history(kind)
        loaded.load(str(tmp_path / name))
        assert_record(loaded, kind)
    assert sorted(os.listdir(tmp_path)) == ["history", "history.npz", "history.pkl"]
    with pytest.raises(FileNotFoundError):
        D.new_history(kind).load(str(tmp_path / "another"))


@pytest.mark.parametrize("kind", D.KINDS)
def test_save_and_load_take_a_path(kind, tmp_path):
    path = tmp_path / D.file_name(kind)
    history = written(kind)
    history.save(path)
    loaded = D.new_history(kind)
    loaded.load(path)
    assert_same_pickled_state(loaded, history)


@pytest.mark.parametrize("kind", D.SINGLE)
def test_single_objective_save_and_load_take_an_open_file(kind):
    history = written(kind)
    buffer = io.BytesIO()
    history.save(buffer)
    buffer.seek(0)
    loaded = D.new_history(kind)
    loaded.load(buffer)
    assert_same_pickled_state(loaded, history)


@pytest.mark.parametrize("kind", D.KINDS)
def test_load_replaces_what_the_history_holds(kind, tmp_path):
    # the elapsed times of the history that was in use stayed behind
    file_name = str(tmp_path / D.file_name(kind))
    saved = written(kind, steps=D.STEPS[0:2], with_times=False)
    saved.save(file_name)

    used, *_ = many_observations(kind, 200)
    if D.is_multi(kind):
        used.pareto.set_reference_min(D.REFERENCE_MIN)
    used.load(file_name)
    assert_same_pickled_state(used, saved)
    numpy.testing.assert_array_equal(used.time_total, [0.0, 0.0])
    if D.is_multi(kind):
        assert used.pareto.reference_min is None


def files_of_another_kind(kind, directory):
    """Files that the history of the kind must refuse, by what is wrong."""
    files = {}
    for other in D.KINDS:
        if D.is_range(other) != D.is_range(kind) or D.is_multi(other) != D.is_multi(
            kind
        ):
            files[other] = os.path.join(directory, "of_" + other)
            written(other).save(files[other])
            if not D.is_multi(other):
                files[other] += ".npz"
    # the same kind with another dimension or number of objectives
    cls = history_class(kind)
    if D.is_range(kind):
        kwargs = {"dim": D.DIM + 1}
        if D.is_multi(kind):
            kwargs["num_objectives"] = D.NUM_OBJECTIVES
        other = cls(**kwargs)
        t = D.objective(kind)[0:2]
        other.write(t, np.zeros((2, D.DIM + 1)))
        files["dim"] = os.path.join(directory, "of_another_dim.npz")
        other.save(files["dim"])
    if D.is_multi(kind):
        kwargs = {"num_objectives": D.NUM_OBJECTIVES + 1}
        if D.is_range(kind):
            kwargs["dim"] = D.DIM
        other = cls(**kwargs)
        other.write(np.zeros((2, D.NUM_OBJECTIVES + 1)), D.inputs(kind)[0:2])
        files["objectives"] = os.path.join(directory, "of_other_objectives.npz")
        other.save(files["objectives"])
    return files


@pytest.mark.parametrize("kind", D.KINDS)
def test_load_refuses_the_file_of_another_kind_of_history(kind, tmp_path):
    history = written(kind)
    state = state_of(history, kind)
    files = files_of_another_kind(kind, str(tmp_path))
    assert len(files) >= 4
    for what, file_name in files.items():
        with pytest.raises(ValueError, match="not the file of a history of this kind"):
            history.load(file_name)
        assert_same_state(history, kind, state)


def saved_entries(kind, directory):
    """The entries of the file of a history of the kind, to be altered."""
    history = written(kind)
    if D.is_multi(kind):
        history.pareto.set_reference_min(D.REFERENCE_MIN)
    file_name = os.path.join(directory, "entries.npz")
    history.save(file_name)
    with np.load(file_name) as archive:
        return dict(archive)


def inconsistent_entries(kind, entries):
    """Files with the entries and shapes of a history of the kind that are
    not one all the same, by what is wrong with them."""
    column = "action_X" if D.is_range(kind) else "chosen_actions"
    wrong = {
        "steps beyond the observations": {"terminal_num_run": [1, 4, 6, 50]},
        "steps that go back": {"terminal_num_run": [1, 4, 2, 7]},
        "a negative step": {"terminal_num_run": [-1, 4, 6, 7]},
        "steps that stop early": {"terminal_num_run": [1, 2, 3, 4]},
        "fewer steps than counted": {"terminal_num_run": [1, 7]},
        "values that are strings": {"fx": entries["fx"].astype(str)},
        "values that are complex": {"fx": entries["fx"].astype(complex)},
        "points that are strings": {column: entries[column].astype(str)},
        "a counter that is an array": {"total_num_search": [7, 7]},
        "times that are strings": {"time_total": entries["time_total"].astype(str)},
        "times of the steps": {"time_total": np.zeros(D.NUM_RUNS)},
    }
    if not D.is_range(kind):
        wrong["indexes that are floats"] = {column: entries[column] + 0.7}
    if D.is_multi(kind):
        wrong["a reference point without its flag"] = {"reference_min_estimated": None}
        wrong["a reference point of strings"] = {"reference_min": ["a", "b"]}
        wrong["a reference point of 3 values"] = {"reference_min": [0.0, 0.0, 0.0]}
        wrong["a flag that is an array"] = {"reference_min_estimated": [True, False]}
    files = {}
    for what, changes in wrong.items():
        files[what] = dict(entries)
        for name, value in changes.items():
            if value is None:
                del files[what][name]
            else:
                files[what][name] = np.asarray(value)
    return files


@pytest.mark.parametrize("kind", D.KINDS)
def test_load_refuses_a_file_that_is_not_consistent(kind, tmp_path):
    history, *_ = many_observations(kind, 30)
    if D.is_multi(kind):
        history.pareto.set_reference_max([90.0, 90.0])
    state = state_of(history, kind)
    files = inconsistent_entries(kind, saved_entries(kind, str(tmp_path)))
    for what, entries in files.items():
        file_name = str(tmp_path / "wrong.npz")
        np.savez(file_name, **entries)
        with pytest.raises(ValueError, match="wrong.npz is not the file of a history"):
            history.load(file_name)
        # nothing of the file has been taken
        assert_same_state(history, kind, state)
        if D.is_multi(kind):
            numpy.testing.assert_array_equal(history.pareto.reference_max, [90.0, 90.0])
            assert history.pareto.reference_min is None


@pytest.mark.parametrize("kind", D.KINDS)
def test_load_refuses_what_is_not_an_archive(kind, tmp_path):
    history = written(kind)
    state = state_of(history, kind)
    array = str(tmp_path / "array.npy")
    np.save(array, np.zeros(3))
    with pytest.raises(
        ValueError, match="array.npy is n(ot|either) an archive of numpy"
    ):
        history.load(array)
    empty = str(tmp_path / "empty")
    open(empty, "wb").close()
    with pytest.raises(ValueError, match="empty is empty$"):
        history.load(empty)
    text = str(tmp_path / "text")
    with open(text, "w") as f:
        f.write("not a history\n")
    with pytest.raises(ValueError, match="text is n(ot|either) an archive of numpy"):
        history.load(text)
    pickled = str(tmp_path / "list.pkl")
    with open(pickled, "wb") as f:
        pickle.dump([1, 2, 3], f)
    with pytest.raises(ValueError, match="list.pkl is not"):
        history.load(pickled)
    assert_same_state(history, kind, state)


def damaged_archives(kind, directory):
    """The file of a history of the kind, damaged in several ways: the
    content of the files, by what was done to them."""
    good = os.path.join(directory, "good.npz")
    history = written(kind)
    with open(good, "wb") as f:
        # (the multi-objective classes write to a name as it is)
        np.savez_compressed(f, **history._saved_arrays())
    with open(good, "rb") as f:
        content = f.read()
    # stored without compression, so that one byte of an array can be changed
    stored = io.BytesIO()
    np.savez(stored, **history._saved_arrays())
    changed = bytearray(stored.getvalue())
    start, size = _array_in_archive(bytes(changed), "fx.npy", history.fx)
    changed[start + size // 2] ^= 0xFF

    # the record of the first entry in the directory at the end of the
    # archive: its flags are 8 bytes in, its compression method 10
    record = content.index(b"PK\x01\x02")
    encrypted = bytearray(content)
    encrypted[record + 8] ^= 0x01
    method = bytearray(content)
    method[record + 10] ^= 0x63
    return {
        "cut in the middle": content[0 : len(content) // 2],
        "cut by a few bytes": content[0:-5],
        "only its first bytes": content[0:4],
        "a byte of an array changed": bytes(changed),
        "an entry marked as encrypted": bytes(encrypted),
        "an entry with an unknown compression method": bytes(method),
        "something else that starts like one": b"PK\x03\x04 and nothing of the kind",
    }


def _array_in_archive(content, name, array):
    """Where the bytes of ``array`` are in an archive written by numpy.savez
    (without compression) under ``name``: their offset and their number."""
    # the first occurrence of the name is in the header of the entry, which
    # ends with the lengths of the name and of the extra field before it
    at = content.index(name.encode())
    name_length, extra_length = struct.unpack("<HH", content[at - 4 : at])
    npy = at + name_length + extra_length
    assert content[npy : npy + 6] == b"\x93NUMPY"
    # the header of the array: its length is 2 bytes in version 1, else 4
    if content[npy + 6] == 1:
        start = npy + 10 + struct.unpack("<H", content[npy + 8 : npy + 10])[0]
    else:
        start = npy + 12 + struct.unpack("<I", content[npy + 8 : npy + 12])[0]
    size = array.nbytes
    assert size > 0
    assert content[start : start + size] == array.tobytes()
    return start, size


def test_damaged_archives_fail_in_different_ways(tmp_path):
    # what load has to bring to one error: the damages are of different
    # kinds for zipfile and numpy
    errors = set()
    for content in damaged_archives("discrete", str(tmp_path)).values():
        try:
            with np.load(io.BytesIO(content)) as archive:
                for name in archive.files:
                    archive[name]
        except Exception as error:
            errors.add(type(error))
    assert {zipfile.BadZipFile, RuntimeError, NotImplementedError} <= errors


@pytest.mark.parametrize("as_open_file", [False, True])
@pytest.mark.parametrize("kind", D.KINDS)
def test_load_refuses_a_damaged_archive(kind, as_open_file, tmp_path):
    # numpy, zipfile and zlib raise errors of their own for these
    history, *_ = many_observations(kind, 30)
    state = state_of(history, kind)
    file_name = str(tmp_path / "damaged.npz")
    for what, content in damaged_archives(kind, str(tmp_path)).items():
        with open(file_name, "wb") as f:
            f.write(content)
        with pytest.raises(ValueError, match="damaged.npz.* is a damaged archive"):
            if as_open_file:
                with open(file_name, "rb") as f:
                    history.load(f)
            else:
                history.load(file_name)
        assert_same_state(history, kind, state)


@pytest.mark.parametrize("kind", D.KINDS)
def test_load_refuses_a_zip_file_of_something_else(kind, tmp_path):
    # a sound archive, which numpy opens, without the entries of a history
    history = written(kind)
    state = state_of(history, kind)
    file_name = str(tmp_path / "other.zip")
    with zipfile.ZipFile(file_name, "w") as archive:
        archive.writestr("readme.txt", "not a history")
        archive.writestr("fx.npy", b"not an array either")
    with pytest.raises(ValueError, match="other.zip is not the file of a history"):
        history.load(file_name)
    assert_same_state(history, kind, state)


@pytest.mark.parametrize("kind", D.KINDS)
def test_load_closes_a_file_it_cannot_read(kind, tmp_path):
    # numpy leaves a file open that it was given by name and cannot read
    file_name = str(tmp_path / "damaged.npz")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for content in damaged_archives(kind, str(tmp_path)).values():
            with open(file_name, "wb") as f:
                f.write(content)
            with pytest.raises(ValueError):
                D.new_history(kind).load(file_name)
            gc.collect()
            # (an open file cannot be removed on Windows)
            os.remove(file_name)
    assert not [w for w in caught if issubclass(w.category, ResourceWarning)]


@pytest.mark.parametrize("kind", D.KINDS)
def test_load_of_a_file_that_cannot_be_opened(kind, tmp_path):
    # these errors already name the file and say what is wrong
    with pytest.raises(FileNotFoundError):
        D.new_history(kind).load(str(tmp_path / "missing.npz"))
    with pytest.raises(OSError):
        D.new_history(kind).load(str(tmp_path))


@pytest.mark.parametrize("kind", D.KINDS)
def test_load_from_an_open_file_that_is_not_an_archive(kind, tmp_path):
    history = written(kind)
    state = state_of(history, kind)
    for content in (b"not a history\n", pickle.dumps({"num_runs": 0})):
        with pytest.raises(
            ValueError, match="^the open file is not an archive of numpy"
        ):
            history.load(io.BytesIO(content))
    assert_same_state(history, kind, state)


@pytest.mark.parametrize("kind", D.KINDS)
def test_messages_of_load_name_an_open_file(kind, tmp_path):
    history = written(kind)
    state = state_of(history, kind)

    # a file with a name is called by it, not by how Python prints the object
    text = str(tmp_path / "text.txt")
    with open(text, "w") as f:
        f.write("not a history\n")
    with open(text, "rb") as f:
        with pytest.raises(ValueError) as refused:
            history.load(f)
    assert str(refused.value).startswith(text + " is not an archive of numpy")
    assert "<_io" not in str(refused.value)

    # one without a name, for each kind of refusal
    other = io.BytesIO()
    with zipfile.ZipFile(other, "w") as archive:
        archive.writestr("readme.txt", "not a history")
    damaged = damaged_archives(kind, str(tmp_path))["cut by a few bytes"]
    for content, message in [
        (b"not a history\n", "the open file is not an archive of numpy"),
        (damaged, "the open file is a damaged archive of numpy"),
        (other.getvalue(), "the open file is not the file of a history"),
    ]:
        with pytest.raises(ValueError, match="^" + message):
            history.load(io.BytesIO(content))
    assert_same_state(history, kind, state)


@pytest.mark.parametrize("kind", D.KINDS)
def test_load_from_an_open_file_at_its_end(kind):
    # a buffer that was just written holds a sound archive, and stands at
    # its end
    history = written(kind)
    buffer = io.BytesIO()
    if D.is_multi(kind):
        history.save(buffer)
    else:
        np.savez_compressed(buffer, **history._saved_arrays())
    loaded = D.new_history(kind)
    with pytest.raises(ValueError, match=r"read to its end \(call seek\(0\)"):
        loaded.load(buffer)
    assert loaded.total_num_search == 0
    buffer.seek(0)
    loaded.load(buffer)
    assert_same_pickled_state(loaded, history)

    with pytest.raises(ValueError, match="^the open file is empty"):
        D.new_history(kind).load(io.BytesIO(b""))

    # a file that is read from where it stands
    buffer = io.BytesIO()
    buffer.write(b"something before the archive")
    start = buffer.tell()
    if D.is_multi(kind):
        history.save(buffer)
    else:
        np.savez_compressed(buffer, **history._saved_arrays())
    buffer.seek(start)
    loaded = D.new_history(kind)
    loaded.load(buffer)
    assert_same_pickled_state(loaded, history)


@pytest.mark.parametrize("kind", D.KINDS)
def test_load_gives_the_arrays_their_types(kind, tmp_path):
    entries = saved_entries(kind, str(tmp_path))
    column = "action_X" if D.is_range(kind) else "chosen_actions"
    entries["fx"] = np.round(entries["fx"]).astype(np.int32)
    entries["terminal_num_run"] = entries["terminal_num_run"].astype(np.int16)
    entries["time_total"] = entries["time_total"].astype(np.float32)
    if D.is_range(kind):
        entries[column] = np.round(entries[column]).astype(np.int32)
    else:
        entries[column] = entries[column].astype(np.int16)
    file_name = str(tmp_path / "typed.npz")
    np.savez(file_name, **entries)

    history = D.new_history(kind)
    history.load(file_name)
    assert history.fx.dtype == float
    assert history.terminal_num_run.dtype == int
    assert recorded_inputs(history, kind).dtype == (float if D.is_range(kind) else int)
    assert history.time_total.dtype == float
    numpy.testing.assert_array_equal(history.fx, np.round(D.objective(kind)))
    numpy.testing.assert_array_equal(history.time_total, D.TIMES["time_total"])
    # and it goes on
    history.write(D.objective(kind)[0:2], D.inputs(kind)[0:2])
    assert history.total_num_search == D.TOTAL + 2


@pytest.mark.parametrize("kind", D.KINDS)
def test_names_of_the_file_that_load_takes(kind, tmp_path):
    history = written(kind)
    name = tmp_path / "history"
    history.save(name)
    saved = "history" if D.is_multi(kind) else "history.npz"
    assert os.listdir(tmp_path) == [saved]

    # a path, a string and bytes, as given to save
    for file_name in (name, str(name), os.fsencode(str(name))):
        loaded = D.new_history(kind)
        loaded.load(file_name)
        assert_same_pickled_state(loaded, history)

    if not D.is_multi(kind):
        # a directory of the name does not hide the file
        os.mkdir(tmp_path / "other")
        history.save(tmp_path / "other.npz")
        loaded = D.new_history(kind)
        loaded.load(tmp_path / "other")
        assert_same_pickled_state(loaded, history)

        # a file of the very name comes first
        longer = written(kind)
        longer.write(D.objective(kind)[0:1], D.inputs(kind)[0:1])
        with open(tmp_path / "history", "wb") as f:
            longer.save(f)
        loaded = D.new_history(kind)
        loaded.load(name)
        assert loaded.total_num_search == D.TOTAL + 1


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("kind", D.MULTI)
def test_pickles_of_earlier_versions_by_other_names(kind, version):
    pytest.importorskip("numpy._core")
    file_name = os.path.join(DATA, version, D.file_name(kind))
    for name in (pathlib.Path(file_name), os.fsencode(file_name)):
        history = D.new_history(kind)
        history.load(name)
        assert_record(history, kind)
        assert_summary(history, kind)


@pytest.mark.parametrize("kind", D.MULTI)
def test_multi_save_and_load_take_an_open_file(kind):
    history = written(kind)
    history.pareto.set_reference_min(D.REFERENCE_MIN)
    buffer = io.BytesIO()
    history.save(buffer)
    buffer.seek(0)
    loaded = D.new_history(kind)
    loaded.load(buffer)
    assert_same_pickled_state(loaded, history)
    numpy.testing.assert_array_equal(loaded.pareto.reference_min, D.REFERENCE_MIN)


def _count_unpickling():
    Unpickled.times += 1
    return {"num_runs": 0, "total_num_search": 0}


class Unpickled:
    """Counts how often a pickle of it is loaded."""

    times = 0

    def __reduce__(self):
        return (_count_unpickling, ())


@pytest.mark.parametrize("kind", D.SINGLE)
def test_single_objective_load_does_not_unpickle(kind, tmp_path):
    # only the multi-objective classes ever saved pickles
    file_name = str(tmp_path / "pickled")
    with open(file_name, "wb") as f:
        pickle.dump(Unpickled(), f)
    Unpickled.times = 0
    with pytest.raises(ValueError, match="pickled is not an archive of numpy"):
        D.new_history(kind).load(file_name)
    assert Unpickled.times == 0
    with open(file_name, "rb") as f:
        pickle.load(f)
    assert Unpickled.times == 1


@pytest.mark.parametrize("kind", D.MULTI)
def test_reference_points_are_saved(kind, tmp_path):
    file_name = str(tmp_path / "history")

    def reloaded(history):
        history.save(file_name)
        loaded = D.new_history(kind)
        loaded.load(file_name)
        return loaded

    # none
    loaded = reloaded(written(kind))
    assert loaded.pareto.reference_min is None
    assert loaded.pareto.reference_max is None

    # one estimated from the front, one given
    history = written(kind)
    history.pareto.set_reference_min()
    history.pareto.set_reference_max([50.0, 60.0])
    loaded = reloaded(history)
    numpy.testing.assert_array_equal(
        loaded.pareto.reference_min, history.pareto.reference_min
    )
    assert loaded.pareto.reference_min.shape == history.pareto.reference_min.shape
    numpy.testing.assert_array_equal(loaded.pareto.reference_max, [50.0, 60.0])

    # an estimated one follows the front, a given one stays: a point beyond
    # both, in the loaded history as in the one it was saved from
    beyond = np.array([[-100.0, 100.0]])
    for h in (history, loaded):
        h.write(beyond, D.inputs(kind)[0:1])
        with pytest.warns(RuntimeWarning, match="reference_max"):
            h.pareto.prepare_reference_points()
    assert np.all(history.pareto.reference_min <= beyond)
    numpy.testing.assert_array_equal(
        loaded.pareto.reference_min, history.pareto.reference_min
    )
    numpy.testing.assert_array_equal(loaded.pareto.reference_max, [50.0, 60.0])


@pytest.mark.parametrize("kind", D.KINDS)
def test_a_loaded_history_goes_on(kind, tmp_path):
    history = written(kind, steps=D.STEPS[0:2])
    file_name = str(tmp_path / D.file_name(kind))
    history.save(file_name)
    loaded = D.new_history(kind)
    loaded.load(file_name)

    # the remaining steps
    st = sum(D.STEPS[0:2])
    for N in D.STEPS[2:]:
        en = st + N
        t = D.objective(kind)[st:en]
        if kind == "discrete":
            t = t.reshape(-1, 1)
        loaded.write(t, D.inputs(kind)[st:en])
        st = en
    assert_record(loaded, kind)
    assert_summary(loaded, kind)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("kind", D.KINDS)
def test_files_of_earlier_versions(kind, version):
    if D.is_multi(kind):
        # the files hold arrays pickled by numpy 2
        pytest.importorskip("numpy._core")
    history = D.new_history(kind)
    history.load(os.path.join(DATA, version, D.file_name(kind)))
    assert_record(history, kind)
    assert_summary(history, kind)
    assert_times_after_load(history, kind, version)
    if D.is_multi(kind):
        numpy.testing.assert_array_equal(history.pareto.reference_min, D.REFERENCE_MIN)
        assert history.pareto.reference_max is None

    # and it goes on: a point that is better than all
    best = np.full((1, D.NUM_OBJECTIVES), 10.0)
    if D.is_multi(kind):
        history.write(best, D.inputs(kind)[0:1])
        front, front_num = history.export_pareto_front()
        numpy.testing.assert_array_equal(front, best)
        numpy.testing.assert_array_equal(front_num, [D.TOTAL])
    else:
        t = best[:, 0]
        history.write(
            t.reshape(-1, 1) if kind == "discrete" else t, D.inputs(kind)[0:1]
        )
        best_fx, _ = history.export_all_sequence_best_fx()
        assert best_fx[-1] == 10.0
    assert history.total_num_search == D.TOTAL + 1
    assert history.num_runs == D.NUM_RUNS + 1


# ---------------------------------------------------------------------------
# copies


@pytest.mark.parametrize(
    "duplicate", [copy.deepcopy, lambda h: pickle.loads(pickle.dumps(h))]
)
@pytest.mark.parametrize("kind", D.KINDS)
def test_copies_are_independent(kind, duplicate):
    history = written(kind, steps=D.STEPS[0:3])
    clone = duplicate(history)
    assert type(clone) is type(history)

    # the last step, to the copy only
    st = sum(D.STEPS[0:3])
    t = D.objective(kind)[st:]
    if kind == "discrete":
        t = t.reshape(-1, 1)
    times = {name: [values[-1]] for name, values in D.TIMES.items()}
    clone.write(t, D.inputs(kind)[st:], **times)
    assert_record(clone, kind)
    assert_summary(clone, kind)
    assert history.total_num_search == st
    assert history.num_runs == 3
    if D.is_multi(kind):
        _, front_num = history.export_pareto_front()
        numpy.testing.assert_array_equal(front_num, front_indices(D.FX_MULTI[0:st]))


# ---------------------------------------------------------------------------
# what a change of the classes must keep


@pytest.mark.parametrize("kind", D.KINDS)
def test_signature_of_write(kind):
    names = list(inspect.signature(history_class(kind).write).parameters)
    points = "action_X" if D.is_range(kind) else "action"
    assert names == ["self", "t", points] + list(D.TIMES)


@pytest.mark.parametrize("kind", D.KINDS)
def test_entries_of_the_saved_file(kind, tmp_path):
    file_name = str(tmp_path / D.file_name(kind))
    history = written(kind)
    if D.is_multi(kind):
        history.pareto.set_reference_min(D.REFERENCE_MIN)
        history.pareto.set_reference_max()
    history.save(file_name)

    # an archive of numpy, without pickles, for all classes
    with np.load(file_name, allow_pickle=False) as archive:
        data = dict(archive)
    expected = {"num_runs", "total_num_search", "fx", "terminal_num_run"}
    expected.add("action_X" if D.is_range(kind) else "chosen_actions")
    expected |= set(D.TIMES)
    if D.is_multi(kind):
        expected |= {"reference_min", "reference_min_estimated"}
        expected |= {"reference_max", "reference_max_estimated"}
        numpy.testing.assert_array_equal(data["reference_min"], D.REFERENCE_MIN)
        assert not data["reference_min_estimated"]
        assert data["reference_max_estimated"]
    else:
        expected.add("best_index")
        numpy.testing.assert_array_equal(
            data["best_index"], best_indices(D.objective(kind))
        )
    assert set(data) == expected
    assert int(data["num_runs"]) == D.NUM_RUNS
    assert int(data["total_num_search"]) == D.TOTAL
    numpy.testing.assert_array_equal(data["fx"], D.objective(kind))
    numpy.testing.assert_array_equal(data["terminal_num_run"], D.TERMINAL)
    column = "action_X" if D.is_range(kind) else "chosen_actions"
    numpy.testing.assert_array_equal(data[column], D.inputs(kind))
    # the times, per observation
    for name, values in D.TIMES.items():
        numpy.testing.assert_array_equal(data[name], np.repeat(values, D.STEPS))


@pytest.mark.parametrize("kind", D.SINGLE)
def test_message_when_the_last_observation_is_the_best(kind, capsys):
    history = D.new_history(kind)
    for n, value in enumerate([1.0, 3.0]):
        t = np.array([value])
        history.write(
            t.reshape(-1, 1) if kind == "discrete" else t, D.inputs(kind)[n : n + 1]
        )
    capsys.readouterr()
    history.show_search_results(1)
    point = "[ 0.25 -1.  ]" if kind == "range" else "0"
    assert capsys.readouterr().out == (
        f"0002-th step: f(x) = 3.000000 (action={point})\n"
        f"   current best f(x) = 3.000000 (best action={point}) \n\n"
    )


# ---------------------------------------------------------------------------
# the arrays have the length of the data, and no limit (#156, A-2, B-4)


@pytest.mark.parametrize("failed", FAILED)
@pytest.mark.parametrize("kind", D.KINDS)
def test_arrays_have_the_length_of_the_data(kind, failed):
    history = written(kind, failed)
    fx = D.objective(kind, failed)
    assert history.fx.shape == fx.shape
    assert recorded_inputs(history, kind).shape == D.inputs(kind).shape
    assert history.terminal_num_run.shape == (D.NUM_RUNS,)
    numpy.testing.assert_array_equal(history.fx, fx)
    numpy.testing.assert_array_equal(history.terminal_num_run, D.TERMINAL)
    points = history.action_X if D.is_range(kind) else history.chosen_actions
    numpy.testing.assert_array_equal(points, D.inputs(kind))
    # no padding: the last entry is the last observation
    numpy.testing.assert_array_equal(history.fx[-1], fx[-1])
    if not D.is_multi(kind):
        assert history.best_index.shape == (D.TOTAL,)
        if not failed:
            assert history.fx.max() == fx.max()
            assert history.fx.min() == fx.min() < 0.0

    empty = D.new_history(kind)
    assert len(empty.fx) == 0
    assert len(empty.terminal_num_run) == 0
    assert len(recorded_inputs(empty, kind)) == 0


@pytest.mark.parametrize("kind", D.KINDS)
def test_arrays_can_be_written_to(kind):
    history = written(kind)
    # an entry
    history.fx[0] = -7.0
    assert np.all(history.fx[0] == -7.0)
    # all of them; the array is not replaced, its entries are assigned
    history.fx = D.objective(kind)
    assert_record(history, kind)
    history.terminal_num_run = D.TERMINAL
    assert_record(history, kind)
    with pytest.raises(ValueError):
        history.fx = np.zeros(D.TOTAL + 1)
    assert history.total_num_search == D.TOTAL
    if not D.is_multi(kind):
        history.best_index[0:2] = 0
        numpy.testing.assert_array_equal(history.best_index[0:2], [0, 0])


def many_observations(kind, total, seed=0):
    """Random steps of one to nine points up to ``total`` observations, with
    the values and points that were written."""
    rng = np.random.default_rng(seed)
    if D.is_multi(kind):
        fx = np.round(rng.normal(size=(total, D.NUM_OBJECTIVES)), 2)
    else:
        fx = np.round(rng.normal(size=total), 2)
    if D.is_range(kind):
        points = rng.normal(size=(total, D.DIM))
    else:
        points = rng.integers(0, 10**6, size=total)
    history = D.new_history(kind)
    terminal = []
    st = 0
    while st < total:
        en = min(total, st + int(rng.integers(1, 10)))
        history.write(fx[st:en], points[st:en], time_total=float(len(terminal)))
        terminal.append(en)
        st = en
    return history, fx, points, np.array(terminal)


@pytest.mark.parametrize("kind", D.KINDS)
def test_storage_grows(kind):
    total = 1500
    history, fx, points, terminal = many_observations(kind, total)
    assert history.total_num_search == total
    assert history.num_runs == len(terminal)
    numpy.testing.assert_array_equal(history.fx, fx)
    numpy.testing.assert_array_equal(recorded_inputs(history, kind), points)
    numpy.testing.assert_array_equal(history.terminal_num_run, terminal)
    numpy.testing.assert_array_equal(history.time_total, np.arange(len(terminal)))
    if D.is_multi(kind):
        front, front_num = history.export_pareto_front()
        numpy.testing.assert_array_equal(np.sort(front_num), np.sort(front_indices(fx)))
        numpy.testing.assert_array_equal(front, fx[front_num])
    else:
        best = best_indices(fx)
        numpy.testing.assert_array_equal(history.best_index, best)
        best_fx, best_points = history.export_all_sequence_best_fx()
        numpy.testing.assert_array_equal(best_fx, fx[best])
        numpy.testing.assert_array_equal(best_points, points[best])
        step_fx, _ = history.export_sequence_best_fx()
        numpy.testing.assert_array_equal(step_fx, fx[best][terminal - 1])


@pytest.mark.parametrize("kind", D.SINGLE)
def test_more_than_30000_observations(kind):
    # the arrays had 30,000 entries, and writing beyond them failed in
    # different ways or dropped the observation
    total = 30000
    t = np.arange(total, dtype=float)
    points = np.zeros((total, D.DIM)) if D.is_range(kind) else np.arange(total)
    history = D.new_history(kind)
    history.write(t, points)
    history.write(np.array([-1.0]), points[0:1])
    history.write(np.array([total + 1.0, 0.0]), points[0:2])
    assert history.total_num_search == total + 3
    assert history.num_runs == 3
    assert len(history.fx) == total + 3
    numpy.testing.assert_array_equal(history.fx[-3:], [-1.0, total + 1.0, 0.0])
    best_fx, _ = history.export_sequence_best_fx()
    numpy.testing.assert_array_equal(best_fx, [total - 1.0, total - 1.0, total + 1.0])


@pytest.mark.parametrize("kind", D.MULTI)
def test_more_than_30000_observations_of_several_objectives(kind):
    # on a line where every observation dominates the one before
    total = 30000
    t = np.arange(total, dtype=float)[:, None] * np.ones(D.NUM_OBJECTIVES)
    points = np.zeros((total, D.DIM)) if D.is_range(kind) else np.arange(total)
    history = D.new_history(kind)
    history.write(t, points)
    # these used to be dropped without notice
    history.write(t[-1] + 1.0, points[0])
    history.write(t[0:2] - 1.0, points[0:2])
    assert history.total_num_search == total + 3
    assert len(history.fx) == total + 3
    front, front_num = history.export_pareto_front()
    numpy.testing.assert_array_equal(front, [t[-1] + 1.0])
    numpy.testing.assert_array_equal(front_num, [total])


@pytest.mark.parametrize("kind", D.SINGLE)
def test_best_of_the_steps_when_the_first_ones_are_empty(kind):
    history = D.new_history(kind)
    none = D.objective(kind)[0:0]
    history.write(none, D.inputs(kind)[0:0])
    history.write(none, D.inputs(kind)[0:0])
    history.write(D.objective(kind)[0:2], D.inputs(kind)[0:2])
    best_fx, best_points = history.export_sequence_best_fx()
    numpy.testing.assert_array_equal(best_fx, [np.nan, np.nan, 1.5])
    assert np.all(best_points[2] == D.inputs(kind)[0])
    if D.is_range(kind):
        assert np.all(np.isnan(best_points[0:2]))
    else:
        numpy.testing.assert_array_equal(best_points[0:2], [-1, -1])


@pytest.mark.parametrize("kind", D.KINDS)
def test_messages_of_more_observations_than_there_are(kind, capsys):
    def show(history, N):
        capsys.readouterr()
        if D.is_multi(kind):
            history.show_search_results_mo(N)
        else:
            history.show_search_results(N)
        return capsys.readouterr().out

    history = written(kind, steps=D.STEPS[0:2])
    assert show(history, 100) == show(history, history.total_num_search)
    assert show(history, 100).count("f(x)") >= history.total_num_search

    empty = show(D.new_history(kind), 1)
    assert "list of simulation results" in empty
    assert "step" not in empty
    if not D.is_multi(kind):
        assert "(no valid observation yet)" in empty


def assert_same_pickled_state(history, other):
    """The two histories pickle to the same state."""
    state = history.__getstate__()
    other_state = other.__getstate__()
    assert set(state) == set(other_state)
    for name, value in state.items():
        if isinstance(value, Pareto):
            numpy.testing.assert_array_equal(value.front, other_state[name].front)
            numpy.testing.assert_array_equal(
                value.front_num, other_state[name].front_num
            )
            assert value.num_compared == other_state[name].num_compared
        elif isinstance(value, np.ndarray):
            assert value.dtype == other_state[name].dtype
            numpy.testing.assert_array_equal(value, other_state[name])
        else:
            assert value == other_state[name]


@pytest.mark.parametrize("kind", D.KINDS)
def test_pickle_holds_the_used_part_of_the_storage(kind):
    assert len(pickle.dumps(D.new_history(kind))) < 2500

    # whatever room the history has
    total = 100
    history, *_ = many_observations(kind, total)
    assert len(history._fx) > total
    state = history.__getstate__()
    for name in history._per_observation:
        assert len(state[name]) == total
    assert len(state["_terminal"]) == history.num_runs

    for duplicate in (copy.deepcopy, lambda h: pickle.loads(pickle.dumps(h))):
        clone = duplicate(history)
        assert len(clone._fx) == total
        assert_same_pickled_state(clone, history)
        assert pickle.dumps(clone) == pickle.dumps(history)


#: the number of rows of the arrays before the storage grew
ROOM = 30000


class PickledEarlier:
    """Pickles as a history did when its arrays had 30,000 rows and were
    attributes under their public names.

    With ``before_the_common_base`` the state is that of the classes before
    they shared their base: the single-objective ones had the arrays of the
    elapsed times as time_total_ and so on, and the discrete one had no
    best_index.
    """

    def __init__(self, history, kind, before_the_common_base):
        def padded(array, fill=0):
            out = np.full((ROOM,) + array.shape[1:], fill, dtype=array.dtype)
            out[0 : len(array)] = array
            return out

        self.cls = type(history)
        # the counters, dim, num_objectives and pareto
        self.state = {k: v for k, v in vars(history).items() if k[0] != "_"}
        self.state["fx"] = padded(history.fx)
        column = "action_X" if D.is_range(kind) else "chosen_actions"
        self.state[column] = padded(recorded_inputs(history, kind))
        self.state["terminal_num_run"] = padded(history.terminal_num_run)
        single = not D.is_multi(kind)
        for name in D.TIMES:
            earlier = name + "_" if single and before_the_common_base else "_" + name
            times = getattr(history, "_" + name)[0 : history.total_num_search]
            self.state[earlier] = padded(times)
        if single and not (before_the_common_base and kind == "discrete"):
            self.state["best_index"] = padded(history.best_index, fill=-1)

    def __reduce__(self):
        # an instance made without __init__, then given the state
        return (copyreg._reconstructor, (self.cls, object, None), self.state)


@pytest.mark.parametrize("kind", D.MULTI)
def test_front_of_a_history_pickled_by_an_earlier_version(kind):
    # the front is made again, as load does: one of a version that did not
    # know failed observations may hold them
    history = written(kind, failed=True)
    pickled = PickledEarlier(history, kind, before_the_common_base=True)
    stale = copy.deepcopy(history.pareto)
    stale.front = D.FX_MULTI_FAILED[[3, 0, 2, 5]]
    stale.front_num = np.array([3, 0, 2, 5])
    stale.set_reference_min(D.REFERENCE_MIN)
    pickled.state["pareto"] = stale
    earlier = pickle.loads(pickle.dumps(pickled))
    assert_summary(earlier, kind, failed=True)
    numpy.testing.assert_array_equal(earlier.pareto.reference_min, D.REFERENCE_MIN)


@pytest.mark.parametrize("before_the_common_base", [True, False])
@pytest.mark.parametrize("failed", FAILED)
@pytest.mark.parametrize("kind", D.KINDS)
def test_history_pickled_with_arrays_of_fixed_length(
    kind, failed, before_the_common_base
):
    pickled = PickledEarlier(written(kind, failed), kind, before_the_common_base)
    assert pickled.state["fx"].shape[0] == ROOM
    earlier = pickle.loads(pickle.dumps(pickled))
    assert type(earlier) is history_class(kind)
    assert len(earlier.fx) == D.TOTAL
    assert_record(earlier, kind, failed)
    assert_summary(earlier, kind, failed)
    for name, values in D.TIMES.items():
        numpy.testing.assert_array_equal(getattr(earlier, name), values)
    if not D.is_multi(kind):
        numpy.testing.assert_array_equal(
            earlier.best_index, best_indices(D.objective(kind, failed))
        )
    # nothing of the earlier layout is left beside the storage
    assert not {"fx", "terminal_num_run", "best_index"} & set(vars(earlier))

    # and it goes on, as the history it was pickled from does
    now = written(kind, failed)
    for history in (earlier, now):
        history.write(D.objective(kind)[0:1], D.inputs(kind)[0:1], time_total=[9.0])
    assert_same_pickled_state(earlier, now)


# ---------------------------------------------------------------------------
# the policies


def make_policy(kind):
    module = getattr(physbo.search, kind)
    kwargs = {"rng": np.random.default_rng(0)}
    if D.is_range(kind):
        kwargs.update(min_X=[-2.0] * D.DIM, max_X=[2.0] * D.DIM)
    else:
        kwargs["test_X"] = np.random.default_rng(1).random((20, D.DIM))
    if D.is_multi(kind):
        kwargs["num_objectives"] = D.NUM_OBJECTIVES
    return module.Policy(**kwargs)


@pytest.mark.parametrize("kind", D.KINDS)
def test_policy_writes_to_the_history_of_its_module(kind):
    policy = make_policy(kind)
    assert type(policy.history) is history_class(kind)

    def simulator(action):
        x = action if D.is_range(kind) else policy.test.X[action]
        f = -np.sum(x**2, axis=1)
        return np.c_[f, -np.sum((x - 1) ** 2, axis=1)] if D.is_multi(kind) else f

    result = policy.random_search(
        max_num_probes=2, num_search_each_probe=2, simulator=simulator, is_disp=False
    )
    history = policy.history
    assert type(result) is history_class(kind)
    assert result is not history
    assert policy.export_history() is history
    assert history.num_runs == 2
    assert history.total_num_search == 4
    numpy.testing.assert_array_equal(history.terminal_num_run[0:2], [2, 4])
    numpy.testing.assert_array_equal(result.fx[0:4], history.fx[0:4])
    numpy.testing.assert_array_equal(
        recorded_inputs(result, kind), recorded_inputs(history, kind)
    )
    points = recorded_inputs(history, kind)
    numpy.testing.assert_array_equal(history.fx[0:4], simulator(points))


class Clock:
    """A clock for the search loop that goes faster and faster: the n-th
    reading is n (n + 1) / 2, so that every interval is longer than those
    before it. (The clock of the system may not move at all during a step:
    that of Windows is as coarse as 16 ms.)"""

    def __init__(self):
        self.readings = 0

    def time(self):
        self.readings += 1
        return self.readings * (self.readings + 1) / 2


@pytest.mark.parametrize("kind", D.KINDS)
def test_policy_records_the_times_of_the_steps(kind, monkeypatch):
    from physbo.search import _policy_common

    monkeypatch.setattr(_policy_common, "time", Clock())
    policy = make_policy(kind)

    def simulator(action):
        x = action if D.is_range(kind) else policy.test.X[action]
        f = -np.sum(x**2, axis=1)
        return np.c_[f, -np.sum((x - 1) ** 2, axis=1)] if D.is_multi(kind) else f

    policy.random_search(
        max_num_probes=3, num_search_each_probe=4, simulator=simulator, is_disp=False
    )
    history = policy.history
    assert history.total_num_search == 12
    for name in D.TIMES:
        assert getattr(history, name).shape == (3,)
    # each step takes longer than the one before, by this clock; with the
    # times of the first three observations they would be equal
    for name in ("time_total", "time_get_action", "time_run_simulator"):
        times = getattr(history, name)
        assert np.all(times > 0.0)
        assert np.all(np.diff(times) > 0.0)
    assert np.all(history.time_total > history.time_run_simulator)
    assert np.all(history.time_total > history.time_get_action)
    # random_search does not update a predictor
    numpy.testing.assert_array_equal(history.time_update_predictor, np.zeros(3))


@pytest.mark.parametrize("kind", D.MULTI)
def test_plot_of_the_front_stays_within_the_observations(kind):
    # steps beyond the observations were plotted from the padding
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history = written(kind)

    def plotted(**steps):
        fig, ax = plt.subplots()
        utility.plot_pareto_front(history, ax=ax, **steps)
        points = [c.get_offsets() for c in ax.collections]
        plt.close(fig)
        return [np.asarray(p) for p in points]

    all_of_them = plotted()
    assert sum(len(p) for p in all_of_them) == D.TOTAL
    for steps in ({"steps_end": D.TOTAL + 5}, {"steps_begin": -3}):
        for now, expected in zip(plotted(**steps), all_of_them):
            numpy.testing.assert_array_equal(now, expected)
    # dominated points first, then the front
    dominated, front = plotted(steps_end=4)
    numpy.testing.assert_array_equal(dominated, D.FX_MULTI[[1]])
    numpy.testing.assert_array_equal(front, D.FX_MULTI[[0, 2, 3]])


class WithMore(physbo.search.discrete.History):
    """A history with attributes of its own."""

    def __init__(self):
        super().__init__()
        self.label = "mine"
        self.extra = np.arange(3)


@pytest.mark.parametrize("duplicate", [copy.deepcopy, copy.copy, "pickle"])
def test_copies_of_a_subclass_keep_its_attributes(duplicate):
    if duplicate == "pickle":

        def duplicate(history):
            return pickle.loads(pickle.dumps(history))

    history = WithMore()
    history.write(D.FX_SINGLE[0:3], D.ACTIONS[0:3])
    clone = duplicate(history)
    assert type(clone) is WithMore
    assert clone.label == "mine"
    numpy.testing.assert_array_equal(clone.extra, [0, 1, 2])
    numpy.testing.assert_array_equal(clone.fx, D.FX_SINGLE[0:3])


@pytest.mark.parametrize("kind", D.KINDS)
def test_pickled_state_does_not_share_the_storage(kind):
    history = written(kind)
    state = history.__getstate__()
    state["_fx"][...] = -99.0
    state["_terminal"][...] = 0
    assert_record(history, kind)
    for duplicate in (copy.deepcopy, copy.copy):
        clone = duplicate(history)
        clone.fx[...] = -99.0
        clone.write(D.objective(kind)[0:1], D.inputs(kind)[0:1])
        assert_record(history, kind)
