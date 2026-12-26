# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026- The University of Tokyo
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Thompson sampling of the range policies maximizes one posterior sample
per proposal (issue #163).

``range.Policy`` and ``range_unified.Policy`` give the optimizer a function
``fn(x)`` of one point. With Thompson sampling this function must be a
function: one posterior sample, fixed while a point is proposed, whichever
predictor is used (Gaussian process or Bayesian linear model), and also for
the second and later points of a step. The tests look at ``fn`` through an
optimizer that evaluates it at fixed points several times.
"""

from itertools import product

import numpy as np
import pytest

physbo = pytest.importorskip("physbo")

from physbo.search import score as search_score  # noqa: E402

from ._policy_fixtures import (  # noqa: E402
    MAX_X,
    MIN_X,
    f_multi,
    f_single,
    make_config,
    make_simulator,
)

KINDS = ["range", "range_unified"]
PREDICTORS = ["gp", "blm"]
NUM_RAND_BASIS = {"gp": 0, "blm": 20}
RNG_MODES = ["legacy", "generator"]
SEED = 1357
INITIAL_X = np.array([[0.1, 0.1], [0.9, 0.2], [0.3, 0.8], [0.5, 0.5], [0.7, 0.9]])


def probe_points():
    a = np.linspace(0.05, 0.95, 4)
    return np.array(list(product(a, a)))


class ProbeOptimizer:
    """Evaluates the function it is given at fixed points, three times: in
    order, in order again, and in the reverse order. Returns the point of
    the largest value of the first pass.

    ``proposals`` holds, for every call (every point proposed), the values
    of the three passes, each in the order of the points.
    """

    def __init__(self, points=None):
        self.points = probe_points() if points is None else np.array(points)
        self.proposals = []

    def __call__(self, fn, mpicomm=None):
        first = np.array([fn(x.copy()) for x in self.points], dtype=float)
        again = np.array([fn(x.copy()) for x in self.points], dtype=float)
        backwards = np.array(
            [fn(x.copy()) for x in self.points[::-1]], dtype=float
        )[::-1]
        self.proposals.append(
            {"first": first, "again": again, "backwards": backwards}
        )
        return self.points[int(np.argmax(first))].copy()


def make_policy(kind, rng_mode="legacy", K=3, constraint=None, seed=SEED):
    config = make_config()
    config.search.multi_probe_num_sampling = K
    kwargs = dict(
        min_X=MIN_X,
        max_X=MAX_X,
        config=config,
        constraint=constraint,
        rng=None if rng_mode == "legacy" else seed,
    )
    if kind == "range":
        policy = physbo.search.range.Policy(
            initial_data=(INITIAL_X, f_single(INITIAL_X)), **kwargs
        )
    else:
        policy = physbo.search.range_unified.Policy(
            num_objectives=2, initial_data=(INITIAL_X, f_multi(INITIAL_X)), **kwargs
        )
    if rng_mode == "legacy":
        policy.set_seed(seed)
    return policy


def search_kwargs(kind, predictor="gp"):
    kwargs = dict(is_disp=False, num_rand_basis=NUM_RAND_BASIS[predictor])
    if kind == "range_unified":
        kwargs["unify_method"] = physbo.search.unify.NDS(num_objectives=2)
    return kwargs


def probe(kind, predictor="gp", score="TS", steps=1, N=1, K=3, constraint=None):
    """Search ``steps`` steps of ``N`` points with a ProbeOptimizer; the
    policy and the proposals the optimizer saw (steps * N of them)."""
    policy = make_policy(kind, K=K, constraint=constraint)
    optimizer = ProbeOptimizer()
    policy.bayes_search(
        max_num_probes=steps,
        num_search_each_probe=N,
        simulator=make_simulator(kind),
        score=score,
        optimizer=optimizer,
        **search_kwargs(kind, predictor),
    )
    assert len(optimizer.proposals) == steps * N
    return policy, optimizer.proposals


def make_score(style):
    if style == "string":
        return "TS"
    return search_score.ThompsonSampling()


def searched(policy):
    N = policy.history.total_num_search
    return np.array(policy.history.action_X[:N]), np.array(policy.history.fx[:N])


# ---------------------------------------------------------------------------
# A1 - A3: the score of a proposal is a function of x


@pytest.mark.parametrize("style", ["string", "instance"])
@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_TS_score_of_a_point_is_the_same_whenever_it_is_evaluated(
    kind, predictor, style
):
    _, proposals = probe(kind, predictor, score=make_score(style), steps=2)
    for step, proposal in enumerate(proposals):
        np.testing.assert_array_equal(
            proposal["again"], proposal["first"], err_msg=f"step {step}"
        )


@pytest.mark.parametrize("K", [0, 1, 3])
@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_TS_score_is_the_same_whenever_evaluated_for_every_point_of_a_step(
    kind, predictor, K
):
    _, proposals = probe(kind, predictor, N=3, K=K)
    for n, proposal in enumerate(proposals):
        np.testing.assert_array_equal(
            proposal["again"], proposal["first"], err_msg=f"point {n} of the step"
        )


@pytest.mark.parametrize("K", [0, 2])
@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_TS_score_does_not_depend_on_the_order_of_the_evaluations(
    kind, predictor, K
):
    _, proposals = probe(kind, predictor, N=2, K=K)
    for n, proposal in enumerate(proposals):
        np.testing.assert_array_equal(
            proposal["backwards"], proposal["first"], err_msg=f"point {n} of the step"
        )


# ---------------------------------------------------------------------------
# A4: another proposal, another function


@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_TS_score_of_the_next_step_is_another_function(kind, predictor):
    _, proposals = probe(kind, predictor, steps=2)
    assert np.all(proposals[0]["first"] != proposals[1]["first"])


@pytest.mark.parametrize("K", [0, 2])
@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_TS_score_of_the_next_point_of_a_step_is_another_function(
    kind, predictor, K
):
    """Also with K = 0, where the two points are scored under the same
    model: each proposal has a posterior sample of its own."""
    _, proposals = probe(kind, predictor, N=2, K=K)
    assert np.all(proposals[0]["first"] != proposals[1]["first"])


@pytest.mark.parametrize("K", [1, 3])
@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_TS_score_of_the_second_point_of_a_step_is_not_constant(kind, predictor, K):
    _, proposals = probe(kind, predictor, N=2, K=K)
    values = proposals[1]["first"]
    assert np.all(np.isfinite(values))
    assert np.ptp(values) > 0.0


# ---------------------------------------------------------------------------
# A5: reproducibility


@pytest.mark.parametrize("rng_mode", RNG_MODES)
@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_TS_search_is_reproduced_from_the_same_seed(kind, predictor, rng_mode):
    runs = []
    for _ in range(2):
        policy = make_policy(kind, rng_mode)
        policy.bayes_search(
            max_num_probes=2,
            num_search_each_probe=2,
            simulator=make_simulator(kind),
            score="TS",
            optimizer=physbo.search.optimize.random.Optimizer(
                min_X=MIN_X, max_X=MAX_X, nsamples=20, rng=policy.rng
            ),
            **search_kwargs(kind, predictor),
        )
        runs.append(searched(policy))
    assert runs[0][0].shape == (INITIAL_X.shape[0] + 4, 2)
    np.testing.assert_array_equal(runs[0][0], runs[1][0])
    np.testing.assert_array_equal(runs[0][1], runs[1][1])


@pytest.mark.parametrize("rng_mode", RNG_MODES)
@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_TS_search_depends_on_the_seed(kind, predictor, rng_mode):
    runs = []
    for seed in (SEED, SEED + 1):
        policy = make_policy(kind, rng_mode, seed=seed)
        policy.bayes_search(
            max_num_probes=2,
            num_search_each_probe=2,
            simulator=make_simulator(kind),
            score="TS",
            optimizer=physbo.search.optimize.random.Optimizer(
                min_X=MIN_X, max_X=MAX_X, nsamples=20, rng=policy.rng
            ),
            **search_kwargs(kind, predictor),
        )
        runs.append(searched(policy))
    assert not np.array_equal(runs[0][0], runs[1][0])


# ---------------------------------------------------------------------------
# A6: the deterministic scores


@pytest.mark.parametrize("score", ["EI", "PI", "UCB"])
@pytest.mark.parametrize("kind", KINDS)
def test_deterministic_scores_stay_functions_of_x(kind, score):
    _, proposals = probe(kind, "gp", score=score, N=2)
    for n, proposal in enumerate(proposals):
        np.testing.assert_array_equal(
            proposal["again"], proposal["first"], err_msg=f"point {n} of the step"
        )
        np.testing.assert_array_equal(
            proposal["backwards"], proposal["first"], err_msg=f"point {n} of the step"
        )


# ---------------------------------------------------------------------------
# D1: a kernel without random features


class GaussWithoutExpansion(physbo.gp.cov.Gauss):
    """The Gaussian kernel, without its expansion in random features."""

    @property
    def rand_expans(self):
        raise AttributeError("rand_expans")


def predictor_without_rand_expans(policy):
    cov = GaussWithoutExpansion(num_dim=2)
    assert not hasattr(cov, "rand_expans")
    model = physbo.gp.core.Model(
        lik=physbo.gp.lik.Gauss(), mean=physbo.gp.mean.Const(), cov=cov
    )
    return physbo.gp.Predictor(policy.config, model)


def search_with_given_predictor(kind, score):
    policy = make_policy(kind)
    kwargs = search_kwargs(kind)
    del kwargs["num_rand_basis"]
    return policy.bayes_search(
        max_num_probes=1,
        simulator=None,
        score=score,
        predictor=predictor_without_rand_expans(policy),
        optimizer=ProbeOptimizer(),
        **kwargs,
    )


@pytest.mark.parametrize("style", ["string", "instance"])
@pytest.mark.parametrize("kind", KINDS)
def test_TS_with_a_kernel_without_rand_expans_is_refused(kind, style):
    with pytest.raises(ValueError):
        search_with_given_predictor(kind, make_score(style))


@pytest.mark.parametrize("kind", KINDS)
def test_EI_with_a_kernel_without_rand_expans_is_searched_as_before(kind):
    proposal = search_with_given_predictor(kind, "EI")
    assert proposal.shape == (1, 2)


# ---------------------------------------------------------------------------
# D2: get_score


def learned_policy(kind, predictor):
    policy = make_policy(kind)
    policy.bayes_search(max_num_probes=0, score="EI", **search_kwargs(kind, predictor))
    return policy


@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_get_score_TS_has_one_value_per_point(kind, predictor):
    policy = learned_policy(kind, predictor)
    xs = probe_points()
    assert policy.get_score("TS", xs=xs).shape == (xs.shape[0],)


@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_get_score_TS_draws_a_new_sample_at_every_call(kind, predictor):
    policy = learned_policy(kind, predictor)
    xs = probe_points()
    first = policy.get_score("TS", xs=xs)
    second = policy.get_score("TS", xs=xs)
    assert np.all(first != second)


# ---------------------------------------------------------------------------
# D3: the helpers that share the sample of the discrete policies


def test_share_sample_without_communicator_returns_the_score_itself():
    policy = learned_policy("range", "blm")
    mode = search_score.ThompsonSampling(rng=np.random.default_rng(1))
    shared = search_score.share_sample(mode, policy.predictor, policy.training, None)
    assert shared is mode


def test_share_samples_without_communicator_returns_none():
    policy = learned_policy("range", "blm")
    mode = search_score.ThompsonSampling(rng=np.random.default_rng(1))

    def models(k):
        return policy.predictor, policy.training

    shared = search_score.share_samples(mode, policy.predictor, models, 2, None)
    assert shared is None


# ---------------------------------------------------------------------------
# D4: range_multi


def test_range_multi_still_refuses_TS():
    policy = physbo.search.range_multi.Policy(
        num_objectives=2,
        min_X=MIN_X,
        max_X=MAX_X,
        config=make_config(),
        initial_data=(INITIAL_X, f_multi(INITIAL_X)),
    )
    policy.set_seed(SEED)
    with pytest.raises(ValueError, match="Thompson sampling"):
        policy.bayes_search(
            max_num_probes=1,
            simulator=f_multi,
            score="TS",
            optimizer=ProbeOptimizer(),
            is_disp=False,
        )


# ---------------------------------------------------------------------------
# D5: checkpoint


def continue_search(kind, policy, predictor):
    policy.bayes_search(
        max_num_probes=2,
        num_search_each_probe=2,
        simulator=make_simulator(kind),
        score="TS",
        interval=1,
        optimizer=physbo.search.optimize.random.Optimizer(
            min_X=MIN_X, max_X=MAX_X, nsamples=20, rng=policy.rng
        ),
        **search_kwargs(kind, predictor),
    )
    return searched(policy)


@pytest.mark.parametrize("rng_mode", RNG_MODES)
@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_TS_search_resumed_from_a_checkpoint_equals_the_uninterrupted_one(
    kind, predictor, rng_mode, tmp_path
):
    policy = make_policy(kind, rng_mode)
    policy.bayes_search(
        max_num_probes=1,
        num_search_each_probe=2,
        simulator=make_simulator(kind),
        score="TS",
        interval=1,
        optimizer=physbo.search.optimize.random.Optimizer(
            min_X=MIN_X, max_X=MAX_X, nsamples=20, rng=policy.rng
        ),
        **search_kwargs(kind, predictor),
    )
    fname = str(tmp_path / "policy.ckpt")
    policy.save_checkpoint(fname)

    reference = continue_search(kind, policy, predictor)
    restored = type(policy).load_checkpoint(fname)
    resumed = continue_search(kind, restored, predictor)
    assert reference[0].shape == (INITIAL_X.shape[0] + 6, 2)
    np.testing.assert_array_equal(resumed[0], reference[0])
    np.testing.assert_array_equal(resumed[1], reference[1])


# ---------------------------------------------------------------------------
# D6: constraint


def in_lower_left(X):
    return X[:, 0] + X[:, 1] <= 1.0


@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_TS_score_under_a_constraint_is_the_same_whenever_evaluated(kind, predictor):
    _, proposals = probe(kind, predictor, N=2, constraint=in_lower_left)
    feasible = in_lower_left(probe_points())
    assert feasible.any() and not feasible.all()
    for n, proposal in enumerate(proposals):
        # the points outside are hidden from the optimizer
        assert np.all(np.isfinite(proposal["first"]) == feasible)
        np.testing.assert_array_equal(
            proposal["again"], proposal["first"], err_msg=f"point {n} of the step"
        )


@pytest.mark.parametrize("optimizer", ["probe", "default"])
@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_TS_proposals_under_a_constraint_are_feasible(kind, predictor, optimizer):
    policy = make_policy(kind, constraint=in_lower_left)
    policy.bayes_search(
        max_num_probes=2,
        num_search_each_probe=2,
        simulator=make_simulator(kind),
        score="TS",
        optimizer=ProbeOptimizer() if optimizer == "probe" else None,
        **search_kwargs(kind, predictor),
    )
    X, _ = searched(policy)
    proposed = X[INITIAL_X.shape[0] :]
    assert proposed.shape == (4, 2)
    assert np.all(in_lower_left(proposed))


# ---------------------------------------------------------------------------
# D7: a callable of the user is not fixed


class NoisyScore:
    """A score of the user that draws random numbers at every call."""

    def __init__(self, seed):
        self.generator = np.random.default_rng(seed)

    def __call__(self, predictor, training, test):
        fmean = predictor.get_post_fmean(training, test)
        return fmean + self.generator.standard_normal(test.X.shape[0])


@pytest.mark.parametrize("kind", KINDS)
def test_score_of_a_callable_that_draws_random_numbers_is_not_fixed(kind):
    _, proposals = probe(kind, "gp", score=NoisyScore(3), N=2)
    for proposal in proposals:
        assert np.all(proposal["again"] != proposal["first"])


# ---------------------------------------------------------------------------
# G1: one sample from each of the K models with virtual observations


def record_function_samples(monkeypatch):
    """Record every call of physbo.gp.Predictor.draw_function_sample: the
    predictor it was called on, its training data (and a copy of their
    values as they were at the call) and the sample it returned."""
    original = physbo.gp.Predictor.draw_function_sample
    calls = []

    def draw_function_sample(self, training, *args, **kwargs):
        sample = original(self, training, *args, **kwargs)
        calls.append(
            {
                "predictor": self,
                "training": training,
                "X": np.array(training.X, copy=True),
                "t": np.array(training.t, copy=True),
                "sample": sample,
            }
        )
        return sample

    monkeypatch.setattr(
        physbo.gp.Predictor, "draw_function_sample", draw_function_sample
    )
    return calls


def two_points_with_recorded_samples(kind, K, monkeypatch):
    """Propose two points in a step with a Gaussian process; the calls of
    draw_function_sample for the second point, and the proposals the
    optimizer saw."""
    policy = make_policy(kind, K=K)
    # learn first, so that only the proposals draw function samples
    policy.bayes_search(max_num_probes=0, score="TS", **search_kwargs(kind))
    calls = record_function_samples(monkeypatch)
    optimizer = ProbeOptimizer()
    policy.bayes_search(
        max_num_probes=1,
        num_search_each_probe=2,
        simulator=None,
        score="TS",
        optimizer=optimizer,
        **search_kwargs(kind),
    )
    assert len(optimizer.proposals) == 2
    # the first call is the sample of the first point
    return calls[1:], optimizer.proposals


@pytest.mark.parametrize("K", [2, 3])
@pytest.mark.parametrize("kind", KINDS)
def test_second_point_draws_one_function_sample_for_each_of_the_K_models(
    kind, K, monkeypatch
):
    calls, _ = two_points_with_recorded_samples(kind, K, monkeypatch)
    assert len(calls) == K


@pytest.mark.parametrize("K", [2, 3])
@pytest.mark.parametrize("kind", KINDS)
def test_function_samples_of_the_second_point_are_of_models_with_different_data(
    kind, K, monkeypatch
):
    """Each of the samples is drawn from a model of its own: the training
    data with the first point added, with another virtual observation in
    each."""
    calls, _ = two_points_with_recorded_samples(kind, K, monkeypatch)
    assert len(calls) >= 2
    n = INITIAL_X.shape[0] + 1
    for call in calls:
        assert call["X"].shape == (n, 2)
        np.testing.assert_array_equal(call["X"], calls[0]["X"])
    for i in range(len(calls)):
        for j in range(i):
            assert not np.array_equal(calls[i]["t"], calls[j]["t"])


@pytest.mark.parametrize("K", [2, 3])
@pytest.mark.parametrize("kind", KINDS)
def test_TS_score_of_the_second_point_is_the_mean_of_the_K_function_samples(
    kind, K, monkeypatch
):
    calls, proposals = two_points_with_recorded_samples(kind, K, monkeypatch)
    assert len(calls) == K
    test = physbo.Variable(X=probe_points())
    values = np.array(
        [
            call["predictor"].evaluate_function_sample(
                call["sample"], call["training"], test
            )
            for call in calls
        ]
    )
    # the samples differ, so that their mean is not one of them
    assert np.all(values[0] != values[1])
    # the samples are far apart on the scale of the tolerance, which only
    # allows for the rounding of two ways of computing the same mean
    assert np.max(np.abs(values[0] - values[1])) > 1e-3
    np.testing.assert_allclose(
        proposals[1]["first"], values.mean(axis=0), rtol=0, atol=1e-8
    )


# ---------------------------------------------------------------------------
# G3: subclasses of ThompsonSampling


class PlainSubclass(search_score.ThompsonSampling):
    pass


class CountingSubclass(search_score.ThompsonSampling):
    """Thompson sampling that counts the calls of its __call__."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_calls = 0

    def __call__(self, predictor, training, test):
        self.num_calls += 1
        return super().__call__(predictor, training, test)


@pytest.mark.parametrize("subclass", [PlainSubclass, CountingSubclass])
@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_score_of_a_subclass_of_ThompsonSampling_is_fixed_as_well(
    kind, predictor, subclass
):
    _, proposals = probe(kind, predictor, score=subclass(), N=2)
    for n, proposal in enumerate(proposals):
        np.testing.assert_array_equal(
            proposal["again"], proposal["first"], err_msg=f"point {n} of the step"
        )


@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_proposal_does_not_call_the_subclass_of_ThompsonSampling_itself(
    kind, predictor
):
    """The fixed sample comes from draw_function and with_sample; a
    __call__ of the subclass is not used while a point is proposed."""
    score = CountingSubclass()
    probe(kind, predictor, score=score, N=2)
    assert score.num_calls == 0


# ---------------------------------------------------------------------------
# G4: no sample, no search


class SampleFromCall(search_score.ThompsonSampling):
    """Thompson sampling whose draw_function returns None instead of a
    sample from its call number ``none_from`` (counted from 0) on."""

    def __init__(self, none_from):
        super().__init__()
        self.none_from = none_from
        self.num_draws = 0

    def draw_function(self, predictor, training):
        self.num_draws += 1
        if self.num_draws > self.none_from:
            return None
        return super().draw_function(predictor, training)


@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_ThompsonSampling_that_draws_no_function_is_refused(kind, predictor):
    with pytest.raises(ValueError):
        probe(kind, predictor, score=SampleFromCall(0))


@pytest.mark.parametrize("none_from", [1, 2])
@pytest.mark.parametrize("predictor", PREDICTORS)
@pytest.mark.parametrize("kind", KINDS)
def test_ThompsonSampling_that_draws_no_function_for_the_second_point_is_refused(
    kind, predictor, none_from
):
    """The first point has its sample; of the K = 3 samples of the second
    point, the first one or a later one is None."""
    score = SampleFromCall(none_from)
    with pytest.raises(ValueError):
        probe(kind, predictor, score=score, N=2, K=3)
    # the search got as far as the second point
    assert score.num_draws > none_from


@pytest.mark.parametrize("N", [1, 2])
@pytest.mark.parametrize("kind", KINDS)
def test_predictor_whose_posterior_sample_is_None_is_refused(kind, N, monkeypatch):
    def no_sample(self, training, alpha=1.0, objective_index=0, rng=None):
        return None

    monkeypatch.setattr(physbo.blm.Predictor, "draw_post_sample_params", no_sample)
    with pytest.raises(ValueError):
        probe(kind, "blm", N=N)
