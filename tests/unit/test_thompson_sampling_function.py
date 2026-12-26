# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026- The University of Tokyo
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""``physbo.search.score.ThompsonSampling`` as a source of function samples
(issue #163).

``draw_function(predictor, training)`` draws one posterior sample, of a
Gaussian process as well as of a Bayesian linear model, and
``with_sample(sample)`` gives the score that evaluates it. The number of
random features of the sample of a Gaussian process, ``num_basis``, is an
argument of the constructor; the range policies pass it, and the ``alpha``
of the score, to the predictor.
"""

import inspect

import numpy as np
import pytest

physbo = pytest.importorskip("physbo")

from physbo.search import score as search_score  # noqa: E402
from physbo.search.score import ThompsonSampling  # noqa: E402

MIN_X = np.zeros(2)
MAX_X = np.ones(2)
INITIAL_X = np.array([[0.1, 0.1], [0.9, 0.2], [0.3, 0.8], [0.5, 0.5], [0.7, 0.9]])
TEST_X = np.array([[0.4, 0.3], [0.5, 0.3], [0.95, 0.75], [0.2, 0.6]])
NUM_RAND_BASIS = {"gp": 0, "blm": 20}
RANGE_KINDS = ["range", "range_unified"]


def f_single(x):
    x = np.atleast_2d(x)
    return -np.sum((x - 0.6) ** 2, axis=-1)


def f_multi(x):
    x = np.atleast_2d(x)
    return np.stack(
        [-np.sum((x - 0.25) ** 2, axis=-1), -np.sum((x - 0.75) ** 2, axis=-1)],
        axis=-1,
    )


def make_config(alpha=None, K=2):
    config = physbo.misc.SetConfig()
    config.search.multi_probe_num_sampling = K
    config.learning.is_disp = False
    config.learning.num_init_params_search = 2
    config.learning.max_epoch = 50
    config.learning.max_epoch_init_params_search = 10
    if alpha is not None:
        config.search.alpha = alpha
    return config


def learned(kind):
    """A learned predictor (kind: "gp" or "blm") with its training data and
    test points."""
    policy = physbo.search.range.Policy(
        min_X=MIN_X,
        max_X=MAX_X,
        config=make_config(),
        initial_data=(INITIAL_X, f_single(INITIAL_X)),
        rng=1,
    )
    policy.bayes_search(
        max_num_probes=0, num_rand_basis=NUM_RAND_BASIS[kind], is_disp=False
    )
    return policy.predictor, policy.training, physbo.Variable(X=TEST_X.copy())


def global_state():
    state = np.random.get_state()
    return (state[0], state[1].tolist(), *state[2:])


# ---------------------------------------------------------------------------
# C1, C2: the constructor


def test_constructor_takes_alpha_rng_and_num_basis_in_this_order():
    parameters = inspect.signature(ThompsonSampling).parameters
    assert list(parameters) == ["alpha", "rng", "num_basis"]
    assert parameters["alpha"].default == 1.0
    assert parameters["rng"].default is None
    assert parameters["num_basis"].default == 1000


def test_num_basis_is_1000_by_default():
    assert ThompsonSampling().num_basis == 1000


def test_num_basis_given_is_kept_as_an_attribute():
    assert ThompsonSampling(num_basis=30).num_basis == 30


def test_constructor_consumes_no_random_numbers_of_the_global_state():
    np.random.seed(3)
    before = global_state()
    ThompsonSampling(num_basis=30)
    assert global_state() == before


def test_constructor_consumes_no_random_numbers_of_its_generator():
    rng = np.random.default_rng(3)
    before = rng.bit_generator.state
    ThompsonSampling(rng=rng, num_basis=30)
    assert rng.bit_generator.state == before


@pytest.mark.parametrize(
    "num_basis", [0, -1, 1.5, True, "10", None], ids=repr
)
def test_num_basis_that_is_not_a_positive_integer_is_refused(num_basis):
    with pytest.raises(ValueError):
        ThompsonSampling(num_basis=num_basis)


def test_num_basis_of_a_numpy_integer_type_is_accepted():
    assert ThompsonSampling(num_basis=np.int64(10)).num_basis == 10


# ---------------------------------------------------------------------------
# C3: draw_function and with_sample


@pytest.mark.parametrize("kind", ["gp", "blm"])
def test_score_of_a_function_sample_has_one_value_per_test_point(kind):
    predictor, training, test = learned(kind)
    ts = ThompsonSampling(rng=np.random.default_rng(5), num_basis=30)
    score = ts.with_sample(ts.draw_function(predictor, training))
    values = score(predictor, training, test)
    assert isinstance(values, np.ndarray)
    assert values.shape == (TEST_X.shape[0],)


@pytest.mark.parametrize("kind", ["gp", "blm"])
def test_score_of_a_function_sample_is_deterministic(kind):
    predictor, training, test = learned(kind)
    ts = ThompsonSampling(rng=np.random.default_rng(5), num_basis=30)
    score = ts.with_sample(ts.draw_function(predictor, training))
    first = score(predictor, training, test)
    second = score(predictor, training, test)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("kind", ["gp", "blm"])
def test_scores_of_two_function_samples_differ(kind):
    predictor, training, test = learned(kind)
    ts = ThompsonSampling(rng=np.random.default_rng(5), num_basis=30)
    first = ts.with_sample(ts.draw_function(predictor, training))
    second = ts.with_sample(ts.draw_function(predictor, training))
    assert np.all(
        first(predictor, training, test) != second(predictor, training, test)
    )


@pytest.mark.parametrize("kind", ["gp", "blm"])
def test_score_of_a_sample_keeps_its_values_after_another_sample_is_drawn(kind):
    """The score of with_sample evaluates the sample it was given, not the
    one drawn last."""
    predictor, training, test = learned(kind)
    ts = ThompsonSampling(rng=np.random.default_rng(5), num_basis=30)
    first = ts.with_sample(ts.draw_function(predictor, training))
    values = first(predictor, training, test)
    second = ts.with_sample(ts.draw_function(predictor, training))
    np.testing.assert_array_equal(first(predictor, training, test), values)
    assert np.all(second(predictor, training, test) != values)


def test_gp_function_sample_is_that_of_the_predictor_with_num_basis_alpha_and_rng():
    """From the same state of the generator, draw_function gives the sample
    of predictor.draw_function_sample called with the num_basis, the alpha
    and the generator of the score."""
    predictor, training, test = learned("gp")
    ts = ThompsonSampling(alpha=0.7, rng=np.random.default_rng(5), num_basis=30)
    score = ts.with_sample(ts.draw_function(predictor, training))
    expected = predictor.evaluate_function_sample(
        predictor.draw_function_sample(
            training, 30, alpha=0.7, rng=np.random.default_rng(5)
        ),
        training,
        test,
    )
    np.testing.assert_array_equal(score(predictor, training, test), expected)


def test_gp_function_sample_without_rng_is_drawn_from_the_global_state():
    predictor, training, test = learned("gp")
    ts = ThompsonSampling(alpha=0.7, num_basis=30)
    np.random.seed(8)
    score = ts.with_sample(ts.draw_function(predictor, training))
    np.random.seed(8)
    expected = predictor.evaluate_function_sample(
        predictor.draw_function_sample(training, 30, alpha=0.7),
        training,
        test,
    )
    np.testing.assert_array_equal(score(predictor, training, test), expected)


def test_blm_function_sample_is_that_of_draw():
    """With a Bayesian linear model, draw_function gives, from the same
    state of the generator, the sample of the existing draw."""
    predictor, training, test = learned("blm")
    ts = ThompsonSampling(alpha=0.7, rng=np.random.default_rng(5))
    score = ts.with_sample(ts.draw_function(predictor, training))
    reference = ThompsonSampling(alpha=0.7, rng=np.random.default_rng(5))
    expected = reference.with_sample(reference.draw(predictor, training))
    np.testing.assert_array_equal(
        score(predictor, training, test), expected(predictor, training, test)
    )


# ---------------------------------------------------------------------------
# C4: what exists stays


def test_draw_returns_none_for_a_gaussian_process():
    predictor, training, _ = learned("gp")
    ts = ThompsonSampling(rng=np.random.default_rng(5))
    assert ts.draw(predictor, training) is None


def test_with_sample_of_none_is_the_score_itself():
    ts = ThompsonSampling()
    assert ts.with_sample(None) is ts


# ---------------------------------------------------------------------------
# C5: resolve


def test_resolve_of_the_string_gives_num_basis_1000():
    rng = np.random.default_rng(5)
    ts = search_score.resolve("TS", alpha=0.3, rng=rng)
    assert isinstance(ts, ThompsonSampling)
    assert ts.num_basis == 1000


def test_resolve_of_the_string_passes_alpha_and_rng():
    rng = np.random.default_rng(5)
    ts = search_score.resolve("TS", alpha=0.3, rng=rng)
    assert ts.alpha == 0.3
    assert ts.rng is rng


def test_resolved_score_is_named_TS():
    assert search_score.resolve("TS").name == "TS"


@pytest.mark.parametrize("kind", ["gp", "blm"])
def test_score_of_a_function_sample_is_named_TS(kind):
    predictor, training, _ = learned(kind)
    ts = search_score.resolve("TS", rng=np.random.default_rng(5))
    assert ts.with_sample(ts.draw_function(predictor, training)).name == "TS"


# ---------------------------------------------------------------------------
# C6: what the range policies pass to the predictor


def make_range_policy(kind, config):
    if kind == "range":
        policy = physbo.search.range.Policy(
            min_X=MIN_X,
            max_X=MAX_X,
            config=config,
            initial_data=(INITIAL_X, f_single(INITIAL_X)),
        )
    else:
        policy = physbo.search.range_unified.Policy(
            num_objectives=2,
            min_X=MIN_X,
            max_X=MAX_X,
            config=config,
            initial_data=(INITIAL_X, f_multi(INITIAL_X)),
        )
    policy.set_seed(1)
    return policy


def arguments_of_draw_function_sample(kind, score, mocker, alpha=0.5):
    """Search two points in a step (the second with virtual observations)
    with a Gaussian process and ``score``; the arguments of every call of
    physbo.gp.Predictor.draw_function_sample, by name."""
    original = physbo.gp.Predictor.draw_function_sample
    spy = mocker.spy(physbo.gp.Predictor, "draw_function_sample")
    policy = make_range_policy(kind, make_config(alpha=alpha))
    kwargs = {}
    if kind == "range_unified":
        kwargs["unify_method"] = physbo.search.unify.NDS(num_objectives=2)
    policy.bayes_search(
        max_num_probes=1,
        num_search_each_probe=2,
        simulator=None,
        score=score,
        num_rand_basis=0,
        optimizer=physbo.search.optimize.random.Optimizer(
            min_X=MIN_X, max_X=MAX_X, nsamples=5
        ),
        is_disp=False,
        **kwargs,
    )
    signature = inspect.signature(original)
    calls = []
    for call in spy.call_args_list:
        bound = signature.bind(*call.args, **call.kwargs)
        bound.apply_defaults()
        calls.append(bound.arguments)
    return calls


@pytest.mark.parametrize("kind", RANGE_KINDS)
def test_range_policy_passes_num_basis_of_the_instance_to_the_predictor(kind, mocker):
    calls = arguments_of_draw_function_sample(
        kind, ThompsonSampling(num_basis=37), mocker
    )
    assert len(calls) >= 1
    assert [c["num_basis"] for c in calls] == [37] * len(calls)


@pytest.mark.parametrize("kind", RANGE_KINDS)
def test_range_policy_passes_num_basis_1000_for_the_string(kind, mocker):
    calls = arguments_of_draw_function_sample(kind, "TS", mocker)
    assert len(calls) >= 1
    assert [c["num_basis"] for c in calls] == [1000] * len(calls)


@pytest.mark.parametrize("kind", RANGE_KINDS)
def test_range_policy_passes_alpha_of_the_config_for_the_string(kind, mocker):
    calls = arguments_of_draw_function_sample(kind, "TS", mocker, alpha=0.5)
    assert len(calls) >= 1
    assert [c["alpha"] for c in calls] == [0.5] * len(calls)


@pytest.mark.parametrize("kind", RANGE_KINDS)
def test_range_policy_passes_alpha_of_the_instance_not_of_the_config(kind, mocker):
    calls = arguments_of_draw_function_sample(
        kind, ThompsonSampling(alpha=0.25, num_basis=37), mocker, alpha=0.5
    )
    assert len(calls) >= 1
    assert [c["alpha"] for c in calls] == [0.25] * len(calls)


# ---------------------------------------------------------------------------
# G2: the kind of the sample decides how it is evaluated


class BothSamplingAPIs:
    """A predictor with the sampling methods of the Bayesian linear model
    (draw_post_sample_params / evaluate_post_sample) and those of the
    Gaussian process (draw_function_sample / evaluate_function_sample),
    which passes them on to a predictor of each kind and records the names
    of the methods called."""

    def __init__(self, blm, gp):
        self._blm = blm
        self._gp = gp
        self.called = []

    def draw_post_sample_params(self, training, *args, **kwargs):
        self.called.append("draw_post_sample_params")
        return self._blm.draw_post_sample_params(training, *args, **kwargs)

    def evaluate_post_sample(self, w_hat, test, *args, **kwargs):
        self.called.append("evaluate_post_sample")
        return self._blm.evaluate_post_sample(w_hat, test, *args, **kwargs)

    def draw_function_sample(self, training, num_basis, *args, **kwargs):
        self.called.append("draw_function_sample")
        return self._gp.draw_function_sample(training, num_basis, *args, **kwargs)

    def evaluate_function_sample(self, sample, training, test):
        self.called.append("evaluate_function_sample")
        return self._gp.evaluate_function_sample(sample, training, test)


def both_sampling_apis():
    blm, training, test = learned("blm")
    gp, _, _ = learned("gp")
    return BothSamplingAPIs(blm, gp), blm, gp, training, test


def test_weights_drawn_from_a_predictor_with_both_APIs_are_evaluated_as_weights():
    """draw_function prefers the API of the Bayesian linear model, so the
    sample is a weight vector; its score evaluates it with
    evaluate_post_sample although the predictor could evaluate function
    samples as well."""
    both, blm, _, training, test = both_sampling_apis()
    ts = ThompsonSampling(rng=np.random.default_rng(5), num_basis=30)
    sample = ts.draw_function(both, training)
    values = ts.with_sample(sample)(both, training, test)
    assert both.called == ["draw_post_sample_params", "evaluate_post_sample"]
    np.testing.assert_array_equal(
        values, blm.evaluate_post_sample(sample, test).flatten()
    )


def test_function_sample_is_evaluated_as_one_by_a_predictor_with_both_APIs():
    """A function sample of a Gaussian process is evaluated with
    evaluate_function_sample although the predictor could evaluate weights
    as well."""
    both, _, gp, training, test = both_sampling_apis()
    ts = ThompsonSampling(rng=np.random.default_rng(5), num_basis=30)
    sample = ts.draw_function(gp, training)
    values = ts.with_sample(sample)(both, training, test)
    assert both.called == ["evaluate_function_sample"]
    np.testing.assert_array_equal(
        values, gp.evaluate_function_sample(sample, training, test)
    )


# ---------------------------------------------------------------------------
# G4: _fix_sample / _fix_samples without a sample


class NoFunction(ThompsonSampling):
    """Thompson sampling whose draw_function returns None."""

    def draw_function(self, predictor, training):
        return None


class NoWeights:
    """A predictor of the kind of the Bayesian linear model whose
    draw_post_sample_params returns None."""

    def __init__(self, blm):
        self._blm = blm

    def draw_post_sample_params(self, training, *args, **kwargs):
        return None

    def evaluate_post_sample(self, w_hat, test, *args, **kwargs):
        return self._blm.evaluate_post_sample(w_hat, test, *args, **kwargs)


@pytest.mark.parametrize("kind", ["gp", "blm"])
def test_fix_sample_refuses_a_ThompsonSampling_that_draws_no_function(kind):
    predictor, training, _ = learned(kind)
    with pytest.raises(ValueError):
        search_score._fix_sample(NoFunction(), predictor, training, comm=None)


@pytest.mark.parametrize("kind", ["gp", "blm"])
def test_fix_samples_refuses_a_ThompsonSampling_that_draws_no_function(kind):
    predictor, training, _ = learned(kind)

    def models(k):
        return predictor, training

    with pytest.raises(ValueError):
        search_score._fix_samples(NoFunction(), models, 2, comm=None)


def test_fix_sample_refuses_a_predictor_whose_posterior_sample_is_None():
    blm, training, _ = learned("blm")
    ts = ThompsonSampling(rng=np.random.default_rng(5))
    with pytest.raises(ValueError):
        search_score._fix_sample(ts, NoWeights(blm), training, comm=None)


def test_fix_samples_refuses_a_predictor_whose_posterior_sample_is_None():
    blm, training, _ = learned("blm")
    ts = ThompsonSampling(rng=np.random.default_rng(5))

    def models(k):
        return NoWeights(blm), training

    with pytest.raises(ValueError):
        search_score._fix_samples(ts, models, 2, comm=None)


def test_fix_samples_refuses_when_only_a_later_sample_is_missing():
    blm, training, _ = learned("blm")
    ts = ThompsonSampling(rng=np.random.default_rng(5))

    def models(k):
        return (blm if k == 0 else NoWeights(blm)), training

    with pytest.raises(ValueError):
        search_score._fix_samples(ts, models, 2, comm=None)


@pytest.mark.parametrize("kind", ["gp", "blm"])
def test_fix_sample_without_comm_gives_the_score_of_one_sample(kind):
    """comm is None by default: a serial run."""
    predictor, training, test = learned(kind)
    ts = ThompsonSampling(rng=np.random.default_rng(5), num_basis=30)
    score = search_score._fix_sample(ts, predictor, training)
    np.testing.assert_array_equal(
        score(predictor, training, test), score(predictor, training, test)
    )


@pytest.mark.parametrize("kind", ["gp", "blm"])
def test_fix_samples_without_comm_gives_one_sample_for_each_model(kind):
    predictor, training, _ = learned(kind)
    ts = ThompsonSampling(rng=np.random.default_rng(5), num_basis=30)
    samples = search_score._fix_samples(ts, lambda k: (predictor, training), 3)
    assert len(samples) == 3


# ---------------------------------------------------------------------------
# G5: a subclass that does not call the constructor


class WithoutSuperInit(ThompsonSampling):
    def __init__(self):
        self.alpha = 1.0
        self.rng = np.random.default_rng(5)


def test_num_basis_of_the_class_is_1000():
    assert ThompsonSampling.num_basis == 1000


def test_subclass_that_skips_the_constructor_has_num_basis_1000():
    assert WithoutSuperInit().num_basis == 1000


def test_subclass_that_skips_the_constructor_draws_a_gp_function_sample():
    predictor, training, test = learned("gp")
    ts = WithoutSuperInit()
    values = ts.with_sample(ts.draw_function(predictor, training))(
        predictor, training, test
    )
    expected = predictor.evaluate_function_sample(
        predictor.draw_function_sample(
            training, 1000, alpha=1.0, rng=np.random.default_rng(5)
        ),
        training,
        test,
    )
    np.testing.assert_array_equal(values, expected)
