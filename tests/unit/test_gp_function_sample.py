# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026- The University of Tokyo
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Function samples of the posterior of a Gaussian process (issue #163).

``physbo.gp.Predictor.draw_function_sample`` draws one function from the
posterior, and ``evaluate_function_sample`` evaluates it at any points
without random numbers. The tests fix what can be observed of the two:
the interface, and the distribution of the values of many samples at a few
points, which must be the Gaussian posterior that ``get_post_fmean`` and
``get_post_fcov`` describe.

The statistical tests compare the sample mean and the sample covariance of
``NUM_SAMPLES`` independent samples with their exact values. Every element
must lie within ``NUM_SIGMA`` standard errors (those of Gaussian samples):

- element i of the mean: ``sqrt(C[i, i] / N)``,
- element (i, j) of the covariance: ``sqrt((C[i, i] C[j, j] + C[i, j]^2) / (N - 1))``,

where ``C`` is the exact covariance matrix. For Gaussian samples a correct
sampler would fail one comparison with a probability of about 3e-12. This
number is a guide, not a bound: with a finite ``num_basis`` the values of a
function sample are not exactly Gaussian but have heavier tails (a kurtosis
of about 3.1 to 3.2 for ``num_basis = 50``, against 3), so that the
standard errors of the covariance are somewhat larger than assumed. The
threshold leaves room for that: the deviations of a correct sampler stay
within a few standard errors, and those of the defects are far beyond
``NUM_SIGMA``. A sampler with twice or half the covariance is off by
``sqrt(N / 2)`` (63) or half of that many standard errors on the diagonal,
one without the correlation between the points by
``rho sqrt(N / (1 + rho^2))`` for a correlation coefficient ``rho``, and one
that stays at the prior mean by ``|m - m0| sqrt(N / C[i, i])``.
``test_the_criterion_tells_the_defects_from_exact_samples`` checks that the
problem below gives these numbers room: exact samples of the same size
(``get_post_samples``) pass, and each of the defects, made from them, fails.
"""

import copy
import pickle

import numpy as np
import pytest

physbo = pytest.importorskip("physbo")

NUM_SAMPLES = 8000
NUM_SIGMA = 7.0

# standard deviation of the noise, prior mean, width and scale of the kernel
NOISE = 0.2
PRIOR_MEAN = 0.3
WIDTH = 0.4
SCALE = 0.5

TRAIN_X = np.array(
    [[0.1, 0.1], [0.9, 0.2], [0.3, 0.8], [0.5, 0.5], [0.7, 0.9], [0.15, 0.55]]
)
# Two points close to each other (strongly correlated), a point far from the
# data (prior-like), and a training point, where the posterior variance is
# mostly that of the noise.
TEST_X = np.array([[0.4, 0.3], [0.5, 0.3], [0.95, 0.75], [0.9, 0.2]])


def objective(X):
    return 1.0 - 4.0 * np.sum((X - 0.4) ** 2, axis=1)


def make_config():
    config = physbo.misc.SetConfig()
    config.learning.is_disp = False
    config.learning.num_init_params_search = 2
    config.learning.max_epoch = 50
    config.learning.max_epoch_init_params_search = 10
    return config


def make_training():
    return physbo.Variable(X=TRAIN_X.copy(), t=objective(TRAIN_X))


def make_test():
    return physbo.Variable(X=TEST_X.copy())


def set_hyperparameters(model, noise=NOISE):
    model.set_params(
        np.array([np.log(noise), PRIOR_MEAN, np.log(WIDTH), np.log(SCALE)])
    )


def make_predictor(noise=NOISE, prepared=True, cov=None):
    """A Gaussian process with hyperparameters set by hand (not learned)."""
    if cov is None:
        model = physbo.gp.core.Model.create_default(num_dim=2)
    else:
        model = physbo.gp.core.Model(
            lik=physbo.gp.lik.Gauss(), mean=physbo.gp.mean.Const(), cov=cov
        )
    set_hyperparameters(model, noise)
    predictor = physbo.gp.Predictor(make_config(), model)
    if prepared:
        predictor.prepare(make_training())
    return predictor


def posterior(predictor, training, test, objective_index=0):
    """The exact posterior mean and covariance matrix at the test points, of
    a copy of the predictor prepared here (the predictor itself is left as
    it is)."""
    reference = copy.deepcopy(predictor)
    reference.prepare(training, objective_index=objective_index)
    fmean = reference.get_post_fmean(training, test, objective_index=objective_index)
    fcov = reference.get_post_fcov(
        training, test, diag=False, objective_index=objective_index
    )
    return fmean, fcov


def draw_values(predictor, training, test, n, seed, **kwargs):
    """The values at the test points of n independent function samples, of
    shape (n, number of test points)."""
    rng = np.random.default_rng(seed)
    values = np.empty((n, test.X.shape[0]))
    for i in range(n):
        sample = predictor.draw_function_sample(training, rng=rng, **kwargs)
        values[i] = predictor.evaluate_function_sample(sample, training, test)
    return values


def mean_deviation(values, fmean, fcov):
    """The largest deviation of the sample mean from fmean, in standard errors."""
    n = values.shape[0]
    stderr = np.sqrt(np.diag(fcov) / n)
    return np.max(np.abs(values.mean(axis=0) - fmean) / stderr)


def cov_deviation(values, fcov):
    """The largest deviation of an element of the sample covariance matrix
    from that of fcov, in standard errors."""
    n = values.shape[0]
    d = np.diag(fcov)
    stderr = np.sqrt((np.outer(d, d) + fcov**2) / (n - 1))
    return np.max(np.abs(np.cov(values, rowvar=False) - fcov) / stderr)


def global_state():
    state = np.random.get_state()
    return (state[0], state[1].tolist(), *state[2:])


# ---------------------------------------------------------------------------
# B1: the interface


def test_function_sample_is_evaluated_to_one_value_per_test_point():
    predictor, training, test = make_predictor(), make_training(), make_test()
    sample = predictor.draw_function_sample(
        training, 50, rng=np.random.default_rng(0)
    )
    values = predictor.evaluate_function_sample(sample, training, test)
    assert isinstance(values, np.ndarray)
    assert values.shape == (TEST_X.shape[0],)
    assert np.all(np.isfinite(values))


def test_function_sample_is_a_FunctionSample_of_gp_core():
    """The type of the sample has a public name, physbo.gp.core.FunctionSample
    (what the sample holds stays opaque)."""
    predictor, training = make_predictor(), make_training()
    sample = predictor.draw_function_sample(
        training, 50, rng=np.random.default_rng(0)
    )
    assert isinstance(sample, physbo.gp.core.FunctionSample)


def test_function_sample_survives_pickle():
    predictor, training, test = make_predictor(), make_training(), make_test()
    sample = predictor.draw_function_sample(
        training, 50, rng=np.random.default_rng(0)
    )
    restored = pickle.loads(pickle.dumps(sample))
    np.testing.assert_array_equal(
        predictor.evaluate_function_sample(restored, training, test),
        predictor.evaluate_function_sample(sample, training, test),
    )


@pytest.mark.parametrize("state", ["hyperparameters set by hand", "after fit"])
def test_draw_function_sample_prepares_the_predictor_from_the_training_data(state):
    """A predictor that was never prepared (its hyperparameters set by hand,
    or just learned by fit, which deletes the statistics) is prepared from
    the training data: with alpha = 0 its sample is the posterior mean of a
    prepared copy."""
    training, test = make_training(), make_test()
    predictor = make_predictor(prepared=False)
    if state == "after fit":
        predictor.fit(training, 0, rng=np.random.default_rng(1))
    fmean, _ = posterior(predictor, training, test)
    sample = predictor.draw_function_sample(
        training, 50, alpha=0.0, rng=np.random.default_rng(0)
    )
    values = predictor.evaluate_function_sample(sample, training, test)
    np.testing.assert_allclose(values, fmean, rtol=0, atol=1e-8)


def test_objective_index_selects_the_column_of_the_training_data():
    """With training data of two objectives, the sample is one of the
    posterior of the column objective_index (as in the other methods of the
    predictor that take the argument)."""
    t = np.c_[objective(TRAIN_X), np.cos(3.0 * TRAIN_X[:, 0])]
    training = physbo.Variable(X=TRAIN_X.copy(), t=t)
    test = make_test()
    predictor = make_predictor(prepared=False)
    fmean, _ = posterior(predictor, training, test, objective_index=1)
    sample = predictor.draw_function_sample(
        training, 50, alpha=0.0, objective_index=1, rng=np.random.default_rng(0)
    )
    values = predictor.evaluate_function_sample(sample, training, test)
    np.testing.assert_allclose(values, fmean, rtol=0, atol=1e-8)


def test_generators_in_the_same_state_give_the_same_sample():
    predictor, training, test = make_predictor(), make_training(), make_test()
    values = [
        predictor.evaluate_function_sample(
            predictor.draw_function_sample(
                training, 50, rng=np.random.default_rng(11)
            ),
            training,
            test,
        )
        for _ in range(2)
    ]
    np.testing.assert_array_equal(values[0], values[1])


def test_generators_in_different_states_give_different_samples():
    predictor, training, test = make_predictor(), make_training(), make_test()
    values = [
        predictor.evaluate_function_sample(
            predictor.draw_function_sample(
                training, 50, rng=np.random.default_rng(seed)
            ),
            training,
            test,
        )
        for seed in (11, 12)
    ]
    assert np.all(values[0] != values[1])


def test_without_rng_the_sample_is_drawn_from_the_global_state():
    """rng=None: the sample follows the seed of numpy.random, and drawing
    it moves the global state on."""
    predictor, training, test = make_predictor(), make_training(), make_test()
    values = []
    for seed in (5, 5, 6):
        np.random.seed(seed)
        before = global_state()
        sample = predictor.draw_function_sample(training, 50)
        assert global_state() != before
        values.append(predictor.evaluate_function_sample(sample, training, test))
    np.testing.assert_array_equal(values[0], values[1])
    assert np.all(values[0] != values[2])


def test_draw_with_a_generator_leaves_the_global_state_alone():
    predictor, training = make_predictor(), make_training()
    np.random.seed(5)
    before = global_state()
    predictor.draw_function_sample(training, 50, rng=np.random.default_rng(0))
    assert global_state() == before


def test_evaluation_consumes_no_random_numbers():
    predictor, training, test = make_predictor(), make_training(), make_test()
    rng = np.random.default_rng(0)
    sample = predictor.draw_function_sample(training, 50, rng=rng)
    np.random.seed(5)
    global_before = global_state()
    generator_before = copy.deepcopy(rng.bit_generator.state)
    predictor.evaluate_function_sample(sample, training, test)
    assert global_state() == global_before
    assert rng.bit_generator.state == generator_before


def test_evaluation_of_a_sample_drawn_without_rng_consumes_no_random_numbers():
    predictor, training, test = make_predictor(), make_training(), make_test()
    np.random.seed(5)
    sample = predictor.draw_function_sample(training, 50)
    before = global_state()
    predictor.evaluate_function_sample(sample, training, test)
    assert global_state() == before


def test_evaluation_is_repeatable():
    predictor, training, test = make_predictor(), make_training(), make_test()
    sample = predictor.draw_function_sample(
        training, 50, rng=np.random.default_rng(0)
    )
    first = predictor.evaluate_function_sample(sample, training, test)
    second = predictor.evaluate_function_sample(sample, training, test)
    np.testing.assert_array_equal(first, second)


def test_points_evaluated_together_and_one_by_one_agree():
    predictor, training, test = make_predictor(), make_training(), make_test()
    sample = predictor.draw_function_sample(
        training, 50, rng=np.random.default_rng(0)
    )
    together = predictor.evaluate_function_sample(sample, training, test)
    one_by_one = np.array(
        [
            predictor.evaluate_function_sample(
                sample, training, physbo.Variable(X=x.reshape(1, -1))
            )[0]
            for x in TEST_X
        ]
    )
    np.testing.assert_allclose(one_by_one, together, rtol=1e-10, atol=1e-12)


def test_sample_drawn_earlier_keeps_its_values_after_another_draw():
    """evaluate_function_sample evaluates the sample it is given, not the
    one drawn last."""
    predictor, training, test = make_predictor(), make_training(), make_test()
    rng = np.random.default_rng(0)
    first = predictor.draw_function_sample(training, 50, rng=rng)
    values = predictor.evaluate_function_sample(first, training, test)
    predictor.draw_function_sample(training, 50, rng=rng)
    np.testing.assert_array_equal(
        predictor.evaluate_function_sample(first, training, test), values
    )


def test_two_samples_in_hand_are_evaluated_to_their_own_values():
    predictor, training, test = make_predictor(), make_training(), make_test()
    rng = np.random.default_rng(0)
    first = predictor.draw_function_sample(training, 50, rng=rng)
    second = predictor.draw_function_sample(training, 50, rng=rng)
    values_second = predictor.evaluate_function_sample(second, training, test)
    values_first = predictor.evaluate_function_sample(first, training, test)
    assert np.all(values_first != values_second)


def test_sample_is_evaluated_alike_by_a_copy_of_the_predictor():
    """A copy of the predictor made before the sample was drawn (as another
    process would hold) evaluates the sample to the same values."""
    predictor, training, test = make_predictor(), make_training(), make_test()
    other = pickle.loads(pickle.dumps(predictor))
    sample = predictor.draw_function_sample(
        training, 50, rng=np.random.default_rng(0)
    )
    np.testing.assert_array_equal(
        other.evaluate_function_sample(sample, training, test),
        predictor.evaluate_function_sample(sample, training, test),
    )


def test_drawing_and_evaluating_leave_a_prepared_predictor_as_it_was():
    """The sample is the returned value: nothing of it is kept in the
    predictor."""
    predictor, training, test = make_predictor(), make_training(), make_test()
    before = pickle.dumps(predictor)
    sample = predictor.draw_function_sample(
        training, 50, rng=np.random.default_rng(0)
    )
    predictor.evaluate_function_sample(sample, training, test)
    assert pickle.dumps(predictor) == before


def test_kernel_made_without_num_dim_gives_the_sample_of_one_made_with_it():
    """A Gaussian process whose kernel was made without the number of
    dimensions (allowed without ARD; fit would take it from the training
    data) and whose hyperparameters were set by hand is prepared from the
    training data like any other: from the same state of the generator, its
    sample is that of the same model made with num_dim."""
    training, test = make_training(), make_test()
    model = physbo.gp.core.Model.create_default()
    assert model.prior.cov.num_dim is None
    set_hyperparameters(model)
    predictor = physbo.gp.Predictor(make_config(), model)
    sample = predictor.draw_function_sample(
        training, 50, rng=np.random.default_rng(0)
    )
    values = predictor.evaluate_function_sample(sample, training, test)

    reference = make_predictor(prepared=False)
    expected = reference.evaluate_function_sample(
        reference.draw_function_sample(training, 50, rng=np.random.default_rng(0)),
        training,
        test,
    )
    np.testing.assert_allclose(values, expected, rtol=1e-10, atol=1e-12)


def test_function_sample_is_not_a_constant_function():
    predictor, training, test = make_predictor(), make_training(), make_test()
    sample = predictor.draw_function_sample(
        training, 50, rng=np.random.default_rng(0)
    )
    values = predictor.evaluate_function_sample(sample, training, test)
    assert np.ptp(values) > 0.0


# ---------------------------------------------------------------------------
# B2, B3: the distribution of the samples


def test_the_criterion_tells_the_defects_from_exact_samples():
    """The criterion of the statistical tests below, applied to exact
    samples of the posterior at the test points and to samples with the
    defects it has to find."""
    predictor, training, test = make_predictor(), make_training(), make_test()
    fmean, fcov = posterior(predictor, training, test)
    rng = np.random.default_rng(101)
    exact = np.array(
        [
            predictor.get_post_samples(training, test, rng=rng).flatten()
            for _ in range(NUM_SAMPLES)
        ]
    )
    assert exact.shape == (NUM_SAMPLES, TEST_X.shape[0])
    assert mean_deviation(exact, fmean, fcov) < NUM_SIGMA
    assert cov_deviation(exact, fcov) < NUM_SIGMA

    deviation = exact - fmean
    twice = fmean + np.sqrt(2.0) * deviation
    half = fmean + np.sqrt(0.5) * deviation
    assert cov_deviation(twice, fcov) > 2 * NUM_SIGMA
    assert cov_deviation(half, fcov) > 2 * NUM_SIGMA

    # the right marginal distributions, without the correlation between
    # the points: each column in another order
    rng = np.random.default_rng(102)
    uncorrelated = np.stack(
        [rng.permutation(exact[:, j]) for j in range(exact.shape[1])], axis=1
    )
    assert mean_deviation(uncorrelated, fmean, fcov) < NUM_SIGMA
    assert cov_deviation(uncorrelated, fcov) > 2 * NUM_SIGMA

    # samples of the prior: its mean and covariance instead of the posterior
    at_prior_mean = PRIOR_MEAN + deviation
    assert mean_deviation(at_prior_mean, fmean, fcov) > 2 * NUM_SIGMA

    # alpha ignored: a sampler with alpha = 1 judged as one with alpha = 0.5
    assert cov_deviation(exact, 0.5**2 * fcov) > 2 * NUM_SIGMA


@pytest.mark.parametrize("num_basis", [50, 1000])
def test_mean_of_the_samples_is_the_posterior_mean(num_basis):
    predictor, training, test = make_predictor(), make_training(), make_test()
    fmean, fcov = posterior(predictor, training, test)
    values = draw_values(
        predictor, training, test, NUM_SAMPLES, seed=201, num_basis=num_basis
    )
    assert mean_deviation(values, fmean, fcov) < NUM_SIGMA


@pytest.mark.parametrize("num_basis", [50, 1000])
def test_covariance_of_the_samples_is_the_posterior_covariance(num_basis):
    """Variances and the covariances between the test points."""
    predictor, training, test = make_predictor(), make_training(), make_test()
    _, fcov = posterior(predictor, training, test)
    values = draw_values(
        predictor, training, test, NUM_SAMPLES, seed=202, num_basis=num_basis
    )
    assert cov_deviation(values, fcov) < NUM_SIGMA


@pytest.mark.parametrize("alpha", [0.5, 2.0])
def test_alpha_scales_the_covariance_of_the_samples_by_its_square(alpha):
    predictor, training, test = make_predictor(), make_training(), make_test()
    _, fcov = posterior(predictor, training, test)
    values = draw_values(
        predictor, training, test, NUM_SAMPLES, seed=203, num_basis=50, alpha=alpha
    )
    assert cov_deviation(values, alpha**2 * fcov) < NUM_SIGMA


@pytest.mark.parametrize("alpha", [0.5, 2.0])
def test_alpha_leaves_the_mean_of_the_samples_at_the_posterior_mean(alpha):
    predictor, training, test = make_predictor(), make_training(), make_test()
    fmean, fcov = posterior(predictor, training, test)
    values = draw_values(
        predictor, training, test, NUM_SAMPLES, seed=204, num_basis=50, alpha=alpha
    )
    assert mean_deviation(values, fmean, alpha**2 * fcov) < NUM_SIGMA


# ---------------------------------------------------------------------------
# B4, B5


@pytest.mark.parametrize("num_basis", [50, 1000])
def test_sample_with_alpha_zero_is_the_posterior_mean(num_basis):
    predictor, training, test = make_predictor(), make_training(), make_test()
    fmean, _ = posterior(predictor, training, test)
    sample = predictor.draw_function_sample(
        training, num_basis, alpha=0.0, rng=np.random.default_rng(0)
    )
    values = predictor.evaluate_function_sample(sample, training, test)
    np.testing.assert_allclose(values, fmean, rtol=0, atol=1e-8)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_sample_of_a_model_with_small_noise_passes_near_the_training_data(seed):
    """At a training point the posterior standard deviation is at most that
    of the noise, here 1e-3 against a prior standard deviation of 0.5: the
    sample is as close to the data as the posterior mean, up to NUM_SIGMA
    posterior standard deviations."""
    noise = 1e-3
    predictor = make_predictor(noise=noise)
    training = make_training()
    at_data = physbo.Variable(X=TRAIN_X.copy())
    fmean, fcov = posterior(predictor, training, at_data)
    fstd = np.sqrt(np.diag(fcov))
    allowed = np.abs(fmean - training.t.flatten()) + NUM_SIGMA * fstd
    # the test is one of closeness: the allowed distance is far below the
    # prior standard deviation
    assert np.all(allowed < 0.05 * SCALE)

    sample = predictor.draw_function_sample(
        training, 1000, rng=np.random.default_rng(seed)
    )
    values = predictor.evaluate_function_sample(sample, training, at_data)
    assert np.all(np.abs(values - training.t.flatten()) <= allowed)


# ---------------------------------------------------------------------------
# B6, B7


class GaussWithoutExpansion(physbo.gp.cov.Gauss):
    """The Gaussian kernel, without its expansion in random features."""

    @property
    def rand_expans(self):
        raise AttributeError("rand_expans")


class WrappedKernel:
    """A kernel that wraps the Gaussian kernel and passes on what the
    Gaussian process asks for, but has no expansion in random features."""

    def __init__(self, num_dim):
        self._gauss = physbo.gp.cov.Gauss(num_dim=num_dim)

    def __getattr__(self, name):
        if name == "rand_expans" or name.startswith("__") or name == "_gauss":
            raise AttributeError(name)
        return getattr(self._gauss, name)


@pytest.mark.parametrize("kernel", [GaussWithoutExpansion, WrappedKernel])
def test_kernel_without_rand_expans_is_refused(kernel):
    cov = kernel(num_dim=2)
    assert not hasattr(cov, "rand_expans")
    predictor = make_predictor(cov=cov)
    training, test = make_training(), make_test()
    # the Gaussian process itself works with the kernel
    assert np.all(np.isfinite(predictor.get_post_fmean(training, test)))
    with pytest.raises(ValueError):
        predictor.draw_function_sample(training, 50, rng=np.random.default_rng(0))


def test_gp_predictor_has_no_draw_post_sample_params():
    """The discrete policies tell a Bayesian linear model from a Gaussian
    process by this attribute."""
    assert not hasattr(physbo.gp.Predictor, "draw_post_sample_params")
    assert not hasattr(make_predictor(), "draw_post_sample_params")


# ---------------------------------------------------------------------------
# G8: num_basis must be a positive integer


INVALID_NUM_BASIS = [0, -1, 1.5, True, "10", None]


def draw_on(layer, predictor, training, num_basis, rng=None):
    """Draw a function sample through the predictor or through its model
    (physbo.gp.core.Model), which takes the training inputs."""
    if layer == "predictor":
        return predictor.draw_function_sample(training, num_basis, rng=rng)
    return predictor.model.draw_function_sample(training.X, num_basis, rng=rng)


@pytest.mark.parametrize("num_basis", INVALID_NUM_BASIS, ids=repr)
@pytest.mark.parametrize("layer", ["predictor", "model"])
def test_num_basis_that_is_not_a_positive_integer_is_refused(layer, num_basis):
    predictor, training = make_predictor(), make_training()
    with pytest.raises(ValueError):
        draw_on(layer, predictor, training, num_basis, rng=np.random.default_rng(0))


@pytest.mark.parametrize("num_basis", INVALID_NUM_BASIS, ids=repr)
@pytest.mark.parametrize("layer", ["predictor", "model"])
def test_refused_num_basis_consumes_no_random_numbers_of_the_generator(
    layer, num_basis
):
    predictor, training = make_predictor(), make_training()
    rng = np.random.default_rng(0)
    before = copy.deepcopy(rng.bit_generator.state)
    try:
        draw_on(layer, predictor, training, num_basis, rng=rng)
    except Exception:
        pass
    assert rng.bit_generator.state == before


@pytest.mark.parametrize("num_basis", INVALID_NUM_BASIS, ids=repr)
@pytest.mark.parametrize("layer", ["predictor", "model"])
def test_refused_num_basis_consumes_no_random_numbers_of_the_global_state(
    layer, num_basis
):
    predictor, training = make_predictor(), make_training()
    np.random.seed(5)
    before = global_state()
    try:
        draw_on(layer, predictor, training, num_basis)
    except Exception:
        pass
    assert global_state() == before


@pytest.mark.parametrize("layer", ["predictor", "model"])
def test_num_basis_of_a_numpy_integer_type_is_accepted(layer):
    predictor, training, test = make_predictor(), make_training(), make_test()
    sample = draw_on(
        layer, predictor, training, np.int64(10), rng=np.random.default_rng(0)
    )
    values = predictor.evaluate_function_sample(sample, training, test)
    assert values.shape == (TEST_X.shape[0],)
    assert np.all(np.isfinite(values))


@pytest.mark.parametrize("layer", ["predictor", "model"])
def test_numpy_integer_num_basis_gives_the_sample_of_the_same_int(layer):
    predictor, training, test = make_predictor(), make_training(), make_test()
    values = [
        predictor.evaluate_function_sample(
            draw_on(layer, predictor, training, m, rng=np.random.default_rng(0)),
            training,
            test,
        )
        for m in (np.int64(10), 10)
    ]
    np.testing.assert_array_equal(values[0], values[1])
