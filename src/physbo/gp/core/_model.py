# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2020- The University of Tokyo
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import scipy.linalg

from ... import _mpi
from ... import blm
from .. import cov, inf, lik, mean
from . import learning
from ._prior import Prior
from ..._rng import get_rng

from physbo.misc.permutation_importance import get_permutation_importance


def draw_multivariate_normal(mean, cov, N=1, rng=None):
    """
    Draw samples from a multivariate normal distribution
    by using the Cholesky decomposition.

    Parameters
    ----------
    mean: numpy.ndarray
        mean vector (ndata)
    cov: numpy.ndarray
        covariance matrix (ndata x ndata).
        NOTE: this matrix is destroyed after calling this function
        because it is used as workspace of the in-place Cholesky
        decomposition (with a jitter term added to the diagonal elements
        to keep the matrix positive definite).
    N: int
        number of samples
        (default: 1)
    rng: rng object, optional
        random number generator (default: global numpy.random state)

    Returns
    -------
    numpy.ndarray (N x ndata)
    """
    rng = get_rng(rng)
    ndata = mean.shape[0]
    if ndata == 0:
        return np.zeros((N, 0))

    # The covariance matrix is often numerically not positive definite,
    # and hence a jitter term is added to the diagonal elements.
    # When the Cholesky decomposition fails, the jitter term is increased.
    #
    # The decomposition is performed in place (cov is used as workspace)
    # to avoid allocating another (ndata x ndata) matrix.
    # A failed decomposition destroys the lower triangle and the diagonal
    # but keeps the strict upper triangle intact, so that the matrix can be
    # restored from the upper triangle and the saved diagonal for retrying.
    diag = np.diag_indices_from(cov)
    diag_cov = cov[diag].copy()
    scale = np.mean(diag_cov)
    if not scale > 0:
        scale = 1.0
    jitter = 1e-10 * scale
    max_jitter = 1e-3 * scale
    while True:
        cov[diag] = diag_cov + jitter
        try:
            L = scipy.linalg.cholesky(
                cov, lower=True, overwrite_a=True, check_finite=False
            )
            break
        except np.linalg.LinAlgError:
            if jitter > max_jitter:
                raise
            for i in range(1, ndata):
                cov[i, :i] = cov[:i, i]
            jitter *= 100
    z = rng.standard_normal((N, ndata))
    return mean + z @ L.T


class FunctionSample:
    """Opaque, pickleable representation of one GP function sample."""

    def __init__(self, basis_params, weights, correction):
        self.basis_params = basis_params
        self.weights = weights
        self.correction = correction


class Model:
    def __init__(self, lik, mean, cov, inf="exact"):
        """

        Parameters
        ----------
        lik
        mean
        cov
        inf
        """
        self.lik = lik
        self.prior = Prior(mean=mean, cov=cov)
        self.inf = inf
        self.num_params = self.lik.num_params + self.prior.num_params
        self.params = self.cat_params(self.lik.params, self.prior.params)
        self.stats = ()

    @classmethod
    def create_default(cls, ard=False, num_dim=None):
        """
        Create a default GP model with Gaussian kernel, constant mean, and Gaussian likelihood.

        Parameters
        ----------
        ard : bool
            If True, use ARD (per-dimension length scale) for the Gaussian kernel.
        num_dim : int or None
            Input dimension. Required when ard is True; optional otherwise.

        Returns
        -------
        Model
            A new Model instance.
        """
        if ard and num_dim is None:
            raise ValueError(
                "ard=True requires num_dim. "
                "Provide the input dimension (e.g. from training data)."
            )
        cov_kernel = cov.Gauss(num_dim=num_dim, ard=ard)
        return cls(
            lik=lik.Gauss(),
            mean=mean.Const(),
            cov=cov_kernel,
        )

    def cat_params(self, lik_params, prior_params):
        """
        Concatinate the likelihood and prior parameters

        Parameters
        ----------
        lik_params: numpy.ndarray
            Parameters for likelihood
        prior_params: numpy.ndarray
            Parameters for prior
        Returns
        -------
        params: numpy.ndarray
            parameters about likelihood and prior
        """
        params = np.append(lik_params, prior_params)
        return params

    def decomp_params(self, params=None):
        """
        decomposing the parameters to those of likelifood and priors

        Parameters
        ----------
        params: numpy.ndarray
            parameters

        Returns
        -------
        lik_params: numpy.ndarray
        prior_params: numpy.ndarray
        """
        if params is None:
            params = np.copy(self.params)

        lik_params = params[0 : self.lik.num_params]
        prior_params = params[self.lik.num_params :]
        return lik_params, prior_params

    def set_params(self, params):
        """
        Setting parameters

        Parameters
        ----------
        params: numpy.ndarray
           Parameters.
        """
        self.params = params
        lik_params, prior_params = self.decomp_params(params)
        self.lik.set_params(lik_params)
        self.prior.set_params(prior_params)

    def sub_sampling(self, X, t, N, rng=None):
        """
        Make subset for sampling

        Parameters
        ----------
        X: numpy.ndarray
           Each row of X denotes the d-dimensional feature vector of search candidate.
        t: numpy.ndarray
           The negative energy of each search candidate (value of the objective function to be optimized).
        N: int
           Total number of data in subset
        rng: rng object, optional
            random number generator (default: global numpy.random state)
        Returns
        -------
        subX: numpy.ndarray
        subt: numpy.ndarray
        """
        rng = get_rng(rng)
        num_data = X.shape[0]

        if N is not None and N < num_data:
            index = rng.permutation(num_data)
            subX = X[index[0:N], :]
            subt = t[index[0:N]]
        else:
            subX = X
            subt = t
        return subX, subt

    def export_blm(self, num_basis, comm=None, rng=None):
        """
        Exporting the blm(Baysean linear model) predictor

        Parameters
        ----------
        num_basis: int
            Total number of basis
        comm: MPI.Comm
            MPI communicator
        Returns
        -------
        physbo.blm.core.Model
            Bayesian linear model
        """
        if not hasattr(self.prior.cov, "rand_expans"):
            raise ValueError("The kernel must be.")

        if comm is not None:
            # the basis of rank 0 is used; the random draws differ between
            # the processes
            basis_params, error = _mpi.call(
                comm, self.prior.cov.rand_expans, num_basis, rng=rng
            )
            basis_params = _mpi.bcast(comm, basis_params, error, root=0)
        else:
            basis_params = self.prior.cov.rand_expans(num_basis, rng=rng)
        basis = blm.basis.Fourier(basis_params)
        prior = blm.prior.Gauss(num_basis)
        lik = blm.lik.Gauss(
            blm.lik.Linear(basis, bias=self.prior.get_mean(1)),
            blm.lik.Cov(self.lik.params),
        )
        blr = blm.core.Model(lik, prior)

        return blr

    def eval_marlik(self, params, X, t, N=None, rng=None):
        """
        Evaluating marginal likelihood.

        Parameters
        ----------
        params: numpy.ndarray
            Parameters.
        X: numpy.ndarray
            N x d dimensional matrix. Each row of X denotes the d-dimensional feature vector of search candidate.
        t:  numpy.ndarray
            N dimensional array.
            The negative energy of each search candidate (value of the objective function to be optimized).
        N: int
            Total number of subset data (if not specified, all dataset is used)
        Returns
        -------
            marlik: float
            Marginal likelihood.
        """
        subX, subt = self.sub_sampling(X, t, N, rng=rng)
        if self.inf == "exact":
            marlik = inf.exact.eval_marlik(self, subX, subt, params=params)
        else:
            pass

        return marlik

    def get_grad_marlik(self, params, X, t, N=None, rng=None):
        """
        Evaluating gradiant of marginal likelihood.

        Parameters
        ----------
        params: numpy.ndarray
            Parameters.
        X: numpy.ndarray
            N x d dimensional matrix. Each row of X denotes the d-dimensional feature vector of search candidate.
        t:  numpy.ndarray
            N dimensional array.
            The negative energy of each search candidate (value of the objective function to be optimized).
        N: int
            Total number of subset data (if not specified, all dataset is used)

        Returns
        -------
        grad_marlik: numpy.ndarray
            Gradiant of marginal likelihood.
        """
        subX, subt = self.sub_sampling(X, t, N, rng=rng)
        if self.inf == "exact":
            grad_marlik = inf.exact.get_grad_marlik(self, subX, subt, params=params)
        return grad_marlik

    def get_params_bound(self):
        """
        Getting boundary of the parameters.

        Returns
        -------
        bound: list
            An array with the tuple (min_params, max_params).
        """
        if self.lik.num_params != 0:
            bound = self.lik.get_params_bound()

        if self.prior.mean.num_params != 0:
            bound.extend(self.prior.mean.get_params_bound())

        if self.prior.cov.num_params != 0:
            bound.extend(self.prior.cov.get_params_bound())
        return bound

    def prepare(self, X, t, params=None):
        """

        Parameters
        ----------
        X: numpy.ndarray
            N x d dimensional matrix. Each row of X denotes the d-dimensional feature vector of search candidate.

        t:  numpy.ndarray
            N dimensional array.
            The negative energy of each search candidate (value of the objective function to be optimized).
        params: numpy.ndarray
            Parameters.
        """
        if params is None:
            params = np.copy(self.params)
        if self.inf == "exact":
            self.stats = inf.exact.prepare(self, X, t, params)
        else:
            pass

    def get_post_fmean(self, X, Z, params=None):
        """
        Calculating posterior mean of model (function)

        Parameters
        ==========
        X: numpy.ndarray
            inputs
        Z: numpy.ndarray
            feature maps
        params: numpy.ndarray
            Parameters
        See also
        ========
        physbo.gp.inf.exact.get_post_fmean
        """
        if params is None:
            params = np.copy(self.params)

        if self.inf == "exact":
            post_fmu = inf.exact.get_post_fmean(self, X, Z, params)

        return post_fmu

    def get_post_fcov(self, X, Z, params=None, diag=True):
        """
        Calculating posterior covariance matrix of model (function)

        Parameters
        ----------
        X: numpy.ndarray
            inputs
        Z: numpy.ndarray
            feature maps
        params: numpy.ndarray
            Parameters
        diag: bool
            If true, only variances (diagonal elements) are returned.

        Returns
        -------
        numpy.ndarray
            Returned shape is (num_points) if diag=true, (num_points, num_points) if diag=false,
            where num_points is the number of points in X.

        """
        if params is None:
            params = np.copy(self.params)

        if self.inf == "exact":
            post_fcov = inf.exact.get_post_fcov(self, X, Z, params, diag)

        return post_fcov

    def draw_function_sample(self, X, num_basis, alpha=1.0, rng=None):
        """Draw a function using random features and exact conditioning.

        Parameters
        ----------
        X: numpy.ndarray
            Training inputs of shape (n, d), matching the prepared statistics.
        num_basis: int
            Number of random Fourier features, m.
        alpha: float, optional
            Scale of deviations from the posterior mean (default: 1.0).
        rng: rng object, optional
            Random generator (default: global numpy.random state).

        Returns
        -------
        FunctionSample
            Opaque, pickleable function sample with m features and n
            correction coefficients.

        Raises
        ------
        ValueError
            If the kernel has no rand_expans method.

        Notes
        -----
        Requires exact inference, a constant prior mean, a Gaussian
        likelihood, and prepared statistics (U, a) for X with the current
        parameters. The kernel's rand_expans(num_basis, rng=...) must
        return (W, b, amp), with shapes (m, d), (m,), and scalar, such that
        the expected feature inner product equals get_cov with the same
        parameters. Only method availability is checked; custom kernels
        violating this condition have no moment guarantees. gp.cov.Gauss
        satisfies it. The prior sample uses random features, while the
        data correction uses the exact kernel.
        """
        if not hasattr(self.prior.cov, "rand_expans"):
            raise ValueError(
                "Thompson sampling in a continuous space needs a kernel "
                "with rand_expans; got " + type(self.prior.cov).__name__
            )
        rng = get_rng(rng)
        # Reusing cached features would lose the posterior second-moment
        # agreement after averaging over independently drawn bases.
        basis_params = self.prior.cov.rand_expans(num_basis, rng=rng)
        basis = blm.basis.Fourier(basis_params)
        theta = rng.standard_normal(num_basis)
        # Omitting jitter here would underestimate the posterior covariance
        # because the prepared Cholesky factor includes it.
        eps = np.sqrt(self.lik.trans_params() ** 2 + 1e-8) * rng.standard_normal(
            X.shape[0]
        )
        U, a = self.stats
        residual = basis.get_basis(X).dot(theta) + eps
        correction = a - alpha * scipy.linalg.cho_solve(
            (U, False), residual, check_finite=False
        )
        return FunctionSample(basis_params, alpha * theta, correction)

    def evaluate_function_sample(self, sample, X, Z):
        """Evaluate a fixed function sample without consuming random numbers.

        Parameters
        ----------
        sample: FunctionSample
            Opaque value returned by draw_function_sample.
        X: numpy.ndarray
            Training inputs of shape (n, d) used to draw the sample.
        Z: numpy.ndarray
            Evaluation inputs of shape (ntest, d).

        Returns
        -------
        numpy.ndarray
            Function values of shape (ntest,).

        Notes
        -----
        Requires the same training inputs and model parameters used to draw
        the sample, exact inference, a Gaussian likelihood, and a constant
        prior mean. The kernel's random features must have expected inner
        products equal to get_cov; see draw_function_sample for the
        rand_expans contract. Prepared statistics are not needed to evaluate.
        """
        basis = blm.basis.Fourier(sample.basis_params)
        return (
            self.prior.get_mean(Z.shape[0])
            + basis.get_basis(Z).dot(sample.weights)
            + self.prior.get_cov(Z, X).dot(sample.correction)
        )

    def post_sampling(self, X, Z, params=None, N=1, alpha=1, rng=None):
        """
        draws samples of mean value of model

        Parameters
        ==========
        X: numpy.ndarray
            inputs
        Z: numpy.ndarray
            feature maps
        N: int
            number of samples
            (default: 1)
        alpha: float
            noise for sampling source
        Returns
        =======
        numpy.ndarray
        """
        if params is None:
            params = np.copy(self.params)

        rng = get_rng(rng)
        fmean = self.get_post_fmean(X, Z, params=None)
        fcov = self.get_post_fcov(X, Z, params=None, diag=False)
        if alpha != 1:
            fcov *= alpha**2
        return draw_multivariate_normal(fmean, fcov, N, rng=rng)

    def predict_sampling(self, X, Z, params=None, N=1, rng=None):
        """

        Parameters
        ----------
        X: numpy.ndarray
            training datasets
        Z: numpy.ndarray
            input for sampling objective values
        params: numpy.ndarray
            Parameters
        N: int
            number of samples
            (default: 1)

        Returns
        -------
        numpy.ndarray (N x len(Z))

        """
        if params is None:
            params = np.copy(self.params)

        rng = get_rng(rng)
        ndata = Z.shape[0]
        if ndata == 0:
            return np.zeros((N, 0))
        fmean = self.get_post_fmean(X, Z, params=None)
        fcov = self.get_post_fcov(X, Z, params=None, diag=False)
        # add the noise variance to the diagonal elements in place
        # instead of adding the dense matrix self.lik.get_cov(ndata)
        fcov[np.diag_indices_from(fcov)] += self.lik.trans_params() ** 2

        return draw_multivariate_normal(fmean, fcov, N, rng=rng)

    def print_params(self):
        """
        Printing parameters
        """
        print("\n")
        if self.lik.num_params != 0:
            print("likelihood parameter =  ", self.lik.params)

        if self.prior.mean.num_params != 0:
            print("mean parameter in GP prior: ", self.prior.mean.params)

        print("covariance parameter in GP prior: ", self.prior.cov.params)
        print("\n")

    def get_cand_params(self, X, t, rng=None):
        """
        Getting candidate for parameters

        Parameters
        ----------
        X: numpy.ndarray
            N x d dimensional matrix. Each row of X denotes the d-dimensional feature vector of search candidate.

        t:  numpy.ndarray
            N dimensional array.
            The negative energy of each search candidate (value of the objective function to be optimized).
        Returns
        -------
        params: numpy.ndarray
            Parameters
        """
        params = np.zeros(self.num_params)
        if self.lik.num_params != 0:
            params[0 : self.lik.num_params] = self.lik.get_cand_params(t)

        temp = self.lik.num_params

        if self.prior.mean.num_params != 0:
            params[temp : temp + self.prior.mean.num_params] = (
                self.prior.mean.get_cand_params(t)
            )

        temp += self.prior.mean.num_params

        if self.prior.cov.num_params != 0:
            params[temp:] = self.prior.cov.get_cand_params(X, t, rng=rng)

        return params

    def fit(self, X, t, config, comm=None, rng=None):
        """
        Fitting function (update parameters)

        Parameters
        ----------
        X: numpy.ndarray
            N x d dimensional matrix. Each row of X denotes the d-dimensional feature vector of search candidate.

        t:  numpy.ndarray
            N dimensional array.
            The negative energy of each search candidate (value of the objective function to be optimized).
        config: physbo.misc.set_config object
        comm: MPI.Comm
            MPI communicator

        """
        method = config.learning.method

        def learn():
            if method == "adam":
                adam = learning.Adam(self, config, rng=rng)
                params = adam.run(X, t)

            if method in ("bfgs", "batch"):
                bfgs = learning.Batch(self, config, rng=rng)
                params = bfgs.run(X, t)
            return params

        if comm is not None:
            # the parameters of rank 0 are used; learning starts from random
            # parameters, which differ between the processes
            params, error = _mpi.call(comm, learn)
            params = _mpi.bcast(comm, params, error, root=0)
        else:
            params = learn()

        self.set_params(params)

    def get_permutation_importance(
        self, X, t, n_perm: int, comm=None, split_features_parallel=False, rng=None
    ):
        """
        Calculating permutation importance of model

        Parameters
        ----------
        X: numpy.ndarray
            N x d dimensional matrix. Each row of X denotes the d-dimensional feature vector of search candidate.
        t:  numpy.ndarray
            N dimensional array.
            The negative energy of each search candidate (value of the objective function to be optimized).
        n_perm: int
            Number of permutations
        comm: MPI.Comm
            MPI communicator

        Returns
        =======
        numpy.ndarray
            importance_mean
        numpy.ndarray
            importance_std
        """
        return get_permutation_importance(
            self,
            X,
            t,
            n_perm,
            comm=comm,
            split_features_parallel=split_features_parallel,
            rng=rng,
        )


class SFS(Model):
    def __init__(self, lik, mean, cov, inf="exact", config=None):
        super().__init__(lik, mean, cov, inf)

        self.config = config

    def prepare(self, X, t, params=None):
        return super().prepare(X, t, params)

    def fit(self, X, t):
        """
        Fitting function (update parameters)

        Parameters
        ----------
        X: numpy.ndarray
            N x d dimensional matrix. Each row of X denotes the d-dimensional feature vector of search candidate.

        t:  numpy.ndarray
            N dimensional array.
            The negative energy of each search candidate (value of the objective function to be optimized).
        config: physbo.misc.SetConfig object

        """
        # config = SetConfig()
        method = self.config.learning.method

        if method == "adam":
            adam = learning.Adam(self, self.config)
            params = adam.run(X, t)

        if method in ("bfgs", "batch"):
            bfgs = learning.Batch(self, self.config)
            params = bfgs.run(X, t)

        self.set_params(params)

        self.prepare(X, t, params=None)

        self.xtrain = X

    def get_post_fmean(self, X, Z, params=None):
        return super().get_post_fmean(X, Z, params)

    def predict(self, Z, params=None):
        """
        Calculating posterior mean of model (function)

        Parameters
        ==========
        X: numpy.ndarray
            inputs
        Z: numpy.ndarray
            feature maps
        params: numpy.ndarray
            Parameters
        See also
        ========
        physbo.gp.inf.exact.get_post_fmean
        """

        if params is None:
            params = np.copy(self.params)

        if self.inf == "exact":
            post_fmu = inf.exact.get_post_fmean(self, self.xtrain, Z, params)

        return post_fmu

    def get_params(self, deep=True):
        mean = self.prior.mean
        cov = self.prior.cov
        config = self.config

        return {"lik": self.lik, "mean": mean, "cov": cov, "config": config}
