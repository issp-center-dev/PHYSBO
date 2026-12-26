# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2020- The University of Tokyo
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import scipy
import scipy.linalg
from ... import misc

# Added to the diagonal of the covariance of the training data before its
# Cholesky factorization. Not a literal at each use: the function sample of
# the model adds noise of the same variance, and a value that differs from
# the one in the prepared factor gives a sample of the wrong variance
# without any error.
JITTER = 1e-8


def eval_marlik(gp, X, t, params=None):
    """
    Evaluating marginal likelihood.

    Parameters
    ----------
    gp: physbo.gp.core.Model
    X: numpy.ndarray
        N x d dimensional matrix. Each row of X denotes the d-dimensional feature vector of search candidate.

    t:  numpy.ndarray
        N dimensional array.
        The negative energy of each search candidate (value of the objective function to be optimized).
    params: numpy.ndarray
        Parameters.

    Returns
    -------
    marlik: float
        Marginal likelihood.
    """
    ndata, ndims = X.shape
    lik_params, prior_params = gp.decomp_params(params)

    fmu = gp.prior.get_mean(ndata, params=prior_params)
    G = gp.prior.get_cov(X, params=prior_params)
    B = gp.lik.get_cov(ndata, params=lik_params)

    A = G + B + JITTER * np.identity(ndata)
    res = t - fmu
    U = scipy.linalg.cholesky(A, check_finite=False)
    alpha = scipy.linalg.solve_triangular(
        U.transpose(), res, lower=True, overwrite_b=False, check_finite=False
    )
    marlik = (
        0.5 * ndata * np.log(2 * np.pi)
        + np.sum(np.log(np.diag(U)))
        + 0.5 * np.inner(alpha, alpha)
    )
    return marlik


def get_grad_marlik(gp, X, t, params=None):
    """
    Evaluating gradiant of marginal likelihood.

    Parameters
    ----------
    gp: physbo.gp.core.Model
    X: numpy.ndarray
        N x d dimensional matrix. Each row of X denotes the d-dimensional feature vector of search candidate.

    t:  numpy.ndarray
        N dimensional array.
        The negative energy of each search candidate (value of the objective function to be optimized).
    params: numpy.ndarray
        Parameters.

    Returns
    -------
    grad_marlik: numpy.ndarray
        Gradiant of marginal likelihood.
    """
    ndata, ndims = X.shape
    lik_params, prior_params = gp.decomp_params(params)

    fmu = gp.prior.get_mean(ndata, prior_params)
    G = gp.prior.get_cov(X, params=prior_params)
    B = gp.lik.get_cov(ndata, lik_params)

    A = G + B + JITTER * np.identity(ndata)
    U = scipy.linalg.cholesky(A, check_finite=False)
    res = t - fmu
    alpha = misc.gauss_elim(U, res)
    # Invert A from its Cholesky factor U (A = U^T U, upper) with dpotri
    # (~2n^3/3 flops) instead of an LU-based inverse with scipy.linalg.inv;
    # dpotri fills the upper triangle only.
    invA, info = scipy.linalg.lapack.dpotri(U, lower=0)
    if info != 0:
        raise np.linalg.LinAlgError("dpotri failed with info = %d" % info)
    invA = np.triu(invA) + np.triu(invA, 1).T

    grad_marlik = np.zeros(gp.num_params)

    """ lik """
    if gp.lik.num_params != 0:
        lik_grad = gp.lik.get_grad(ndata, lik_params)
        temp = lik_grad.dot(alpha)
        grad_marlik[0 : gp.lik.num_params] = -0.5 * temp.dot(
            alpha
        ) + 0.5 * misc.traceAB2(invA, lik_grad)

    ntemp = gp.lik.num_params
    """ prior """
    if gp.prior.mean.num_params != 0:
        mean_grad = gp.prior.get_grad_mean(ndata, prior_params)
        grad_marlik[ntemp : ntemp + gp.prior.mean.num_params] = -np.inner(
            alpha, mean_grad
        )

    ntemp += gp.prior.mean.num_params

    if gp.prior.cov.num_params != 0:
        cov_grad = gp.prior.get_grad_cov(X, prior_params)
        temp = cov_grad.dot(alpha)
        grad_marlik[ntemp:] = -0.5 * temp.dot(alpha) + 0.5 * misc.traceAB3(
            invA, cov_grad
        )

    return grad_marlik


def prepare(gp, X, t, params=None):
    """

    Parameters
    ----------
    gp: physbo.gp.core.Model
    X: numpy.ndarray
        N x d dimensional matrix. Each row of X denotes the d-dimensional feature vector of search candidate.

    t:  numpy.ndarray
        N dimensional array.
        The negative energy of each search candidate (value of the objective function to be optimized).
    params: numpy.ndarray
        Parameters.

    Returns
    -------
    stats: tupple
    """
    ndata = X.shape[0]
    # ndims = X.shape[1]

    if params is None:
        params = np.copy(gp.params)

    lik_params, prior_params = gp.decomp_params(params)

    G = gp.prior.get_cov(X, params=prior_params)
    fmu = gp.prior.get_mean(ndata, params=prior_params)
    B = gp.lik.get_cov(ndata, params=lik_params)
    A = G + B + JITTER * np.identity(ndata)
    U = scipy.linalg.cholesky(A, check_finite=False)
    residual = t - fmu
    alpha = misc.gauss_elim(U, residual)
    stats = (U, alpha)

    return stats


def get_post_fmean(gp, X, Z, params=None):
    """
    Calculating the mean of posterior

    Parameters
    ----------
    gp: physbo.gp.core.Model
    X: numpy.ndarray
        N x d dimensional matrix. Each row of X denotes the d-dimensional feature vector of search candidate.
    Z: numpy.ndarray
        N x d dimensional matrix. Each row of Z denotes the d-dimensional feature vector of tests.
    params: numpy.ndarray
        Parameters.

    Returns
    -------
    numpy.ndarray
    """

    ntest = Z.shape[0]

    lik_params, prior_params = gp.decomp_params(params)

    alpha = gp.stats[1]

    fmu = gp.prior.get_mean(ntest)
    G = gp.prior.get_cov(X=Z, Z=X, params=prior_params)

    return G.dot(alpha) + fmu


def get_post_fcov(gp, X, Z, params=None, diag=True):
    """
    Calculating the covariance of posterior

    Parameters
    ----------
    gp: physbo.gp.core.Model
    X: numpy.ndarray
        N x d dimensional matrix. Each row of X denotes the d-dimensional feature vector of search candidate.
    Z: numpy.ndarray
        N x d dimensional matrix. Each row of Z denotes the d-dimensional feature vector of tests.
    params: numpy.ndarray
        Parameters.
    diag: bool
        If true, only variances (diagonal elements) are returned.

    Returns
    -------
        numpy.ndarray
            Returned shape is (num_points) if diag=true, (num_points, num_points) if diag=false,
            where num_points is the number of points in X.
    """

    lik_params, prior_params = gp.decomp_params(params)

    U = gp.stats[0]
    # alpha = gp.stats[1]

    G = gp.prior.get_cov(X=X, Z=Z, params=prior_params)

    invUG = scipy.linalg.solve_triangular(
        U.transpose(), G, lower=True, overwrite_b=True, check_finite=False
    )

    if diag:
        diagK = gp.prior.get_cov(X=Z, params=prior_params, diag=True)
        diag_invUG2 = misc.diagAB(invUG.transpose(), invUG)
        post_cov = diagK - diag_invUG2
    else:
        post_cov = gp.prior.get_cov(X=Z, params=prior_params)
        # post_cov -= invUG^T @ invUG, computed row-block wise in place
        # to avoid allocating another (ntest x ntest) matrix
        ntest = post_cov.shape[0]
        block_size = max(1, (1 << 21) // max(ntest, 1))
        for i0 in range(0, ntest, block_size):
            i1 = min(i0 + block_size, ntest)
            post_cov[i0:i1] -= invUG[:, i0:i1].transpose() @ invUG

    return post_cov
