# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2020- The University of Tokyo
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import physbo.predictor

from .._validation import validate_num_basis


class Predictor(physbo.predictor.BasePredictor):
    """Predictor using Gaussian process"""

    def __init__(self, config, model=None):
        """

        Parameters
        ----------
        config: physbo.misc.SetConfig
        model: model object
            A default model is set as gp.core.Model

        See also
        ========
        physbo.predictor.BasePredictor
        """
        super(Predictor, self).__init__(config, model)

    def fit(self, training, num_basis=None, comm=None, objective_index=0, rng=None):
        """
        Fitting model to training dataset

        Parameters
        ----------
        training: physbo.variable
            dataset for training
        num_basis: int
            Not used for gp.model
            the number of basis (default: self.config.predict.num_basis)
        comm: MPI.Comm
            MPI communicator
        objective_index: int
            Index of objective column to use when training.t is 2D (default: 0)
        rng: rng object, optional
            random number generator (default: global numpy.random state)
        """
        if self.model.prior.cov.num_dim is None:
            self.model.prior.cov.num_dim = training.X.shape[1]
        # Extract 1D t for model fitting: if 2D, take specified column; if 1D, use as is
        t_fit = training.t[:, objective_index] if training.t.ndim == 2 else training.t
        self.model.fit(training.X, t_fit, self.config, comm=comm, rng=rng)
        self.delete_stats()

    def get_basis(self, *args, **kwds):
        """

        Parameters
        ----------
        args
        kwds

        Returns
        -------

        """
        pass

    def get_post_params(self, *args, **kwds):
        """

        Parameters
        ----------
        args
        kwds

        Returns
        -------

        """
        pass

    def update(self, training, test, objective_index=0):
        self.prepare(training, objective_index=objective_index)

    def prepare(self, training, objective_index=0):
        """
        Initializing model by using training data set

        Parameters
        ----------
        training: physbo.variable
            dataset for training
        objective_index: int
            Index of objective column to use when training.t is 2D (default: 0)

        """
        # Extract 1D t for model preparation: if 2D, take specified column; if 1D, use as is
        t_prep = training.t[:, objective_index] if training.t.ndim == 2 else training.t
        self.model.prepare(training.X, t_prep)

    def delete_stats(self):
        self.model.stats = None

    def get_post_fmean(self, training, test, objective_index=0):
        """
        Calculating posterior mean value of model

        Parameters
        ----------
        training: physbo.variable
            training dataset. If already trained, the model does not use this.
        test: physbo.variable
            inputs
        objective_index: int
            Index of objective column to use when training.t is 2D (default: 0)

        Returns
        -------
        numpy.ndarray

        """
        if self.model.stats is None:
            self.prepare(training, objective_index=objective_index)
        return self.model.get_post_fmean(training.X, test.X)

    def get_post_fcov(self, training, test, diag=True, objective_index=0):
        """
        Calculating posterior variance-covariance matrix of model

        Parameters
        ----------
        training: physbo.variable
            training dataset. If already trained, the model does not use this.
        test: physbo.variable
            inputs
        diag: bool
            If true, only variances (diagonal elements) are returned.
        objective_index: int
            Index of objective column to use when training.t is 2D (default: 0)

        Returns
        -------
        numpy.ndarray
            Returned shape is (num_points) if diag=true, (num_points, num_points) if diag=false,
            where num_points is the number of points in test.

        """
        if self.model.stats is None:
            self.prepare(training, objective_index=objective_index)
        return self.model.get_post_fcov(training.X, test.X, diag=diag)

    def get_post_samples(self, training, test, alpha=1, objective_index=0, rng=None):
        """
        Drawing samples of mean values of model

        Parameters
        ----------
        training: physbo.variable
            training dataset. If already trained, the model does not use this.
        test: physbo.variable
            inputs (not used)
        alpha: float
            tuning parameter of the covariance by multiplying alpha**2 for np.random.multivariate_normal.
        objective_index: int
            Index of objective column to use when training.t is 2D (default: 0)
        Returns
        -------
        numpy.ndarray

        """
        if self.model.stats is None:
            self.prepare(training, objective_index=objective_index)
        return self.model.post_sampling(training.X, test.X, alpha=alpha, rng=rng)

    def draw_function_sample(
        self, training, num_basis, alpha=1.0, objective_index=0, rng=None
    ):
        """Draw one function sample, preparing missing statistics as needed.

        Parameters
        ----------
        training: physbo.Variable
            Training inputs X of shape (n, d) and targets t of shape (n,)
            or (n, nobjectives).
        num_basis: int
            Number of random Fourier features, m.
        alpha: float, optional
            Scale of deviations from the posterior mean (default: 1.0).
        objective_index: int, optional
            Target column used when preparing 2D targets (default: 0).
        rng: rng object, optional
            Random generator (default: global numpy.random state).

        Returns
        -------
        physbo.gp.core.FunctionSample
            Opaque, pickleable function sample.

        Notes
        -----
        The sample is the sum of a prior sample of random features and a
        correction by the data with the exact kernel (J. T. Wilson,
        V. Borovitskiy, A. Terenin, P. Mostowsky and M. P. Deisenroth,
        "Efficiently sampling functions from Gaussian process posteriors",
        Proceedings of the 37th International Conference on Machine
        Learning, PMLR 119:10292-10302, 2020).

        Requires exact inference, a Gaussian likelihood, and a constant
        prior mean. Existing statistics must match training and the current
        parameters. The kernel must provide rand_expans(num_basis, rng=...)
        returning (W, b, amp) of shapes (m, d), (m,), and scalar, whose
        expected feature inner product equals get_cov for the same
        parameters. gp.cov.Gauss satisfies this condition. Only method
        availability is checked; other custom kernels have no moment
        guarantees unless they satisfy this contract.
        """
        validate_num_basis(num_basis)
        if self.model.prior.cov.num_dim is None:
            self.model.prior.cov.num_dim = training.X.shape[1]
        if self.model.stats is None or (
            isinstance(self.model.stats, tuple) and len(self.model.stats) == 0
        ):
            self.prepare(training, objective_index=objective_index)
        return self.model.draw_function_sample(
            training.X, num_basis, alpha=alpha, rng=rng
        )

    def evaluate_function_sample(self, sample, training, test):
        """Evaluate a fixed function sample without consuming random numbers.

        Parameters
        ----------
        sample: physbo.gp.core.FunctionSample
            Opaque value returned by draw_function_sample.
        training: physbo.Variable
            Training inputs X of shape (n, d) used to draw the sample.
        test: physbo.Variable
            Evaluation inputs X of shape (ntest, d).

        Returns
        -------
        numpy.ndarray
            Function values of shape (ntest,).

        Notes
        -----
        Requires the same model parameters and training inputs as at draw
        time, including the kernel parameters and constant prior mean.
        Prepared statistics are not needed to evaluate.
        """
        return self.model.evaluate_function_sample(sample, training.X, test.X)

    def get_predict_samples(self, training, test, N=1, objective_index=0, rng=None):
        """
        Drawing samples of values of model

        Parameters
        ----------
        training: physbo.variable
            training dataset. If already trained, the model does not use this.
        test: physbo.variable
            inputs
        N: int
            number of samples
            (default: 1)
        objective_index: int
            Index of objective column to use when training.t is 2D (default: 0)

        Returns
        -------
        numpy.ndarray (N x len(test))

        """
        if self.model.stats is None:
            self.prepare(training, objective_index=objective_index)
        return self.model.predict_sampling(training.X, test.X, N=N, rng=rng)
