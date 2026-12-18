.. _chap_algorithm:

Algorithm
=====================
This section describes an overview of Bayesian optimization. For technical details, please refer to `this reference  <https://github.com/tsudalab/combo/blob/master/docs/combo_document.pdf>`_ .

Bayesian optimization
---------------------
Bayesian optimization is a method that can be used in complex simulations or real-world experimental tasks where the evaluation of the objective function (e.g., property values) is very costly. In other words, Bayesian optimization solves the problem of finding explanatory variables (material composition, structure, process and simulation parameters, etc.) that have a better objective function (material properties, etc.) with as few experiments and simulations as possible. In Bayesian optimization, we start from a situation where we have a list of candidates for the explanatory variables to be searched (represented by the vector :math:`{\bf x}`). Then, from among the candidates, the one that is expected to improve the objective function :math:`y` is selected by making good use of prediction by machine learning (using Gaussian process regression). We then evaluate the value of the objective function by performing experiments and simulations on the candidates. By repeating the process of selection by machine learning and evaluation by experimental simulation, optimization can be achieved in as few times as possible.

The details of the Bayesian optimization algorithm are described below.

- Step1: Initialization

Prepare the space to be explored in advance. In other words, list up the composition, structure, process, simulation parameters, etc. of the candidate materials as a vector :math:`{\bf x}`. At this stage, the value of the objective function is not known. A few candidates are chosen as initial conditions and  the value of the objective function :math:`y` is estimated by experiment or simulation. This gives us the training data :math:`D = \{ {\bf x}_i, y_i \}_{(i=1, \cdots, N)}` with the explanatory variables :math:`{\bf x}` and the objective function :math:`y`.

- Step2: Selection of candidates

Using the training data, learn a Gaussian process. For Gaussian process, the mean of the predictions at arbitary :math:`{\bf x}` is :math:`\mu_c ({\bf x})` and the variance is :math:`\sigma_c ({\bf x})` are given as follows

.. math::
   
   \mu_c ({\bf x}) &= {\bf k}({\bf x})^T (K+\sigma^2 I)^{-1}{\bf y},

   \sigma_c({\bf x}) &= k({\bf x}, {\bf x}) + \sigma^2 - {\bf k}({\bf x})^T  (K+\sigma^2 I)^{-1}{\bf k}({\bf x}),

where :math:`k({\bf x}, {\bf x}')` is a function called as a kernel, and it represents the similarity of two vectors. In general, the following Gaussian kernel is used:

.. math::

   k({\bf x}, {\bf x}') = \exp \left[ -\frac{1}{2\eta^2}||{\bf x} - {\bf x}'||^2 \right].

Using this kernel function, :math:`{\bf k}({\bf x})` and :math:`K` are computed as follows

.. math::
   
   {\bf k}({\bf x}) = \left( k({\bf x}_1, {\bf x}), k({\bf x}_2, {\bf x}), \cdots, k({\bf x}_N, {\bf x}) \right)^\top

.. math::
   :nowrap:

    \[
    K = \left(
    \begin{array}{cccc}
       k({\bf x}_1, {\bf x}_1) & k({\bf x}_1, {\bf x}_2) & \ldots &  k({\bf x}_1, {\bf x}_N) \\
       k({\bf x}_2, {\bf x}_1) & k({\bf x}_2, {\bf x}_2) & \ldots &  k({\bf x}_2, {\bf x}_N) \\
      \vdots & \vdots & \ddots & \vdots \\
       k({\bf x}_N, {\bf x}_1) & k({\bf x}_N, {\bf x}_2) & \ldots &  k({\bf x}_N, {\bf x}_N)
    \end{array}
    \right)
    \]

For all candidates that have not yet been tested or simulated, the prediction :math:`\mu_c ({\bf x})` and the variance associated with the uncertainty of the prediction :math:`\sigma_c ({\bf x})` are estimated. Using this, the acquisition function is calculated. Then, the candidate :math:`{\bf x}^*` is selected that maximizes the acquisition function from among the candidates for which we do not yet know the value of the objective function. In this case, :math:`\sigma` and :math:`\eta` are called hyperparameters, and PHYSBO will automatically set the best value.

As an acquisition function, for example, Maximum Probability of Improvement (PI) and Maximum Expected Improvement (EI) are useful.
The score of PI is defined as follows.

.. math::

   \text{PI} (\mathbf{x}) = \Phi (z (\mathbf{x})), \ \ \ z(\mathbf{x}) = \frac{\mu_c (\mathbf{x}) - y_{\max}}{\sigma_c (\mathbf{x})},
   
where :math:`\Phi(\cdot)` is the cumulative distribution function.
The PI score represents the probability of exceeding the maximum :math:`y_{\max}` of the currently obtained :math:`y`.
In addition, the EI score is the expected value of the difference between the predicted value and the current maximum :math:`y_{\max}` and is given by

.. math::

   \text{EI} (\mathbf{x}) = [\mu_c (\mathbf{x})-y_{\max}] \Phi (z (\mathbf{x})) + \sigma_c (\mathbf{x}) \phi (z (\mathbf{x})), \ \ \ z(\mathbf{x}) = \frac{\mu_c (\mathbf{x}) - y_{\max}}{\sigma_c (\mathbf{x})},

where :math:`\phi(\cdot)` is a probability density function.

The Upper Confidence Bound (UCB) is also available. Its score is given by

.. math::

   \text{UCB} (\mathbf{x}) = \mu_c (\mathbf{x}) + \beta \, \sigma_c (\mathbf{x}),

where :math:`\beta \geq 0` is a trade-off parameter between exploitation and
exploration. A larger :math:`\beta` puts more weight on the uncertainty
:math:`\sigma_c (\mathbf{x})` (exploration), while :math:`\beta = 0` reduces to
greedy exploitation of the posterior mean :math:`\mu_c (\mathbf{x})`.

In ``range`` and ``range_unified``, the built-in Thompson sampling score
fixes one posterior function sample throughout each optimizer call, even in
serial runs. Later points in a batch use one fixed sample for each model
with virtual observations. A BLM uses sampled posterior weights. A GP
approximates the prior sample with random features and applies the data
correction with the exact kernel
(pathwise conditioning; `Wilson et al., ICML 2020 <https://proceedings.mlr.press/v119/wilson20a.html>`_).
Pass
``physbo.search.score.ThompsonSampling(num_basis=1000)`` to set a positive
number of features. This setting differs from ``num_rand_basis``, which
replaces the GP with a BLM. A kernel without ``rand_expans`` raises
``ValueError``. Only built-in ``ThompsonSampling`` instances and their
subclasses are fixed; user callables keep their own behavior. Direct calls
to ``get_score("TS", xs=...)`` continue to draw a new joint sample over the
supplied points on each call.

.. note::

   Select the acquisition function with ``score`` in ``bayes_search`` or
   ``mode`` in ``get_score``: a built-in name (``"TS"``, ``"EI"``, ``"PI"``,
   ``"UCB"``) or a callable. For string ``"TS"``, ``config.search.alpha`` sets
   the sampling scale in ``bayes_search``.

   The classes in ``physbo.search.score`` store parameters in their constructors:
   ``ExpectedImprovement(fmax=None)``, ``ProbabilityOfImprovement(fmax=None)``,
   ``ThompsonSampling(alpha=1.0)`` and ``UpperConfidenceBound(beta=1.0)``.
   The following UCB specifications are equivalent (``ucb_beta`` defaults to ``1.0``):

   .. code-block:: python

      policy.bayes_search(
          max_num_probes=10, simulator=sim, score="UCB", ucb_beta=2.0
      )
      policy.bayes_search(
          max_num_probes=10, simulator=sim,
          score=physbo.search.score.UpperConfidenceBound(beta=2.0)
      )

   UCB is available for single-objective optimization (``discrete``,
   ``discrete_unified``, ``range`` and ``range_unified``).
   A custom callable returns a NumPy array of shape ``(test.X.shape[0],)``;
   larger values are preferred:

   .. code-block:: python

      import numpy as np

      def my_score(predictor, training, test):
          mean = predictor.get_post_fmean(training, test)
          variance = predictor.get_post_fcov(training, test)
          return (mean + 0.5 * np.sqrt(variance)).flatten()

      policy.bayes_search(max_num_probes=10, simulator=sim, score=my_score)

   For multi-objective optimization (``discrete_multi`` / ``range_multi``),
   the callable is invoked as ``score(predictor_list, training, test, pareto)``;
   built-in classes are in ``physbo.search.score_multi``.
   Thompson sampling (``"TS"``) is available in ``discrete_multi`` only:
   it chooses a point of the Pareto front of a posterior sample over the
   set of candidates, while ``range_multi`` scores one point at a time, so
   ``bayes_search`` of ``range_multi`` raises ``ValueError`` for it. In a
   continuous space, use ``"EHVI"`` or ``"HVPI"``, or ``range_unified``
   with ``physbo.search.unify.ParEGO`` and ``score="TS"``.


- Step3: Experiment (Simulation)

Perform an experiment or simulation on the candidate :math:`{\bf x}^*` with the largest acquisition function selected in step 2, and estimate the objective function value :math:`y`. This will add one more piece of training data. Repeat steps 2 and 3 to search for candidates with good scores.

Accelerating Bayesian Optimization with PHYSBO
-----------------------------------------------

In PHYSBO, random feature map, Thompson sampling, and Cholesky decomposition are used to accelerate the calculation of Bayesian optimization.
First, the random feature map is introduced.
By introducing the random feature map :math:`\phi (\mathbf{x})`, we can approximate the Gaussian kernel :math:`k(\mathbf{x},\mathbf{x}')` as follows.

.. math::

   k(\mathbf{x},\mathbf{x}') = \exp \left[ - \frac{1}{2 \eta^2} \| \mathbf{x} -\mathbf{x}' \| \right]^2  \simeq \phi (\mathbf{x})^\top \phi(\mathbf{x}') \\
   \phi (\mathbf{x}) = \left( z_{\omega_1, b_1} (\mathbf{x}/\eta),..., z_{\omega_l, b_l} (\mathbf{x}/\eta) \right)^\top,

where :math:`z_{\omega, b} (\mathbf{x}) = \sqrt{2} \cos (\boldsymbol{\omega}^\top \mathbf{x}+b)`.
Then, :math:`\boldsymbol{\omega}` is generated from :math:`p(\boldsymbol{\omega}) = (2\pi)^{-d/2} \exp (-\|\boldsymbol{\omega}\|^2/2)` and :math:`b` is chosen uniformly from :math:`[0, 2 \pi]` is chosen uniformly from :math:`[0, 2 \pi]`.
This approximation is strictly valid in the limit of :math:`l \to \infty`, where the value of :math:`l` is the dimension of the random feature map.

 :math:`\Phi` can be represented as a :math:`l` row :math:`n` column matrix with :math:`\phi(\mathbf{x}_i)` in each column by :math:`\mathbf{x}` vector of training data as follows:

.. math::

   \Phi = ( \phi(\mathbf{x}_1),..., \phi(\mathbf{x}_n) ).

It is seen that the following relation is satisfied:

.. math::

   \mathbf{k} (\mathbf{x}) = \Phi^\top \phi(\mathbf{x}) \\
   K= \Phi^\top \Phi.

Next, a method that uses Thompson sampling to make the computation time for candidate prediction :math:`O(l)` is introduced.
Note that using EI or PI will result in :math:`O(l^2)` because of the need to evaluate the variance.
In order to perform Thompson sampling, the Bayesian linear model defined below is used.

.. math::

   y = \mathbf{w}^\top \phi (\mathbf{x}),

where :math:`\phi(\mathbf{x})` is random feature map described above and :math:`\mathbf{w}` is a coefficient vector.
In a Gaussian process, when the training data :math:`D` is given, this :math:`\mathbf{w}` is determined to follow the following Gaussian distribution.

.. math::

   p(\mathbf{w}|D) = \mathcal{N} (\boldsymbol{\mu}, \Sigma) \\
   \boldsymbol{\mu} = (\Phi \Phi^\top + \sigma^2 I)^{-1} \Phi \mathbf{y} \\
   \Sigma = \sigma^2 (\Phi \Phi^\top + \sigma^2 I)^{-1}

In Thompson sampling, one coefficient vector is sampled according to this posterior probability distribution and set to :math:`\mathbf{w}^*`, which represents the acquisition function as follows

.. math::

   \text{TS} (\mathbf{x}) = {\mathbf{w}^*}^\top \phi (\mathbf{x}).

The :math:`\mathbf{x}^*` that maximizes :math:`\text{TS} (\mathbf{x})`  will be selected as the next candidate.
In this case, :math:`\phi (\mathbf{x})` is an :math:`l` dimensional vector, so the acquisition function can be computed with :math:`O(l)`.

Next, the manner for accelerating the sampling of :math:`\mathbf{w}` is introduced.
The matrix :math:`A` is defined as follows.

.. math::

   A = \frac{1}{\sigma^2} \Phi \Phi^\top +I

Then the posterior probability distribution is given as

.. math::

   p(\mathbf{w}|D) = \mathcal{N} \left( \frac{1}{\sigma^2} A^{-1} \Phi \mathbf{y}, A^{-1} \right).

Therefore, in order to sample :math:`\mathbf{w}`, we need to calculate :math:`A^{-1}`.
Now consider the case of the newly added :math:`(\mathbf{x}', y')` in the Bayesian optimization iteration.
With the addition of this data, the matrix :math:`A` is updated as

.. math::

   A' = A + \frac{1}{\sigma^2} \phi (\mathbf{x}') \phi (\mathbf{x}')^\top.

This update can be done using the Cholesky decomposition ( :math:`A= L^\top L` ), which reduces the time it takes to compute :math:`A^{-1}` to :math:`O(l^2)`.
If we compute :math:`A^{-1}` at every step, the numerical cost becomes :math:`O(l^3)`.
The :math:`\mathbf{w}` is obtained by 

.. math::

   \mathbf{w}^* = \boldsymbol{\mu} + \mathbf{w}_0,

where  :math:`\mathbf{w}_0` is sampled from :math:`\mathcal{N} (0,A^{-1})` and :math:`\boldsymbol{\mu}` is calculated by

.. math::

   L^\top L \boldsymbol{\mu} = \frac{1}{\sigma^2} \Phi \mathbf{y}.

By using these techniques, a computation time becomes almost linear in the number of training data.


Importance of Explanatory Variables in Regression Models
---------------------------------------------------------

The importance of explanatory variables (features) in a regression model :math:`f(\mathbf{x})` can be evaluated by assessing how much the model's prediction accuracy deteriorates when each explanatory variable is randomly permuted in the test data.

Let the number of explanatory variables (the dimension of the search space) be :math:`D`, and the number of test data samples be :math:`N`.
In this case, the input of the test data is represented by a matrix :math:`\mathbf{X}` of size :math:`N \times D`.
The output (objective function) is represented by an :math:`N`-dimensional vector :math:`\mathbf{y}`.
The prediction accuracy of the model is evaluated using the mean squared error (MSE) between the model output and the test data output.

First, compute the MSE for the original test data as a baseline for the model's prediction accuracy:

.. math::

   \text{MSE}^{\text{base}} = \frac{1}{N}  \| \mathbf{y} - f(\mathbf{X}) \|^2

To evaluate the importance of the :math:`a`-th explanatory variable, create a new dataset :math:`\mathbf{X}^{P}` in which only the :math:`a`-th column of the input data is permuted using a random permutation :math:`P` of :math:`N` elements:

.. math::

   X^{P}_{i,a} &= X_{P(i),a}\\
   X^{P}_{i,b} &= X_{i,b} \ \ \ \text{for} \ b \neq a

The test error for :math:`\mathbf{X}^{P}` is then:

.. math::

   \text{MSE}^{P}_{a} = \frac{1}{N}  \| \mathbf{y} - f(\mathbf{X}^{P}) \|^2

Permutation Importance (PI) is computed by generating :math:`N_\text{perm}` random permutations :math:`P` and averaging the MSE differences:

.. math::

   \text{PI}_{a} = \frac{1}{N_\text{perm}} \sum_{P} \text{MSE}^{P}_{a} - \text{MSE}^{\text{base}}

The larger the value of :math:`\text{PI}_{a}`, the more the model's prediction accuracy deteriorates due to the random permutation of variable :math:`a`, indicating that :math:`a` is an important feature.
