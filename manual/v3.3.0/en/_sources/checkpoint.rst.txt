.. _chap_checkpoint:

Checkpoint and restart
==================================

PHYSBO provides two ways to persist a search:

- ``policy.save()`` / ``policy.load()`` save the search *results*
  (history, training data, and predictor) into portable files.
  They are suitable for analyzing results later or for warm-starting a
  new search, and the files can be loaded by runs with a different
  number of MPI processes. They do **not** save the random number
  generator state, so a restarted run does not reproduce the
  uninterrupted one.
- The checkpoint API described here saves the *complete execution
  state*, including the random number generator, so that a suspended
  run can be resumed **bit-exactly**: the continued search selects
  exactly the same candidates as if it had never stopped.

Random number generator modes
----------------------------------

The checkpoint mechanism interacts with the ``rng`` argument of the
policies, whose two modes are described in :ref:`chap_random_numbers`.
In short:

.. code-block:: python

    # legacy mode (default): uses the global numpy.random state.
    # set_seed() seeds the global state, as in previous versions.
    policy = physbo.search.discrete.Policy(test_X=X)

    # Generator mode: the policy owns a numpy.random.Generator.
    # The state is stored on the policy itself.
    policy = physbo.search.discrete.Policy(test_X=X, rng=12345)

In the Generator mode the RNG state is part of the policy object, so
pickling the policy captures everything needed for exact resumption;
this includes the generator that the policy lends to a ``unify_method``
such as ``ParEGO`` when that object was not given a generator of its own.
A built-in score object (``physbo.search.score.ThompsonSampling``)
borrows the generator in the same way but is not part of the policy, so
after ``load_checkpoint`` pass the name ``"TS"`` or a new instance rather
than one created before the checkpoint, which still holds the generator
of the old policy object.
The ``constraint`` of a range policy is pickled with it as well, so it
must be picklable: a function defined at module level or a method of a
picklable object, not a lambda or a function defined inside another
function.
In the legacy mode the RNG state lives in the global ``numpy.random``
module; the checkpoint API captures and restores it explicitly (note
that loading a legacy-mode checkpoint therefore *sets the global
numpy.random state* as a side effect).

Saving and restoring a checkpoint
----------------------------------

.. code-block:: python

    import physbo

    policy = physbo.search.discrete.Policy(test_X=X, rng=12345)
    policy.random_search(max_num_probes=10, simulator=simulator)
    policy.bayes_search(max_num_probes=20, simulator=simulator, score="TS",
                        num_rand_basis=500)

    # save the complete execution state into a single file
    policy.save_checkpoint("search.ckpt")

    # ... later, possibly in a new process ...

    policy = physbo.search.discrete.Policy.load_checkpoint("search.ckpt")
    # continues exactly as if the run had never stopped
    policy.bayes_search(max_num_probes=20, simulator=simulator, score="TS",
                        num_rand_basis=500)

``load_checkpoint`` is a class method of the policy class that saved
the checkpoint; loading with a different policy class raises an error.
The checkpoint file records the PHYSBO version (a mismatch emits a
warning: bit-exact resumption is guaranteed only within the same
version) and the checkpoint format version.

A checkpoint is meant for resuming a run, not for keeping results. It
is guaranteed to be readable only by the minor version of PHYSBO that
wrote it: when the format changes, the format version is raised, a
file of another format version is refused with a ``RuntimeError``, and
no conversion is provided. To keep results across versions, use
``policy.save()`` / ``policy.load()``.

A checkpoint holds the complete policy. Besides the history, the
training data and the predictor, this includes the candidate set of a
discrete policy (``test_X`` and, with the Bayesian linear model, the
values of the basis functions at every candidate), so the size of the
file grows with the number of candidates times the number of basis
functions: for 100,000 candidates and ``num_rand_basis=500`` the basis
values alone take 400 MB. ``policy.save()`` does not store the
candidate set.

Usage under MPI
----------------------------------

``save_checkpoint`` and ``load_checkpoint`` are *collective*
operations: every rank must call them. The rank-local state (the
remaining candidates of each rank and its RNG state) is gathered, and
rank 0 writes a single file; on load, rank 0 reads the file and
broadcasts it. ``save_checkpoint`` returns on the other ranks as soon
as their state has been gathered, possibly before the file is complete;
a program that reads or copies the file on another rank must wait on a
barrier first. A following ``load_checkpoint`` needs no barrier, since
only rank 0 reads the file.

.. code-block:: python

    policy = physbo.search.discrete.Policy(test_X=X, comm=comm, rng=12345)
    policy.random_search(max_num_probes=10, simulator=simulator)
    policy.save_checkpoint("search.ckpt")     # all ranks call this

    # ... restart with the SAME number of MPI processes ...

    policy = physbo.search.discrete.Policy.load_checkpoint(
        "search.ckpt", comm=comm)             # all ranks call this

The resuming run must use the same number of MPI processes as the run
that saved the checkpoint; ``load_checkpoint`` raises an error
otherwise.

.. note::

   In the discrete policies with the BLM predictor
   (``num_rand_basis > 0``), Thompson sampling draws its posterior
   sample on rank 0 and broadcasts it, so the search result is
   independent of the number of ranks. With the GP predictor
   (``num_rand_basis == 0``), Thompson sampling in the discrete policies
   under MPI is a rank-local approximation and the result depends on the
   number of ranks; the BLM predictor is recommended for TS in the
   discrete policies under MPI. In ``range`` and ``range_unified``, rank 0
   draws the posterior sample of a proposal and broadcasts it with either
   predictor (see :doc:`random_numbers`).

Embedding PHYSBO in another application
----------------------------------------

Applications that embed PHYSBO (such as ODAT-SE) and have their own
checkpoint mechanism can simply pickle the policy as part of their own
state. The MPI communicator is excluded from the pickled state
automatically and must be re-attached with ``set_comm()`` after
restoring:

.. code-block:: python

    # saving (inside the host application's own checkpoint routine)
    state = {
        "step": step,
        "policy": self.policy,     # picklable; the communicator is excluded
        # ... other host state ...
    }
    with open(filename, "wb") as f:
        pickle.dump(state, f)

    # restoring
    with open(filename, "rb") as f:
        state = pickle.load(f)
    self.policy = state["policy"]
    self.policy.set_comm(self.mpicomm)   # re-attach the communicator

``set_comm()`` validates that the size and rank of the communicator
match the stored state. If the policy uses the Generator mode
(``rng=`` given), its RNG state is included in the pickle
automatically; in the legacy mode the host must additionally save and
restore ``numpy.random.get_state()`` itself (as ODAT-SE already does).

A pickled policy carries the format version of its state, like a
checkpoint file: unpickling a policy that was pickled by a version of
PHYSBO with another format raises a ``RuntimeError``. A policy restored
from a parallel run has no communicator until ``set_comm()`` is called;
``random_search`` and ``bayes_search`` raise a ``RuntimeError`` if it
is used without.
