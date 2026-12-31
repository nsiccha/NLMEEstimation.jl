# Changelog

All notable changes to NLMEEstimation.jl are documented here, newest first.

Every landing that adds or changes public API (an export, a keyword, a method,
or documented behaviour a dependant can rely on) bumps the patch digit in
`Project.toml` and adds its entry under a new heading at the top of this file.
An entry that breaks something a dependant relies on says **Breaking:** and
what to change. The minor digit, the breaking one in
[semantic versioning](https://semver.org/) before 1.0, has not moved yet.
A package that calls that API states the version as its floor, for example
`[compat] NLMEEstimation = "0.1.1"`. An environment that pins an older
NLMEEstimation commit is then refused when it resolves, with
`Unsatisfiable requirements detected for package NLMEEstimation`, instead of
failing or silently behaving differently at run time.

## 0.2.20

- `check_protocol` scales off-diagonal log-Cholesky covariance perturbations by
  each row's standard deviation and refines the finite-difference step by
  halving with Richardson extrapolation on a mismatch when checking a model's
  own Laplace gradients (`laplace_marginals_and_gradient`,
  `laplace_conditionals_and_population_gradient`, and
  `laplace_conditionals_and_gradients`). Previously a fixed `1e-4` step in the
  unscaled off-diagonal Cholesky entries could make central-difference
  truncation error exceed the `1e-5` tolerance at small random-effect standard
  deviations, rejecting an exact gradient. Failure messages now report the step
  size alongside the central difference. Tolerances and estimation are unchanged.

## 0.2.19

- `marginal_loglikelihood` preserves small random effects in mu-referenced
  models. Adding and subtracting the population mean could round away a
  subject's deviation and distort its prior density. This affected adaptive
  Gauss–Hermite quadrature (including Laplace), importance sampling and
  `covariance_step`. It could also make `check_protocol` reject a correct
  Laplace value supplied by the model.

## 0.2.18

- `check_protocol` names the subjects for which a model's own Laplace approximation
  (`laplace_marginals_and_gradient`) has no finite value. When
  `laplace_conditional_moments` reported the same `-Inf` and returned the start of its
  failed search as the mode, the check compared that start and said that it "is not a
  mode of the complete-data density". It fails as before, with the cause. A subject
  whose mode lies on a kink is left out here too, also when its value is `NaN`.

## 0.2.17

- `check_protocol` no longer stops with a `NonsmoothModeError` when a subject's mode
  lies on a kink of its complete-data density and the model supplies its own Laplace
  approximation (`provides_laplace_gradient` or `integrated_families`). Such a mode
  has no curvature and so no Laplace approximation to compare with. Those subjects
  are left out of that comparison and named in a warning; the others are compared as
  before. The error depended on the data and the checked point, and it kept fits from
  starting that need no curvature, such as `saem` with `StandardSAEMMH`. The model's
  own Laplace values at the subjects named are unchecked: do not rely on standard
  errors or integrated families that use them. Estimation is unchanged.

## 0.2.16

- **Breaking:** For models declaring `eta_hessian_sparsity`, `check_protocol`
  now checks the pattern without requesting dense Hessian blocks by default.
  To keep checking both on small subjects, pass `check_extra_hessian_blocks = true`.
  Models without a pattern still get block checks when `provides_eta_hessian`
  is true. Estimation is unchanged.

## 0.2.15

- `DualAveragingMALA(metric = :hessian)` uses the local curvature of every model
  that reports one. A model with a `RaggedNLMELayout` that declared
  `eta_hessian_sparsity` but no dense Hessian silently got the starting Ω. A
  declared pattern now gives the metric through a sparse Cholesky factor on
  either layout, so a subject with thousands of nested effects needs no dense
  matrix, also where the model provides dense blocks too. Seeded fits of such
  models with this kernel and metric change. The metric now asks a batched model
  for `conditional_loglikelihood_hessian_blocks`, which `provides_eta_hessian`
  promises; one that defines only the per-subject Hessian gets an `ArgumentError`.
- `check_protocol` compares a Gaussian model's η Jacobians with central
  differences of its moments, as its help said. It checked their sizes and
  that they are finite, so a wrong Jacobian passed and FOCE used it.
- `check_protocol(...; threads = true)` also evaluates
  `laplace_conditionals_and_gradients` at once for a model that integrates
  families. The chains of `saem` with `WarmupHMCNUTS(threads = true)` call that
  method, and a model that shares one mode search between calls passed the check.
- SAEM's Gaussian M-step is one function for both layouts and allocates once per
  subject instead of once per block. On one CPU it took a half to a quarter of the
  time for 12 to 200 equal-size subjects, and 0.1 ms instead of 3.2 ms for 100
  subjects with 8 nested units each. Seeded fits can change in their last digits.
- `DualAveragingMALA` passes on every model error that does not mean "outside the
  model's domain" (`DomainError`, `OverflowError`, `PosDefException`). It dropped
  such an error when another subject's proposal in the same batch was infeasible
  and a second evaluation succeeded.
- `saem` with `WarmupHMCNUTS` on a batched model ends every subject's task before it
  returns or throws. A batched `conditional_loglikelihoods` that returns the wrong
  number of values there gets a `DimensionMismatch`; one value too few left the
  chains waiting forever.

## 0.2.14

- A batched model with a `RaggedNLMELayout` gets a vector of vectors from the
  one-subject `observation_moments(model, i, …)`, as from every other call. It
  got a one-column matrix, so `check_protocol` failed on such a model.
- `check_protocol` makes the same checks on both layouts. Ragged models are now
  also checked for the style each numerical M-step mode returns, for a first
  subject whose density moves with another's η, and for non-finite observation
  Jacobians; malformed η or mu-referencing designs raise a `ProtocolViolation`.
  On both layouts, `subjects` must be distinct and at least one.
- `saem` takes the same `η0` as the other estimators on an `NLMELayout`: one
  vector per subject or an `EBEResult`, not only a matrix.
- `focei` refuses an empty `subjects` instead of fitting a constant.
- The help of `observations`, `observation_moments` and
  `observation_moments_and_jacobians` includes their batched methods.

## 0.2.13

- `OneCompartmentOral` now evaluates the concentration and its first
  derivatives smoothly at equal and nearly equal absorption and elimination
  rates. This corrects the observation Jacobians and likelihood gradients.
- **Breaking:** `omega_parameters` (both layouts), `FixedOmega` and
  `simulate_one_compartment_oral` reject nonfinite or materially asymmetric
  matrices. Mirrored entries within rounding tolerance are averaged.
  If you supplied only one triangle, wrap the matrix with
  `Symmetric(Ω, :L)` or `Symmetric(Ω, :U)` to specify which one to read.

## 0.2.12

- `saem` starts on `SAEMOptions.omega_floor`: an estimated part of `ω0` below it
  by more than rounding (an unconstrained family's eigenvalues, a partially fixed
  family's estimated variances and correlation eigenvalues) is raised to it before
  the first sweep, as every M-step leaves Ω, and `saem` warns naming those
  families. Fixed parts are kept. A start that holds the floor, a previous fit's
  estimate among them, is used as it is, so those fits are unchanged bit for bit;
  seeded fits from a start below the floor differ, for every kernel.
- Why: a variance a maximum a posteriori point collapsed (an SD of 4.4e-12 beside
  SDs near 0.4 in Bruno's joint TGI start) gave the `WarmupHMCNUTS` chains a target
  they could not sample. Each chain's Pathfinder start drew points about 1e24
  log-density units below the start that were finite, 13 of 24 chains started
  there and stayed, and the first M-step took Ω from them: the fit ended at a
  population log prior of −2.8e6, in lockstep and on threads alike, and 8 of 24
  subjects had no certified empirical Bayes mode at it. From the floored start
  the fit takes 38 s instead of 1,644 s and every subject's mode is certified
  (snag `tgi-nlme-point-u-fbe50c66`).

## 0.2.11

- New `conditional_loglikelihood_sum_and_population_gradient(model, subjects, θ,
  σ, H) -> (ℓ, ∇θ ℓ, ∇σ ℓ)`: the summed conditional log-density of a batch of
  subjects with its θ and σ gradient, the batched counterpart of
  `conditional_loglikelihood_and_population_gradient`. SAEM's numerical M-step
  and `LouisInformation` call it wherever `saem_population_gradient_style`
  returns `BatchedEvaluation()`. A model implements it to supply that gradient
  itself, and a wrapper that forwards the protocol to an inner model forwards it,
  so that the wrapped fit takes the inner model's route. Before, they called an
  internal that BRM overrode, which a forwarding wrapper could not reach: the
  wrapped fit then differentiated the wrapper with `ad_backend` (snag
  `nlme-use-does-no-88813224`).
- Its default is that internal's route, so every fit is unchanged bit for bit,
  and a model that still overrides the internal is reached, through a forwarding
  wrapper too. Override the public method instead from 0.2.11.
- `check_protocol(…; population_gradient = true)` compares it with the summed
  per-subject population gradients on the checked batch, where some numerical
  M-step mode routes the gradient batched.

## 0.2.10

- `empirical_bayes` finds and certifies modes on kinks of a piecewise-smooth
  complete-data log-density (a running minimum, thresholds ordered by `min`, a
  clamp), where the gradient does not vanish. Such a subject used to raise
  `EBEConvergenceError: no mode found` after every step the method's model
  predicted to climb crossed the kink.
  Where no step is accepted, the subject is now searched further by gradient
  sampling with the method's own metric, and a point where it stops is reported
  as a mode with the new `nonsmooth` field of `EBEResult` / `RaggedEBEResult` set
  when it passes the second-order sufficient condition of the kink and one-sided
  probes. A subject the smooth search settles is unchanged, bit for bit.
  `EBEOptions(nonsmooth = false)` restores the old behaviour.
- New `NonsmoothModeError`: the computations that need the curvature or the
  derivatives of a subject's density at its mode refuse a mode on a kink by
  subject: `marginal_loglikelihood` with `ImportanceSampling` or
  `AdaptiveGaussHermite` (so the Laplace and quadrature covariance steps),
  `focei_evaluate`, `FOCEApproximation`, `residual_diagnostics` and
  `ebe_covariances`. `focei`'s search scores such a point as infeasible, as it
  scored the `EBEConvergenceError` before.
- **Breaking** only for code that constructs `EBEResult` or `RaggedEBEResult`
  positionally: both gained `nonsmooth` before `method`.

## 0.2.9

- `check_protocol` compares a model's own Laplace marginals
  (`provides_laplace_gradient`, `laplace_marginals_and_gradient`) with the
  package's at the model's own modes. A subject whose complete-data density has
  several local modes has a Laplace value at each, and the reference used to start
  its search from the checked `η` alone, so a correct hook whose own search ended
  at another mode failed with `laplace_marginals_and_gradient value … differs from
  the package's Laplace approximation …` (a BRM model, one subject of ten, with
  modes 2.36 apart in η at complete-data log-densities -77.90 and -79.68). A
  model that implements `laplace_conditional_moments` for every family
  integrated, as BRM's does, now has the reference started at the modes it
  reports there; `check_protocol` also checks that those modes are modes and that
  its values equal the hook's. Without
  that method the reference still starts from `η`, and the mismatch message now
  names the mode the package reached and the two ways to compare at the model's
  modes. Values, gradients and every other check are unchanged.

## 0.2.8

- Clarify the seeded-equality contract of `WarmupHMCNUTS(threads = true)`:
  with the same inputs and seed, serial and threaded fits are bit-identical when
  their model values and gradients are bit-identical at every queried point.
  Batched and one-subject evaluations can differ by roundoff, which can change
  Pathfinder's path and subsequent NUTS draws. Equality at the start or a passing
  `check_protocol` does not establish equality along the trajectories. Sampler
  behavior, defaults and protocol tolerances are unchanged. Regression coverage
  now includes a nonlinear batched MAP model with structural θ, zero MCMC burn-in
  and adaptation delay, two iterations, and an Ω floor.

## 0.2.7

- SAEM's MAP M-step (a model with a `population_logprior`) now moves the
  mu-referenced θ and Ω along an `omega_floor` the data press against. Where the
  closed-form update left a covariance eigenvalue on the floor (a family
  estimated from fewer subjects than its dimension, or a floor above what the
  data support), every trial step of the Gaussian block's search left the
  floor, the block returned its start, and the prior moved neither the
  mu-referenced θ nor Ω in that M-step. On a 3-subject test model with a 4 × 4
  Ω (`bench/saem_map_block.jl`) that was every M-step at `omega_floor = 0.05`,
  up to 0.15 below the block's maximum, and 11 to 40 of 40 M-steps at the
  default floor, up to 5 below it. In the SA phase the block now ends within
  1e-13 (at 0.05) and, in all but one of the scored M-steps, 3e-8 (default
  floor) of that maximum; while γ = 1 at the default floor it can end on another
  local maximum, up to 0.23 below.
- The block's quasi-Newton search runs in coordinates in which every point
  holds the floor (each family's Ω = floor·I + L Lᵀ, L a square matrix) and
  carries its metric from one M-step to the next; the first M-step takes a
  difference estimate. Each trial takes one `population_logprior_and_gradient`,
  and the block calls `population_logprior` not at all. Before, every M-step
  took a fresh difference curvature: on designs that leave a combination of
  mu-referenced θ unidentified, `2d + 1` prior gradients (d the mu-referenced θ
  and free Ω coordinates; 79 on a 3-subject joint PK/QT BRM model with 11
  mu-referenced θ and a 7 × 7 Ω), and wherever it moved up to 100 more
  iterations of a prior value and gradient each.
- Seeded MAP fits differ from 0.2.6. Maximum-likelihood fits are unchanged.

## 0.2.6

- `SAEMOptions(numeric_mstep = :score)` is a numerical M-step for θ without a
  closed-form `MuReferencing` update whose cost does not grow with the iterations.
  Each M-step takes one Robbins–Monro step `γ M ĝ` along the score of the current
  draw's objective, with `M` its inverse curvature from every subject's chain,
  re-estimated at M-steps 1, 2, 4, 8, …: minibatch SAEM's update with every subject
  in the batch. An iteration costs about one population gradient over the
  subjects, and the estimates converge where the observed-data score vanishes, as
  `:mixture`'s do. `numeric_maxiter` is unused.
- `numeric_mstep = :auto` now resolves to `:score` where it resolved to `:mixture`
  (a fitted θ that is not mu-referenced). `:mixture` evaluates every draw it has
  retained at every point of its search, so the k-th SA iteration's M-step cost k
  times the γ = 1 search: on a 3-subject joint PK/QT model 329 whole-cohort
  evaluations per iteration at iterations 21–40, against 10 for the NUTS kernel.
  On four exact-likelihood test models with 3 to 23 numerically updated
  coordinates, `:score` ends as close to the maximum as `:mixture` with about 1%
  of its population gradients, 20 to 40 times faster (`bench/saem_numeric_mstep.jl`). Seeded fits of these models therefore change;
  `numeric_mstep = :mixture` reproduces them.
- `saem_population_gradient_style(model, Val(:score))` selects the gradient route
  for the new mode; by default it is the one-argument style, as for the others.

## 0.2.5

- `WarmupHMCNUTS(threads = true)` runs each subject's NUTS chain in its own task on
  Julia's threads, for the call the kernel is passed to: `saem(...; kernel = …)`, or
  `covariance_step` through `LouisInformation(kernel = …)`. The default stays `false`,
  and it needs a Julia process started with `-t <n>`. Fits equal the serial ones bit
  for bit. Each chain makes its own one-subject model calls whatever the model's
  `evaluation_style`, so a `BatchedEvaluation` model leaves lockstep for that call,
  and the model must accept concurrent calls for different subjects.
- `check_protocol(...; threads = true)` tries that out: it evaluates all subjects at
  once, 20 times over, and compares with their one-at-a-time results.
- With a model whose `ad_backend` is Enzyme, `threads = true` is refused unless the
  loaded Enzyme has the repair for reverse gradients beside allocating threads, whose
  gradients can otherwise be silently wrong.

## 0.2.4

- SAEM samples only the random effects a model does not integrate out by its own
  Laplace approximation. A model lists the covariance families it integrates in
  `integrated_families(model)` (by default none), and `saem(...; integrated = …)`
  chooses another set for one fit, so a staged fit can integrate different
  families in successive calls. The model implements
  `laplace_conditionals_and_gradients` (each subject's Laplace conditional
  log-likelihood given its sampled effects, and its gradient in them),
  `laplace_conditional_moments` (the integrated modes and each integrated
  instance's covariance block) and `laplace_conditionals_and_population_gradient`
  (for the numerical M-step), each taking the integrated families as its second
  argument; `laplace_conditionals` returns values alone. The chains sample each
  subject's other effects against the Laplace conditional, a subject with none
  keeps no chain, and every kernel works unchanged. The M-step takes each
  integrated family's covariance and mu-referenced θ in closed form from the
  Laplace moments, `E[u uᵀ] ≈ û ûᵀ + C`, averaged like the chains' statistics,
  and moves θ and σ on the Laplace conditionals at fixed sampled effects.
- With every family integrated, `saem` runs Laplace-EM: nothing is sampled,
  every iteration takes the whole step without burn-in or Ω annealing (so
  `burnin` need not be below `iterations`), and the result's `kernel` is
  `:laplace_em`. Where the model is Gaussian in its effects
  it converges to the maximum-likelihood estimate.
- `SAEMResult` and `RaggedSAEMResult` gain the field `integrated`, the families
  the fit integrated; their entries of `eta` are the final Laplace modes.
- `laplace_marginals_and_gradient` defaults to
  `laplace_conditionals_and_population_gradient` with every family integrated,
  so a model implementing the latter needs only `provides_laplace_gradient` for
  the Laplace covariance step.
- `check_protocol(...; integrated = integrated_families(model))` checks those
  methods: agreeing values and shapes, values, modes and covariance blocks equal
  to the package's own Laplace approximation of the integrated effects given the
  others (a dense check for small subjects), gradients zero in the integrated
  entries and equal to central differences in the sampled entries and the
  population coordinates.
- Fits that integrate nothing are unchanged.

## 0.2.3

- `covariance_step` takes the Laplace curvature from a model's own gradient. A
  model that computes its Laplace approximation itself, such as a joint program
  with an embedded Laplace, declares `provides_laplace_gradient(model) = true`
  and implements `laplace_marginals_and_gradient(model, subjects, θ, σ, ω, H)`:
  each listed subject's Laplace marginal log-likelihood, and the gradient of
  their sum in θ, σ and ω, including the mode's dependence on them. With
  `AdaptiveGaussHermite(nodes = 1)`, `R` is then the central difference of that
  gradient and `S` comes from the per-subject values at the same points, as in
  TMB's `sdreport`: `2p + 1` calls for `p` estimated coordinates and every
  method, where differences of marginal values take `2p² + 1` for `:r` and
  `:rs` (601 rather than 180,001 at 300 coordinates). The package makes no mode
  search of its own on that path, adds a population prior's gradient
  (`population_logprior_and_gradient`), and maps the ω gradient onto the
  coordinates `fixed_omega` leaves free. Its `progress` counter is
  `Laplace gradients`. Every other approximation, and every model without the
  hook, is unchanged.
- `check_protocol` checks a declared Laplace gradient: one value per subject
  and gradients of the lengths of θ, σ and ω, values equal to
  `marginal_loglikelihood` with `AdaptiveGaussHermite(nodes = 1)`, and the
  gradient along a random direction equal to a central difference of the values.
- **Changed default:** an SAEM fit on a `RaggedNLMELayout` whose model supplies
  the Laplace gradient but reports no η Hessians now defaults to
  `AdaptiveGaussHermite(nodes = 1)` in `covariance_step`, through that
  gradient, instead of `LouisInformation`.

## 0.2.2

- `QuasiNewtonEBE` checks the curvature of a model with gradients only and no
  declared `eta_hessian_sparsity` without a Hessian block. Each check used to
  form the subject's dense η Hessian from forward differences of batched
  gradients: one batched call per random effect of the largest subject and
  `n²` numbers per subject (36,001 calls and 10 GB for a subject of 36,000
  effects). It now runs Lanczos on Hessian-vector products, each a forward
  difference of the batched gradients, in the prior-standardized coordinates
  `L⁻¹η` and preconditioned by a diagonal estimated from 16 random sign
  vectors: at most `curvature_steps + 16` batched gradient calls per check (new
  keyword `QuasiNewtonEBE(; curvature_steps = 20)`) and memory linear in a
  subject's effects. A negative Ritz value proves upward curvature, and the
  escape step goes one prior standard deviation uphill along its Ritz vector.
  A subject of at most `curvature_steps + 16` effects is checked exactly, in at
  most as many calls as it has effects. In a larger one the check can miss
  upward curvature its products did not reach, so a converged subject there is
  one where none was found; declaring `eta_hessian_sparsity` keeps the check
  exact. On `bench/ebe_gradient_only_scale.jl`, with units whose information
  spreads over five orders of magnitude, the check found a saddle hidden from
  the diagonal in 24–29 calls at 2,000–50,000 effects and took 36 calls where
  there was none. From that saddle, with information from 0.1 to 1, the whole
  pass converged at every size, in 216–341 calls. On the nested subjects of
  `bench/ebe_ragged_scale.jl`, BFGS without a declared pattern now reaches the
  modes it reaches with one, in the same iterations: 119–167 model calls for
  subjects of 250–8,000 units (the dense check took 334–2,083 up to 2,000 and
  could not run above), and 181 calls in 1.4 s for one of 25,871 units.
  Models that provide η Hessian blocks or declare their pattern are unchanged,
  and so are `marginal_loglikelihood` and `covariance_step`.

## 0.2.1

- `WarmupHMCNUTS` evaluates a `BatchedEvaluation` model's chains in lockstep.
  Each subject's chain still takes its own transitions (and its own Pathfinder
  start), but every leapfrog step of the subjects whose trajectories are still
  growing reaches the model as one `conditional_loglikelihoods_and_gradients`
  call over those subjects, and Pathfinder's density-only evaluations as one
  `conditional_loglikelihoods` call, instead of one call per subject. A round of
  transitions therefore makes as many batched calls as its longest trajectory
  needs, not the sum over subjects. Before, a batched model received one-subject
  batches, one per subject and leapfrog step. On twelve subjects of
  3,294–35,783 nested units behind a model whose every call evaluates the whole
  model (as BRM evaluates a nested model without subject cells), one round costs
  16 whole-model sweeps instead of 119, an SA iteration 26.7 instead of 189.7,
  and the Pathfinder start 173 gradient and 204 density sweeps instead of 711
  and 1,132 (`bench/saem_nuts_lockstep.jl`). The fits were identical. Each
  chain receives the values its own model calls give, so seeded fits are
  unchanged wherever a model's batched values and gradients equal its
  single-subject ones bit for bit. A batch that throws a domain error is
  re-evaluated one subject at a time. The chains are tasks on the calling
  thread: the model is only ever called from it. `LouisInformation`'s draws
  take the same route. A `PerSubjectEvaluation` model's chains run one after
  another as before. Under `progress`, a batched model's Pathfinder start
  checks for an interrupt between batched evaluations rather than between
  subjects. Each batched call costs what the model's batch of that size costs, so
  a model whose small batches cost much more than its one-subject calls pays
  that for every step with two or more subjects left, most under a small
  `minibatch_size`.

## 0.2.0

- **Breaking:** `WarmupHMCNUTS` is a continuously adapting kernel. Each
  subject's chain starts with Pathfinder from its starting η (no warmup phase,
  no η Hessian), and every transition adapts the diagonal metric and the step
  size from its leapfrog leaves for the whole fit, as θ, σ and Ω move
  (WarmupHMC's `ContinuousNUTSState`, `continuous_nuts_step` and `reposition!`;
  the floor is 0.2.8, whose Pathfinder start works from a fit's modes, stays
  inside a bounded support, and allocates no d × d buffer). The
  keywords `warmup_draws`, `warmup_evaluations`, `stepsize_adaptation_limit`,
  `curvature_floor` and `metric` are gone: remove them from
  `WarmupHMCNUTS(…)` calls. `max_tree_depth` defaults to 10 (was 8).
  `LouisInformation` adapts through its `burnin` and freezes the kernel for its
  `draws`. The `saem` progress phase `NUTS warmup` is now `Pathfinder start`.
  Seeded NUTS fits change. SAEM with NUTS no longer asks the model for an η
  Hessian or its sparsity pattern.
  - On five exact nested subjects of 250–4,000 units, fits end 0.002–0.031
    log-likelihood units below the maximum whether the start's scales are
    right, 4× too wide or 4× too narrow, where 0.1.7 ended 0.79–3.65 below
    from the wide start and cost about 5× the gradient evaluations from the
    narrow one (`bench/saem_nuts_continuous.jl`).
  - On twelve subjects of 3,294–35,783 units (157,808 effects): 563 s and
    1.29 GB peak resident memory, against 704 s and 1.79 GB on 0.1.7
    (`bench/saem_nuts_ragged_scale.jl`).

## 0.1.7

- The star coloring of a declared `eta_hessian_sparsity` pattern is computed
  once per pattern and cached.
  - SparseMatrixColorings' greedy star coloring takes time quadratic in a
    nested subject's effects (1.2 s at 35,783 units), and was repeated at every
    sparse Hessian: each Newton iteration, each Laplace marginal, and each
    point of the covariance step.
  - The colors, and so the Hessians, are unchanged.
  - On `bench/ebe_ragged_scale.jl`, the Laplace covariance step of six subjects
    of 250–8,000 units went from 10.1 s to 2.1 s, and Newton on one subject of
    25,872 effects from 1.8 s to 0.7 s.

## 0.1.6

- **Changed default:** `marginal_loglikelihood` on a `RaggedNLMELayout` whose
  model reports η Hessians (its own blocks, or a declared
  `eta_hessian_sparsity`) uses the Laplace approximation,
  `AdaptiveGaussHermite(nodes = 1)`, instead of `ImportanceSampling()`. This
  matches the 0.1.5 covariance-step default.
  - Why: importance sampling's effective draws collapse as a subject grows
    (4–6 of 2,000 at 1,260 Poisson units).
  - Laplace's bias on non-Gaussian posteriors grows with the number of units
    (−2.19 there); the docs give the measured values.
  - To keep the old behaviour, pass `approximation = ImportanceSampling()`.

## 0.1.5

- **Changed default:** `covariance_step(model, fit)` for an SAEM fit on a
  `RaggedNLMELayout` no longer defaults to `ImportanceSampling()`.
  - It uses the Laplace approximation, `AdaptiveGaussHermite(nodes = 1)`, when
    the model reports η Hessians: its own blocks, or a declared
    `eta_hessian_sparsity`. This is the rule `default_ebe_method` uses for Newton.
  - It uses `LouisInformation()` otherwise.
  - Why: importance sampling loses effective draws as a subject grows. On a
    Poisson nested model with an exact `R`, Laplace's standard errors stayed
    within 4%, while importance sampling's `R` was not positive definite on one
    of two seeds and Louis's identity was furthest off on the unit variance.
  - To keep the old behaviour, pass `approximation = ImportanceSampling()`.
- `LouisInformation` no longer calls
  `conditional_loglikelihood_and_population_gradient` when every θ is
  mu-referenced and there is no σ, so it works for any model SAEM fits.

## 0.1.4

- `covariance_step(…; approximation = LouisInformation(; draws, burnin, kernel))`
  builds `R` and `S` by Louis's missing-information identity from NUTS draws
  of every subject's random effects at the point: SAEM's stochastic-approximation
  Fisher information (Monolix's default, nlmixr2's SAEM `"sa"`). It needs no
  marginal likelihood and no η curvature, works for any likelihood and layout,
  and keeps no `n × n` matrix per subject. `R` and `S` carry Monte Carlo error,
  largest for weakly informed variance components. `marginal_loglikelihood`
  refuses it.
- SAEM's NUTS warmup metric (and MALA's `:hessian` metric) uses the sparse η
  Hessian when the model declares `eta_hessian_sparsity`, so the default
  diagonal metric of a subject with thousands of nested effects no longer
  forms a dense `n × n` matrix. A gradient-only model that declares a pattern
  now gets a curvature-based metric instead of the prior's.

## 0.1.3

- New optional protocol method `eta_hessian_sparsity(model, i)`: a model
  declares which entries of subject `i`'s conditional η Hessian can be
  nonzero, for every subject or for none. The estimators then compute that
  Hessian as a sparse matrix from the model's batched η gradients, one pair of
  evaluations per color of a star coloring of the pattern
  (SparseMatrixColorings.jl), and factor it sparsely (CHOLMOD). A subject with
  thousands of nested random effects costs time and memory linear in its
  size: on the test suite's nested model, one subject of 25,872 random effects
  takes 1.9 s and 265 MB for its mode, and its Laplace marginal equals the
  closed form. New dependencies: SparseArrays (standard library) and
  SparseMatrixColorings.
- With a declared pattern, `default_ebe_method` is `NewtonEBE` even without
  Hessian blocks, and the result's `hessians` are `SparseMatrixCSC`s
  (`EBEResult` and `RaggedEBEResult` accept them). Newton's trust-region step
  on a sparse Hessian is found by sparse Cholesky factorizations of
  `-H + νΩ⁻¹` (Moré & Sorensen) instead of an eigendecomposition.
  `QuasiNewtonEBE`'s curvature check, `ebe_covariances`, and the curvature,
  log-determinant and proposal points of `marginal_loglikelihood` use the
  sparse Hessians too.
- `check_protocol` checks a declared pattern: its size, that every checked
  subject has one, and that the Hessian recovered from it agrees with a
  Hessian-vector product along a random direction.
- `covariance_step` with `AdaptiveGaussHermite` adapts its quadrature at every
  evaluated point: it finds the subject modes and curvature there again
  (warm-started, `gtol = 1e-10`, as `FOCEApproximation` does). It used to keep
  the points at the estimate's modes, and with one node (Laplace) `R` was then
  the complete-data information at those modes, with its cross terms missing
  (on the test model 6.60 against the exact 6.52, and 0 against 25.4).
  `ImportanceSampling` keeps its fixed draws. `marginal_loglikelihood` values
  are unchanged.
- `AdaptiveGaussHermite` counts its points without integer overflow
  (`nodes^d` used to wrap to 0 for large `d`) and builds a single Laplace point
  for any number of random effects.

## 0.1.2

- `QuasiNewtonEBE` is limited-memory BFGS. `QuasiNewtonEBE(; memory = 20)`
  keeps the last `memory` curvature pairs and applies the prior covariance one
  family block at a time on a `RaggedNLMELayout`, so a subject with `n` random
  effects stores `O(memory · n)` numbers. The dense BFGS it replaces kept an
  `n × n` inverse Hessian per subject and updated it at `O(n³)` cost per
  iteration: 2.9 s and 3.9 GB of allocation for one subject of 1,001 effects.
  The initial matrix is now rescaled at every update, not only the first, and
  nested subjects of 126 to 4,001 effects took fewer iterations than with the
  dense update. Modes agree with the earlier ones to the convergence tolerance
  but are not identical, and iteration counts change.

## 0.1.1

- `saem` runs the `DualAveragingMALA` and `WarmupHMCNUTS` kernels on a
  `RaggedNLMELayout`, not only `StandardSAEMMH`. Each subject adapts its own
  MALA step size and runs its own NUTS warmup over its own coordinates. The
  prior's precision and Cholesky factor are applied one family block at a
  time, so a subject with thousands of nested effects never forms a dense
  covariance.
- `RaggedSAEMResult` has `SAEMResult`'s kernel fields: `nuts_divergences`,
  `mala_stepsizes`, `mala_acceptance` and `mala_adaptation_steps`. For the
  gradient kernels `acceptance` and `rw_scale` are `missing`. Its type
  parameters are now `{T, A, R, P}`.
- Ragged SAEM keeps the running second moments of each random-effect block
  only, which is all its M-step reads, instead of a dense `n_k × n_k` matrix
  per subject. That memory grew with the square of a subject's number of nested
  effects (12.5 GB for twelve subjects of 2,254–25,871 effects each) and now
  grows linearly. Fits are unchanged bit for bit.
