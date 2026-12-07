"""Fit full or baseline-subtracted stFEM variants.

Saved metrics are tensor R²_full and R²_stim.
Run from the repository root with python -m encoding.factorized_encoding.
"""

import argparse
from dataclasses import dataclass
from functools import cache, partial

import numpy as np
from scipy.optimize import nnls

from . import _shared as shared
from . import factorized_encoding_noise_ceiling as ceiling
from ._shared import METRICS, N_OBJECTS, N_POSITIONS, N_STIMULI


@dataclass(frozen=True)
class ModelSpec:
    """N/T notation follows the model table.

    Equations use neuron-first indices; stored neural arrays are group-by-neuron.
    T_* arrays store group-by-basis coefficients; time courses are T_* @ basis.T.
    """

    neural_key: str
    temporal_key: str
    neural_groups: int
    temporal_groups: int
    equation: str


MODEL_SPECS = {
    "nO_t": ModelSpec("N_object", "T_shared", N_OBJECTS, 1, "(N[n,f] + N[n,b]) T[t]"),
    "nO_tP": ModelSpec(
        "N_object",
        "T_position",
        N_OBJECTS,
        N_POSITIONS,
        "N[n,f] T[1,t] + N[n,b] T[2,t]",
    ),
    "nO_tPO": ModelSpec(
        "N_object",
        "T_position_object",
        N_OBJECTS,
        N_POSITIONS * N_OBJECTS,
        "N[n,f] T[1,f,t] + N[n,b] T[2,b,t]",
    ),
    "nO_tPS": ModelSpec(
        "N_object",
        "T_position_stimulus",
        N_OBJECTS,
        N_POSITIONS * N_STIMULI,
        "N[n,f] T[1,s,t] + N[n,b] T[2,s,t]",
    ),
    "nPO_tP": ModelSpec(
        "N_position_object",
        "T_position",
        N_POSITIONS * N_OBJECTS,
        N_POSITIONS,
        "N[n,1,f] T[1,t] + N[n,2,b] T[2,t]",
    ),
    "nS_t": ModelSpec("N_stimulus", "T_shared", N_STIMULI, 1, "N[n,s] T[t]"),
    "nS_tS": ModelSpec(
        "N_stimulus", "T_stimulus", N_STIMULI, N_STIMULI, "N[n,s] T[s,t]"
    ),
    "nP_tO": ModelSpec(
        "N_position",
        "T_object",
        N_POSITIONS,
        N_OBJECTS,
        "N[n,1] T[f,t] + N[n,2] T[b,t]",
    ),
    "nPO_tO": ModelSpec(
        "N_position_object",
        "T_object",
        N_POSITIONS * N_OBJECTS,
        N_OBJECTS,
        "N[n,1,f] T[f,t] + N[n,2,b] T[b,t]",
    ),
    "nPS_tO": ModelSpec(
        "N_position_stimulus",
        "T_object",
        N_POSITIONS * N_STIMULI,
        N_OBJECTS,
        "N[n,1,s] T[f,t] + N[n,2,s] T[b,t]",
    ),
}
ALL_MODELS = tuple(MODEL_SPECS)
# Include the regularized objective in saved configuration names.
OBJECTIVE = "term-ridge"
# Scale-free KKT stationarity tolerance.
STATIONARITY_TOLERANCE = 1e-6
# Lower bound on the residual's reference scale, as a fraction of sum(y**2);
# keeps exact fits from amplifying roundoff (see stationarity_residual).
RESIDUAL_FLOOR = 1e-6


def nominal_parameter_count(model, n_neurons, n_basis):
    """Nominal coefficient count; scale ambiguities are not subtracted."""
    spec = MODEL_SPECS[model]
    return spec.neural_groups * n_neurons + spec.temporal_groups * n_basis


def predict(params, front, back, basis):
    """Reconstruct raw or baseline-subtracted responses from the N/T factors."""
    neural, coefficients = _flat_factors(params)
    # neural group indices, temporal group indices.
    ni, ti = model_indices(params["model"], front, back)
    temporal = coefficients @ basis.T
    result = np.zeros((len(front), neural.shape[1], basis.shape[0]))
    for term in range(ni.shape[1]):
        result += neural[ni[:, term], :, None] * temporal[ti[:, term], None, :]
    return result


def raised_cosine_basis(time: np.ndarray, n_basis: int = 8) -> np.ndarray:
    """Return a (T, n_basis) nonnegative basis with unit L2 columns.

    For multiple bases, overlapping single-peak cosine bumps span normalized
    time [0, 1]. Width is the half-support (1.5 times the center spacing);
    so neighboring bumps overlap.
    distance is the clipped offset/width, and raw holds unnormalized bumps.
    A single basis is constant.
    """
    time = np.asarray(time, dtype=float)
    if time.ndim != 1 or len(time) < n_basis or n_basis < 1:
        raise ValueError("Need a one-dimensional time grid with T >= n_basis >= 1")
    span = np.ptp(time) # peak to peak (max - min time)
    if span <= 0:
        raise ValueError("Time coordinates must span a non-zero interval")
    x = (time - time.min()) / span # normalize time coordinates to [0,1]
    centers = np.linspace(0, 1, n_basis)
    if n_basis == 1:
        raw = np.ones((len(time), 1))
    else:
        width = 1.5 / (n_basis - 1) # 1.5 * center spacing (peak to 0)
        # computes each time point's offset from each peak, divided by width
        # x: (T,1); centers: (1,n_basis); -> (T, n_basis)
        distance = np.clip((x[:, None] - centers[None, :]) / width, -1, 1)
        # Turns those distances into nonnegative bumps: 1 at the peak
        # smoothly decreasing to 0 at the edges.
        raw = (np.cos(np.pi * distance) + 1) / 2
    return raw / np.linalg.norm(raw, axis=0, keepdims=True)


def model_indices(model: str, front: np.ndarray, back: np.ndarray):
    """Return (neural_indices, temporal_indices), each shaped (S, K).

    S is the number of stimulus conditions (56 in the full dataset).
    K = 1 for nS_t/nS_tS, otherwise 2 (front/back terms).
    Matching entries [s, k] establish which neural and temporal factor groups
    multiply in term k of stimulus s; predictions sum these terms over k.
    """
    front, back = (np.asarray(front, int), np.asarray(back, int))
    s = np.arange(len(front))
    if model == "nO_t":
        return (
            np.column_stack((front, back)), # S x 2
            np.zeros((len(s), N_POSITIONS), dtype=int),
        )
    if model == "nO_tP":
        return (
            np.column_stack((front, back)),
            np.tile(np.arange(N_POSITIONS), (len(s), 1)),
        )
    if model == "nP_tO":
        return (
            np.tile(np.arange(N_POSITIONS), (len(s), 1)),
            np.column_stack((front, back)),
        )
    if model == "nO_tPO":
        # objects x 2 temporal groups (16) stored in a flat array
        return (
            np.column_stack((front, back)),
            np.column_stack((front, N_OBJECTS + back)),
        )
    if model == "nO_tPS":
        return (np.column_stack((front, back)), np.column_stack((s, N_STIMULI + s)))
    if model == "nPO_tO":
        return (
            np.column_stack((front, N_OBJECTS + back)),
            np.column_stack((front, back)),
        )
    if model == "nPO_tP":
        return (
            np.column_stack((front, N_OBJECTS + back)),
            np.tile(np.arange(N_POSITIONS), (len(s), 1)),
        )
    if model == "nPS_tO":
        return (np.column_stack((s, N_STIMULI + s)), np.column_stack((front, back)))
    if model == "nS_t":
        return (s[:, None], np.zeros((len(s), 1), dtype=int))
    if model == "nS_tS":
        return (s[:, None], s[:, None])
    raise ValueError(f"Unknown model {model!r}")


def _flat_factors(params: dict):
    spec = MODEL_SPECS[params["model"]]
    return (params[spec.neural_key], params[spec.temporal_key])


@cache
def factor_components(model: str) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Find factor groups connected by multiplication, sharing a scale ambiguity.

    Return a tuple of components, each a (neural_groups, temporal_groups) pair
    of 1D group-index arrays. The outer tuple length is the component count.

    For nO_tP, every object's neural factor multiplies both front and back
    temporal factors across stimuli, linking everything into one component.
    Dividing all neural factors by 2 and multiplying both temporal factors
    by 2 leaves predictions unchanged.
    """
    spec = MODEL_SPECS[model]
    front, back = np.nonzero(~np.eye(N_OBJECTS, dtype=bool))
    neural_index, temporal_index = model_indices(model, front, back)
    adjacency = [set() for _ in range(spec.neural_groups + spec.temporal_groups)]
    for neural_group, temporal_group in zip(
        neural_index.ravel(), temporal_index.ravel()
    ):
        temporal_node = spec.neural_groups + temporal_group # unique id
        adjacency[neural_group].add(temporal_node)
        adjacency[temporal_node].add(neural_group)
    components, unseen = ([], set(range(len(adjacency))))
    while unseen:
        stack, connected = ([unseen.pop()], set())
        while stack:
            node = stack.pop()
            connected.add(node)
            neighbors = adjacency[node] & unseen
            unseen -= neighbors
            stack.extend(neighbors)
        neural = sorted(node for node in connected if node < spec.neural_groups)
        temporal = sorted(
            node - spec.neural_groups
            for node in connected
            if node >= spec.neural_groups
        )
        neural = np.asarray(neural, int)
        temporal = np.asarray(temporal, int)
        neural.setflags(write=False)
        temporal.setflags(write=False)
        components.append((neural, temporal))
    return tuple(components)


def normalize_factors(params: dict) -> dict:
    """Resolve every connected-component scale ambiguity without changing fits.

    Set each nonzero component's neural root mean square (RMS) to 1 across
    its groups and neurons, compensating on the temporal side. RMS uses
    sqrt(mean(x**2)); L2 uses sqrt(sum(x**2)) = RMS * sqrt(x.size).
    Unit RMS fixes the typical coefficient magnitude rather than total norm,
    so its target magnitude does not shrink as the component size increases.
    Components with RMS below 1e-12 are left unchanged.
    """
    neural, coefficients = _flat_factors(params)
    # Each bipartite component has its own scale ambiguity, so a global scale
    # would leave flexible-model neural/temporal magnitudes uninterpretable.
    for neural_groups, temporal_groups in factor_components(params["model"]):
        scale = float(np.sqrt(np.mean(neural[neural_groups] ** 2)))
        if not np.isfinite(scale):
            raise FloatingPointError(f"invalid neural normalization scale {scale}")
        if scale < 1e-12:
            # Normalization is undefined at zero; leave both factors untouched.
            continue
        neural[neural_groups] /= scale
        coefficients[temporal_groups] *= scale
    return params


def canonicalize_dead_components(
    params: dict,
    front: np.ndarray,
    back: np.ndarray,
    basis: np.ndarray,
    tolerance: float = 1e-12,
) -> dict:
    """Clear stale complementary factors only after optimization has finished.
    identifies components whose neural or temporal side has zero RMS; set
    both sides to zero if so.
    """
    before = predict(params, front, back, basis)
    neural, coefficients = _flat_factors(params)
    neural_before = neural.copy()
    coefficients_before = coefficients.copy()
    neural_index, temporal_index = model_indices(params["model"], front, back)
    temporal = coefficients @ np.asarray(basis).T
    for neural_groups, temporal_groups in factor_components(params["model"]):
        neural_rms = float(np.sqrt(np.mean(neural[neural_groups] ** 2)))
        temporal_rms = float(np.sqrt(np.mean(coefficients[temporal_groups] ** 2)))
        if not np.isfinite(neural_rms) or not np.isfinite(temporal_rms):
            raise FloatingPointError("invalid dead-component factor scale")
        if neural_rms < tolerance or temporal_rms < tolerance:
            component = np.zeros_like(before)
            for term in range(neural_index.shape[1]):
                rows = np.isin(neural_index[:, term], neural_groups) & np.isin(
                    temporal_index[:, term], temporal_groups
                )
                component[rows] += (
                    neural[neural_index[rows, term], :, None]
                    * temporal[temporal_index[rows, term], None, :]
                )
            # Only negligible fitted contributions are safe to canonicalize to zero.
            if not np.allclose(component, 0, rtol=0, atol=1e-10):
                continue
            neural[neural_groups] = 0
            coefficients[temporal_groups] = 0
    after = predict(params, front, back, basis)
    if not np.allclose(before, after, rtol=1e-10, atol=1e-10):
        # Aggregate numerical effects must not invalidate an otherwise usable fit.
        neural[:] = neural_before
        coefficients[:] = coefficients_before
        after = predict(params, front, back, basis)
        if not np.allclose(before, after, rtol=0, atol=0):
            raise AssertionError("dead-component canonicalization restoration failed")
    return params


def _term_counts(
    neural_index: np.ndarray, temporal_index: np.ndarray, n_neural: int, n_temporal: int
) -> np.ndarray:
    """Return (G_n, G_t) counts of additive terms pairing neural g with temporal t."""
    counts = np.zeros((n_neural, n_temporal))
    np.add.at(counts, (neural_index.ravel(), temporal_index.ravel()), 1)
    return counts


def ridge_penalty(
    neural: np.ndarray, coefficients: np.ndarray, term_counts: np.ndarray, ridge: float
) -> float:
    """Return ridge * sum_{g,t} term_counts[g,t] ||N_g||^2 ||C_t||^2.

    Each counted term contributes its rank-1 neuron x basis squared norm.
    The global ridge weight is fixed, and normalize_factors preserves the
    penalty. Group updates and restart selection use SSE + this penalty.
    """
    neural_norms = np.sum(neural**2, axis=1)
    coefficient_norms = np.sum(coefficients**2, axis=1)
    return float(ridge * neural_norms @ term_counts @ coefficient_norms)


def _group_ridge(other_factors, term_counts, ridge):
    """Quadratic weights for one side with the opposite factors held fixed."""
    return ridge * (term_counts @ np.sum(other_factors**2, axis=1))


def stationarity_residual(
    neural: np.ndarray,
    coefficients: np.ndarray,
    target_phi: np.ndarray,
    basis_gram: np.ndarray,
    neural_index: np.ndarray,
    temporal_index: np.ndarray,
    neural_memberships: tuple[np.ndarray, ...],
    temporal_memberships: tuple[np.ndarray, ...],
    term_counts: np.ndarray,
    ridge: float,
    objective: float,
    target_energy: float,
) -> float:
    """Measure how far the factors are from a stationary point of the fit.

    The objective is SSE + ridge_penalty, minimized subject to all factors
    being nonnegative. At a local optimum, every entry x
    with gradient g satisfies:

    - x > 0 and g == 0  (interior entries are at a minimum), or
    - x == 0 and g >= 0 (entries on the boundary cannot improve by growing).

    Both cases are captured by min(x, g) == 0, so the residual is
    
        max over both factor blocks of |min(x / s, g * s / reference)|

    where:
    - s is the block's RMS (1 if the block is effectively zero), so the
      residual does not change when one factor is scaled up and the other
      scaled down by the same amount;
    - reference = max(|objective|, RESIDUAL_FLOOR * target_energy) makes
      gradients relative to the size of the objective, with a floor so
      near-exact fits do not blow up roundoff error.

    Returns 0 exactly at a KKT point; smaller is closer to stationary.
    """
    # Residual of the fit, projected onto the basis (shape S x N x D).
    prediction = _predict_in_coordinates(
        neural, coefficients, neural_index, temporal_index
    )
    residual_phi = target_phi - prediction @ basis_gram

    # Ridge weight on each group, given the opposite factor held fixed.
    neural_ridge = _group_ridge(coefficients, term_counts, ridge)
    temporal_ridge = _group_ridge(neural, term_counts.T, ridge)

    # Gradient w.r.t. neural weights: -2 * <temporal predictor, residual>
    # summed over stimuli, plus the ridge term.
    curves = _neural_curves(
        neural_index, temporal_index, coefficients, neural.shape[0], neural_memberships
    )
    neural_gradient = np.stack(
        [-2 * np.einsum("sm,snm->n", curve, residual_phi) for curve in curves]
    ) + 2 * neural_ridge[:, None] * neural

    # Gradient w.r.t. basis coefficients: same form, using each temporal
    # group's neural design matrix.
    coefficient_gradient = np.stack(
        [
            -2
            * np.einsum(
                "sn,snm->m",
                _temporal_neural_design(
                    group, neural_index, temporal_index, neural, membership
                ),
                residual_phi,
            )
            for group, membership in enumerate(temporal_memberships)
        ]
    ) + 2 * temporal_ridge[:, None] * coefficients

    # Reference size for gradients; `tiny` guards against dividing by zero.
    scale = max(abs(objective), RESIDUAL_FLOOR * target_energy, np.finfo(float).tiny)
    residual = 0.0
    for values, gradient in (
        (neural, neural_gradient),
        (coefficients, coefficient_gradient),
    ):
        # Normalize by block RMS so values and gradients are rescaling-invariant.
        rms = float(np.sqrt(np.mean(values**2)))
        rms = rms if rms > 1e-12 else 1.0
        # min(x, g) is 0 at a KKT point: nonzero means a positive entry with
        # nonzero gradient, or a zero entry with a negative (descent) gradient.
        natural = np.minimum(values / rms, gradient * rms / scale)
        residual = max(residual, float(np.max(np.abs(natural))))
    return residual


def _solve_nonnegative_quadratic(gram: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve x' H x - 2 h' x over x >= 0 from sufficient statistics."""
    if not np.any(gram) or not np.any(rhs):
        return np.zeros_like(rhs)
    lower = np.linalg.cholesky(gram)
    design = lower.T
    target = np.linalg.solve(lower, rhs)
    return nnls(design, target)[0]


def _neural_curves(
    neural_index: np.ndarray,
    temporal_index: np.ndarray,
    temporal: np.ndarray,
    n_groups: int,
    memberships: tuple[np.ndarray, ...] | None = None,
) -> list[np.ndarray]:
    """Return temporal predictors paired with each neural group, to fit its weights.

    Return a list of n_groups matrices: curves[g] has shape (S, D) and sums
    the temporal vectors multiplied by neural group g in each stimulus.
    Rows are zero where that neural group is absent. D is the number of basis
    coefficients in the current fitter (or time points if given time courses).

    nO_tP example (S=56 stimuli, N neurons, D basis functions, T time points):

        neural_index and temporal_index each have shape (56, 2): 56 stimulus
        rows and 2 additive-term columns (front contribution, back contribution).
        For front object f and back object b, their rows are [f, b] and [0, 1],
        specifying neural[f] * temporal[0] + neural[b] * temporal[1] for each stim.

        neural: (8, N), one weight per object and neuron (not an input here).
        temporal: (2, D), front/back coefficients supplied by the fitter.
        curves: list of 8 (= # objects) matrices, each (56, D).
        Row s of curves[g] is:
            temporal[0] if object g is in front,
            temporal[1] if object g is in back,
            zeros(D) if object g is absent.
        Thus curves[g] has 7 front rows, 7 back rows, and 42 zero rows.
        neural[g, n] * curves[g] is the object's (56, D) weighted contribution
        to neuron n, before applying the basis to obtain time samples.
        For one stimulus with front object f and back object b:
            predicted_coefficients = (
                neural[f, n] * coefficients[0] # front time coefs
                + neural[b, n] * coefficients[1] # back time coefs
            )  # (D,)
        Summing over g objects gives that neuron's full (56, D) coefficient prediction;
        multiplying by basis.T (D, T) gives its (56, T) response prediction.
        The full response prediction across neurons has shape (56, N, T).

    memberships optionally supplies precomputed (S, K) boolean selection masks
    for each neural group, where K is the number of additive terms.
    For nO_tP, memberships is a tuple of 8 boolean (56, 2) arrays:
        for object g:
            memberships[g][:, 0]  # Which stimuli have object g in front?
            memberships[g][:, 1]  # Which stimuli have object g in back?
        During fitting, these masks build curves[g]; each has shape (S, D):
            curve = np.zeros((S, D))
            curve[memberships[g][:, 0]] += coefficients[0]  # Front coefficients
            curve[memberships[g][:, 1]] += coefficients[1]  # Back coefficients
    """
    curves = []
    for group in range(n_groups):
        curve = np.zeros((len(neural_index), temporal.shape[1])) # for nO_tP: (S, D)
        for term in range(neural_index.shape[1]):
            rows = (
                memberships[group][:, term]
                if memberships is not None
                else neural_index[:, term] == group
            )
            curve[rows] += temporal[temporal_index[rows, term]]
        curves.append(curve)
    return curves


def _temporal_neural_design(
    group: int,
    neural_index: np.ndarray,
    temporal_index: np.ndarray,
    neural: np.ndarray,
    membership: np.ndarray | None = None,
) -> np.ndarray:
    """Return neural predictors used to fit one temporal group's coefficients.

    group is a temporal-group index. neural_index and temporal_index have
    shape (S, K), for S stimuli and K additive terms; neural has shape
    (n_neural_groups, N), for N neurons.

    Return design matrix (S, N)
    design[s] sums the neural weight vectors paired with this temporal group
    in stimulus s. Rows are zero where the temporal group is absent.
    membership optionally precomputes temporal_index == group, shape (S, K).

    nO_tP example (S=56 stimuli, N neurons, D basis functions):
        group           # Temporal group: 0 = front, 1 = back
        neural_index    # (56, 2): [front object, back object] per stimulus
        temporal_index  # (56, 2): [0, 1] for every stimulus
        neural          # (8, N): object weights for all N neurons
        membership      # (56, 2): temporal_index == group

        For group=0, membership has [True, False] in every row, so
        design[s] = neural[front[s], :].
        For group=1, every mask row is [False, True],
        so design[s] = neural[back[s], :].

        For a stimulus with front object 2 and back object 5, the returned row
        is neural[2, :] for group=0, or neural[5, :] for group=1; shape (N,).
        Both groups appear in all 56 stimuli, each in its own additive term.

        With neural weights fixed, design supplies the known multipliers for
        fitting coefficients[group], shape (D,). This group's contribution is
        design[:, :, None] * coefficients[group][None, None, :], shape
        (56, N, D); multiplying by basis.T (D, T) gives (56, N, T) responses.
        This function returns one matrix per call; the fitter calls it for
        each temporal group and collects the results in a list, designs.
    nO_t: design = neural[front] + neural[back]
    """
    design = np.zeros((len(neural_index), neural.shape[1])) # (S,N)
    for term in range(temporal_index.shape[1]): #
        rows = (
            membership[:, term]
            if membership is not None
            else temporal_index[:, term] == group
        )
        design[rows] += neural[neural_index[rows, term]]
    return design


def _raw_nonnegative_sweep(
    target_phi: np.ndarray,
    basis_gram: np.ndarray,
    neural: np.ndarray,
    coefficients: np.ndarray,
    neural_index: np.ndarray,
    temporal_index: np.ndarray,
    neural_memberships: tuple[np.ndarray, ...],
    temporal_memberships: tuple[np.ndarray, ...],
    ridge: float,
    term_counts: np.ndarray,
) -> None:
    """Update neural weights, then temporal coefficients, once in place.

    One alternating least-squares (ALS) sweep holds temporal coefficients fixed
    while updating neural groups, then holds neural weights fixed while updating
    temporal groups. Both factors stay nonnegative, including when responses
    are baseline-subtracted and may be negative.

    Dimensions: S stimuli, N neurons, T time points, D basis functions,
    G_n neural groups, G_t temporal groups, K additive terms per stimulus.

    Args:
        target_phi: (S, N, D) response/basis inner products, y @ basis, where
            y is (S, N, T) and basis is (T, D): how strongly each response
            aligns with each cosine bump. These are not fitted basis
            coefficients; because the bumps overlap, each inner product also
            picks up signal from neighboring bumps.
        basis_gram: (D, D) matrix G = basis.T @ basis, describing basis
            overlaps. It lets time-domain sums be computed in the smaller
            D-dimensional space, e.g. for F = C @ basis.T (S, T),
            sum(F**2) == sum(C * (C @ G)).
        neural: (G_n, N) current nonnegative weights, one per neural group
            and neuron. Updated in place.
        coefficients: (G_t, D) current nonnegative temporal basis coefficients.
            coefficients @ basis.T gives (G_t, T) time courses. Updated in place.
        neural_index: (S, K) integer neural-group indices for each stimulus/term.
        temporal_index: (S, K) integer temporal-group indices. Matching entries
            pair factors: term k uses neural[neural_index[s, k]] multiplied
            by coefficients[temporal_index[s, k]]. Terms are summed over k.
        neural_memberships: Tuple of G_n boolean (S, K) masks;
            neural_memberships[g] equals neural_index == g. Selects the terms
            using neural group g when building its temporal predictors.
        temporal_memberships: Tuple of G_t boolean (S, K) masks;
            temporal_memberships[g] equals temporal_index == g. Selects the
            terms using temporal group g when building its neural predictors.
        ridge: Nonnegative scalar regularization strength of the fixed
            objective SSE + ridge_penalty (see ridge_penalty).
        term_counts: (G_n, G_t) number of additive terms pairing neural group
            g with temporal group t (see _term_counts).

    Returns:
        None. Mutates neural and coefficients; other arguments are unchanged.

    Every group update minimizes SSE + ridge_penalty with other groups fixed.
    The global ridge weight stays fixed; the conditional quadratic weights are
        lambda_g = ridge * sum_t term_counts[g, t] ||C_t||^2,
        lambda_t = ridge * sum_g term_counts[g, t] ||N_g||^2.
    They depend on the opposite factors, but are fixed during each half-sweep;
    this dependence follows from the same objective, not an adaptive surrogate.

    B = basis (T, D), G = basis_gram, y_hat = current prediction;
    R = residual_phi = (y - y_hat) @ B, the total residual in basis space.

        # ------ update neural weights, coefficients fixed ------
        R = target_phi - prediction_coords @ G                # (S, N, D)
        for each neural group g:
            C = curves[g]                     # (S, D) temporal predictor
            E = sum(C * (C @ G))              # energy = sum((C @ B.T)**2)
            if E ≈ 0: skip                    # all paired coefficients are zero
            for each neuron n (vectorized):
                w_old = neural[g, n]
                # inner product of C with the residual after adding back
                # this group's own contribution w_old * C
                h = sum(C * R[:, n, :]) + w_old * E
                # 1-D minimizer of (E + lambda_g) w^2 - 2 h w with w >= 0
                w_new = max(h, 0) / (E + lambda_g)
                R[:, n, :] -= (w_new - w_old) * (C @ G)
                neural[g, n] = w_new

        # ------ update coefficients, neural weights fixed ------
        R = target_phi - prediction_coords @ G                # recompute
        for each temporal group t:
            A = designs[t]                    # (S, N) neural multipliers
            E = sum(A**2)
            if E ≈ 0: skip                    # all paired neural weights are zero
            c_old = coefficients[t]           # (D,)
            # inner products with the residual after adding back c_old
            rhs = einsum("sn,snm->m", A, R) + E * (c_old @ G)     # (D,)
            H = E * G + lambda_t * I                               # (D, D)
            # overlapping bumps couple the D coefficients, so solve jointly
            c_new = argmin_{c >= 0} c @ H @ c - 2 * rhs @ c
            R -= A[:, :, None] * ((c_new - c_old) @ G)
            coefficients[t] = c_new

    Every update is the exact minimizer of SSE + ridge_penalty over that
    group with everything else fixed, so the objective never increases.
    """
    curves = _neural_curves(
        neural_index, temporal_index, coefficients, neural.shape[0], neural_memberships
    ) # a list of G_n matrices: curves[g] has shape (S, D); actual temporal predictor (S,T)
    curve_gram = [curve @ basis_gram for curve in curves] # curve_gram[g] is (S,D)
    # For a neural weight w multiplying predictor F,
    # the squared-error objective contains a term w^2 × energy
    curve_energy = np.asarray(
        [np.sum(curve * projected) for curve, projected in zip(curves, curve_gram)]
    ) # (G_n,); curve_energy[g] is a scalar shared across neurons for group g.
    # Temporal coefficients are fixed during this half, so lambda_g is too.
    neural_ridge = _group_ridge(coefficients, term_counts, ridge)
    coefficient_prediction = _predict_in_coordinates(
        neural, coefficients, neural_index, temporal_index
    ) # (S,N,D)
    # total residual (S,N,D)
    residual_phi = target_phi - coefficient_prediction @ basis_gram
    for group, curve in enumerate(curves):
        if curve_energy[group] <= 1e-24:
            continue
        # curve (S,D)
        rhs = (
            np.einsum("sm,snm->n", curve, residual_phi)
            + neural[group] * curve_energy[group]
        )
        denominator = curve_energy[group] + neural_ridge[group]
        updated = np.maximum(rhs, 0) / denominator
        delta = updated - neural[group]
        residual_phi -= delta[None, :, None] * curve_gram[group][:, None, :]
        neural[group] = updated
    coefficient_prediction = _predict_in_coordinates(
        neural, coefficients, neural_index, temporal_index
    )
    residual_phi = target_phi - coefficient_prediction @ basis_gram
    designs = [
        _temporal_neural_design(
            group, neural_index, temporal_index, neural, temporal_memberships[group]
        )
        for group in range(coefficients.shape[0])
    ]
    design_energy = np.asarray([np.sum(design**2) for design in designs])
    # Neural weights are now fixed, so lambda_t is fixed for this half.
    temporal_ridge = _group_ridge(neural, term_counts.T, ridge)
    identity = np.eye(basis_gram.shape[0])
    for group, design in enumerate(designs):
        if design_energy[group] <= 1e-24:
            continue
        rhs = np.einsum("sn,snm->m", design, residual_phi) + design_energy[group] * (
            coefficients[group] @ basis_gram
        )
        gram = design_energy[group] * basis_gram + temporal_ridge[group] * identity
        updated = _solve_nonnegative_quadratic(gram, rhs)
        delta = updated - coefficients[group]
        residual_phi -= design[:, :, None] * (delta @ basis_gram)[None, None, :]
        coefficients[group] = updated


def _predict_in_coordinates(
    neural: np.ndarray,
    temporal: np.ndarray,
    neural_index: np.ndarray,
    temporal_index: np.ndarray,
) -> np.ndarray:
    """Return predicted basis coefficients, before conversion to time samples.

    Dimensions: S stimuli, N neurons, D basis functions, G_n neural groups,
    G_t temporal groups, K additive terms per stimulus.

    Args:
        neural: (G_n, N) weights, one per neural group and neuron.
        temporal: (G_t, D) temporal basis coefficients, not time courses.
        neural_index: (S, K) neural-group indices for each stimulus/term.
        temporal_index: (S, K) temporal-group indices paired with neural_index.

    Returns:
        (S, N, D) predicted coefficients. Each term multiplies selected neural
        weights (S, N, 1) by temporal coefficients (S, 1, D); terms are summed.
        result @ basis.T, with basis.T shaped (D, T), gives (S, N, T) predicted
        responses. "Coordinates" refers to the D basis weights rather than
        the T evaluated time samples.

    For nO_tP, neural is (8, N), temporal is (2, D), and each stimulus's
    index rows are [front object, back object] and [0, 1], respectively:
        result[s, n, :] = (neural[front[s], n] * temporal[0, :]
                           + neural[back[s], n] * temporal[1, :])
    The output is (56, N, D).
    """
    result = np.zeros((len(neural_index), neural.shape[1], temporal.shape[1]))
    for term in range(neural_index.shape[1]): # K
        result += (
            neural[neural_index[:, term], :, None]
            * temporal[temporal_index[:, term], None, :]
        )
    return result


def fit_model(
    y,
    front,
    back,
    basis,
    model,
    ridge=1e-3,
    n_restarts=10,
    seed=0,
    max_iter=5000,
    tol=1e-7,
    stationarity_tol=STATIONARITY_TOLERANCE,
):
    """Nonnegative ALS/NNLS factors, allowing negative baseline-adjusted targets.

    Select restarts by SSE + ridge_penalty; training_loss remains the SSE.
    Stop only when relative objective change <= tol and the scale-free KKT
    residual <= stationarity_tol. Otherwise continue up to max_iter.
    """
    if model not in MODEL_SPECS:
        raise ValueError(model)
    if n_restarts < 1 or max_iter < 1 or not np.isfinite(ridge) or ridge < 0:
        raise ValueError(
            "Require positive restarts/iterations and finite nonnegative ridge"
        )
    y, basis = np.asarray(y, float), np.asarray(basis, float)
    if y.ndim != 3 or basis.ndim != 2 or basis.shape[0] != y.shape[2]:
        raise ValueError("Expected y=(S,N,T) and basis=(T,M)")
    if not np.isfinite(y).all() or not np.isfinite(basis).all() or (basis < 0).any():
        raise ValueError("Require finite responses and nonnegative basis")
    spec = MODEL_SPECS[model]
    neural_index, temporal_index = model_indices(model, front, back)
    neural_memberships = tuple(neural_index == g for g in range(spec.neural_groups))
    temporal_memberships = tuple(
        temporal_index == g for g in range(spec.temporal_groups)
    )
    term_counts = _term_counts(
        neural_index, temporal_index, spec.neural_groups, spec.temporal_groups
    )
    basis_gram = basis.T @ basis
    target_phi = np.einsum("snt,tm->snm", y, basis)
    target_energy = float(np.sum(y**2))
    convergence_floor = max(target_energy * 1e-12, np.finfo(float).tiny)
    check_stationarity = partial(
        stationarity_residual,
        target_phi=target_phi,
        basis_gram=basis_gram,
        neural_index=neural_index,
        temporal_index=temporal_index,
        neural_memberships=neural_memberships,
        temporal_memberships=temporal_memberships,
        term_counts=term_counts,
        ridge=ridge,
        target_energy=target_energy,
    )
    rng = np.random.default_rng(seed)
    best, invalid_reasons = None, []
    restart_losses = np.full(n_restarts, np.nan)
    restart_objectives = np.full(n_restarts, np.nan)
    restart_residuals = np.full(n_restarts, np.nan)
    restart_converged = np.zeros(n_restarts, dtype=bool)
    for restart in range(n_restarts):
        try:
            params = {
                "model": model,
                spec.neural_key: rng.random(size=(spec.neural_groups, y.shape[1])),
                spec.temporal_key: rng.random(
                    size=(spec.temporal_groups, basis.shape[1])
                ),
            }
            previous, converged = None, False

            for iteration in range(max_iter):
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    neural, coefficients = _flat_factors(params)
                    _raw_nonnegative_sweep(
                        target_phi,
                        basis_gram,
                        neural,
                        coefficients,
                        neural_index,
                        temporal_index,
                        neural_memberships,
                        temporal_memberships,
                        ridge,
                        term_counts,
                    )
                    normalize_factors(params)
                    prediction = predict(params, front, back, basis)
                    loss = float(np.sum((y - prediction) ** 2))
                    objective = loss + ridge_penalty(
                        neural, coefficients, term_counts, ridge
                    )
                    if not all(
                        np.isfinite(v).all() for v in (neural, coefficients, prediction)
                    ):
                        raise FloatingPointError(
                            "nonfinite fitted factor or prediction"
                        )
                if previous is not None and abs(previous - objective) <= tol * max(
                    abs(previous), convergence_floor
                ):
                    residual = check_stationarity(neural, coefficients, objective=objective)
                    if residual <= stationarity_tol:
                        converged = True
                        break
                previous = objective
            if not np.isfinite(objective):
                raise FloatingPointError("nonfinite training objective")
            if not converged:
                residual = check_stationarity(neural, coefficients, objective=objective)
            if any(
                v.min() < -1e-10
                for v in (neural, coefficients, coefficients @ basis.T, prediction)
            ):
                raise FloatingPointError("negative constrained factor or prediction")
            params.update(
                training_loss=loss,
                training_objective=objective,
                stationarity_residual=residual,
                restart=restart,
                n_iterations=iteration + 1,
                converged=converged,
            )
            restart_losses[restart] = loss
            restart_objectives[restart] = objective
            restart_residuals[restart] = residual
            restart_converged[restart] = converged
            if best is None or objective < best["training_objective"]:
                best = params
        except (FloatingPointError, np.linalg.LinAlgError, RuntimeError) as exc:
            invalid_reasons.append(f"restart {restart}: {type(exc).__name__}: {exc}")
    if best is None:
        raise RuntimeError(
            f"All {n_restarts} restarts invalid for {model}: "
            + "; ".join(invalid_reasons)
        )
    canonicalize_dead_components(best, front, back, basis)
    best["training_objective"] = best["training_loss"] + ridge_penalty(
        *_flat_factors(best), term_counts, ridge
    )
    best["invalid_restart_reasons"] = invalid_reasons
    best["restart_training_loss"] = restart_losses
    best["restart_training_objective"] = restart_objectives
    best["restart_stationarity_residual"] = restart_residuals
    best["restart_converged"] = restart_converged
    return best


def run_analysis(
    data,
    conditions,
    *,
    models=ALL_MODELS,
    n_basis=8,
    ridge=1e-3,
    n_restarts=10,
    seed=0,
    max_iter=5000,
    window_start=0,
    window_end=450,
    verbose=False,
    session_label="",
    variant=shared.DEFAULT_VARIANT,
    baseline_window=(-200, -50),
):
    """Fit each repetition fold, using seed + 1000 * fold for every model."""
    variant = shared.variant_name(variant)
    time = data.time.values
    basis = raised_cosine_basis(time, n_basis)
    front, back = conditions.front_index.values, conditions.back_index.values
    window = (time >= window_start) & (time <= window_end)
    if not window.any():
        raise ValueError("No samples in scoring window")
    results = {m: {"params": [], **{metric: [] for metric in METRICS}} for m in models}
    prefix = f"[{session_label}] " if session_label else ""
    for fold, (train, heldout) in enumerate(shared.cv_splits(data, conditions)):
        baseline = None
        if variant == "baseline-subtracted":
            baseline = shared.fold_baseline(data, conditions, fold, baseline_window)
            train = train - baseline[None, :, None]
            heldout = heldout - baseline[None, :, None]
        for model in models:
            if verbose:
                shared.report_progress(
                    f"{prefix}fold={fold} model={model} starting {n_restarts} restarts"
                )
            fitted = fit_model(
                train,
                front,
                back,
                basis,
                model,
                ridge,
                n_restarts,
                seed + 1000 * fold,
                max_iter,
            )
            prediction = predict(fitted, front, back, basis)
            if baseline is not None:
                fitted["baseline"] = baseline.copy()
            results[model]["params"].append(fitted)
            scores = shared.score_prediction(prediction, heldout, window)
            for metric, value in scores.items():
                results[model][metric].append(value)
            if verbose:
                shared.report_progress(
                    f"{prefix}fold={fold} model={model} iterations={fitted['n_iterations']} "
                    f"converged={fitted['converged']} "
                    f"R2_full={scores['R2_full_tensor']:.3f} "
                    f"R2_stim={scores['R2_stim_tensor']:.3f}"
                )
    return basis, results


def numerical_configuration(args):
    variant = shared.variant_name(args.variant)
    configuration = shared.data_configuration(args) | {
        "response_formulation": "raw_nonnegative",
        "objective": OBJECTIVE,
        **{
            k: getattr(args, k)
            for k in ("n_basis", "ridge", "n_restarts", "max_iter", "seed")
        },
        "tolerance": 1e-7,
        "stationarity_tolerance": STATIONARITY_TOLERANCE,
    }

    if variant == "baseline-subtracted":
        configuration["response_formulation"] = "baseline-subtracted"
    return configuration


def save_model(
    directory,
    job,
    configuration,
    model,
    result,
    basis,
    data,
    conditions,
    load_metadata,
    *,
    overwrite=False,
    extra=None,
):
    spec = MODEL_SPECS[model]
    fits = result["params"]
    arrays = {
        "model": model,
        "response_formulation": configuration["response_formulation"],
        "variant": shared.variant_name(configuration),
        "time": data.time.values,
        "basis": basis,
        "front": conditions.front_index.values,
        "back": conditions.back_index.values,
        "condition_labels": conditions.values.astype(str),
        "neuron_labels": data.neuron.values.astype(str),
    }
    restart_diagnostics = []
    for fold, fit in enumerate(fits):
        for key in (
            spec.neural_key,
            spec.temporal_key,
            "training_loss",
            "training_objective",
            "restart",
            "n_iterations",
            "converged",
            "restart_training_loss",
            "restart_training_objective",
            "stationarity_residual",
            "restart_stationarity_residual",
            "restart_converged",
        ):
            arrays[f"fold{fold}__{key}"] = fit[key]
        if "baseline" in fit:
            arrays[f"fold{fold}__baseline"] = fit["baseline"]
        losses = fit["restart_training_loss"]
        valid = np.isfinite(losses)
        valid_losses = losses[valid]
        mean_loss = float(valid_losses.mean())
        sse_cv = None
        if len(valid_losses) >= 2 and mean_loss > 0:
            sse_cv = float(valid_losses.std(ddof=1) / mean_loss)
        restart_diagnostics.append(
            {
                "fold": fold,
                "n_attempts": len(losses),
                "n_valid": int(valid.sum()),
                "n_invalid": int((~valid).sum()),
                "n_converged": int(np.count_nonzero(valid & fit["restart_converged"])),
                "sse_cv": sse_cv,
                "fraction_within_1pct": float(
                    np.mean(valid & (losses <= 1.01 * valid_losses.min()))
                ),
            }
        )
    for metric in METRICS:
        arrays[f"fold_{metric}"] = np.asarray(result[metric])
    defined_cv = [d["sse_cv"] for d in restart_diagnostics if d["sse_cv"] is not None]
    row = {
        "model": model,
        "response_formulation": configuration["response_formulation"],
        "variant": shared.variant_name(configuration),
        "n_basis": basis.shape[1],
        "n_neurons": data.sizes["neuron"],
        "n_folds": len(fits),
        "nominal_n_params": nominal_parameter_count(
            model,
            data.sizes["neuron"],
            basis.shape[1],
        ),
        "all_folds_converged": all(fit["converged"] for fit in fits),
        "n_converged_folds": sum(bool(fit["converged"]) for fit in fits),
        "n_restart_attempts": sum(d["n_attempts"] for d in restart_diagnostics),
        "n_valid_restarts": sum(d["n_valid"] for d in restart_diagnostics),
        "n_invalid_restarts": sum(d["n_invalid"] for d in restart_diagnostics),
        "n_converged_restarts": sum(d["n_converged"] for d in restart_diagnostics),
        "restart_sse_cv_mean": float(np.mean(defined_cv)) if defined_cv else np.nan,
        "restart_fraction_within_1pct_mean": float(
            np.mean([d["fraction_within_1pct"] for d in restart_diagnostics])
        ),
        **{metric: float(np.mean(result[metric])) for metric in METRICS},
        **(extra or {}),
    }
    shared.write_scores(
        directory,
        job,
        configuration,
        row,
        arrays,
        {
            "model": model,
            "variant": shared.variant_name(configuration),
            "equation": spec.equation,
            "fit_target": (
                "training-trial baseline subtracted; full loaded window"
                if shared.variant_name(configuration) == "baseline-subtracted"
                else "raw training condition means; no empirical stimulus-mean subtraction"
            ),
            "full_response_reconstruction": (
                "baseline-subtracted response; do not restore baseline"
                if shared.variant_name(configuration) == "baseline-subtracted"
                else "raw response from neural and temporal factors"
            ),
            "fit_time_ms": arrays["time"].tolist(),
            "neural_constraint": "nonnegative",
            "temporal_constraint": "nonnegative",
            "baseline_definition": (
                "Per-neuron scalar, all training trials weighted equally in the pre-stimulus window; heldout excluded"
                if shared.variant_name(configuration) == "baseline-subtracted"
                else "none"
            ),
            "data": load_metadata,
            "n_folds": len(fits),
            "invalid_restart_reasons": [fit["invalid_restart_reasons"] for fit in fits],
            "converged": [bool(fit["converged"]) for fit in fits],
            "restart_diagnostics": restart_diagnostics,
        },
        overwrite,
    )


def build_parser(include_models=True):
    parser = argparse.ArgumentParser(description=__doc__)
    shared.add_data_arguments(parser)
    if include_models:
        parser.add_argument(
            "--models", nargs="+", choices=ALL_MODELS, default=list(ALL_MODELS)
        )
    parser.add_argument("--n-basis", type=int, default=8)
    parser.add_argument("--n-restarts", type=int, default=10)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show the latest worker status on the progress bar",
    )
    return parser


def validate_fit_arguments(args):
    args.variant = shared.variant_name(args.variant)
    shared.validate_data_arguments(args)
    n_time = (args.analysis_end - args.analysis_start) // args.downsample_ms + 1
    if not 1 <= args.n_basis <= n_time:
        raise ValueError(f"Require 1 <= n-basis <= {n_time}")
    if min(args.n_restarts, args.max_iter) < 1 or args.seed < 0:
        raise ValueError(
            "Restarts/iterations must be positive; seed must be nonnegative"
        )
    if not np.isfinite(args.ridge) or args.ridge < 0:
        raise ValueError("Ridge must be finite and nonnegative")


def process_model(job, *, args, conditions, configuration, root):
    session_job, model = job[:3], job[3]
    label = "_".join(session_job)
    if args.verbose:
        shared.report_progress(f"[{label}] model={model} loading recording")
    data, meta = shared.load_session_data(args, session_job, conditions)
    basis, results = run_analysis(
        data,
        conditions,
        models=[model],
        n_basis=args.n_basis,
        ridge=args.ridge,
        n_restarts=args.n_restarts,
        seed=args.seed,
        max_iter=args.max_iter,
        window_start=args.window_start,
        window_end=args.window_end,
        verbose=args.verbose,
        session_label=label,
        variant=args.variant,
        baseline_window=args.baseline_window,
    )
    save_model(
        root / model,
        session_job,
        configuration,
        model,
        results[model],
        basis,
        data,
        conditions,
        meta,
        overwrite=args.overwrite,
    )


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_fit_arguments(args)
    jobs = shared.session_jobs(args)
    conditions = shared.load_conditions(args.category_path)
    configuration = numerical_configuration(args)
    root = args.output_dir / "models" / shared.get_output_name(configuration)
    models = list(dict.fromkeys(args.models))
    for job in jobs:
        for model in models:
            shared.check_outputs(root / model, job, args.overwrite)
    print(f"Encoding output: {root}", flush=True)
    print(
        f"Fitting {len(models)} models for {len(jobs)} session/ROI pairs; each model is saved when all its CV folds finish.",
        flush=True,
    )

    # Finish shared references before model workers to avoid concurrent writes.
    noise_process = partial(ceiling.process_session, args=args, conditions=conditions)
    shared.run_jobs(noise_process, jobs, args.n_jobs, desc="Noise ceilings")
    fit_jobs = [(*job, model) for job in jobs for model in models]
    process = partial(
        process_model,
        args=args,
        conditions=conditions,
        configuration=configuration,
        root=root,
    )
    shared.run_jobs(
        process, fit_jobs, args.n_jobs, desc="Encoding model/session/ROI fits"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

