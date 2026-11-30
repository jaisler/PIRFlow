# SPDX-License-Identifier: MIT
"""Adapt data, observation, and optionally PDE weights using gradients."""

import math
from collections.abc import Mapping

import torch


DATA_LOSS_WEIGHT_NAMES = (
    "w_rho", "w_u", "w_v", "w_p", "w_mut",
    "w_obs_sch", "w_obs_u", "w_obs_v", "w_obs_p",
)
RESIDUAL_LOSS_WEIGHT_NAMES = ("w_f1", "w_f2", "w_f3", "w_f4")


class GradientAdaptiveWeights:
    """Balance data gradients against the aggregate PDE-loss gradient.

    Uses Wang, Teng and Perdikaris, arXiv:2001.04536v1, Eqs. (40)-(41):
    https://arxiv.org/html/2001.04536v1#S2.SS5

    For each unweighted data loss Li, calculate
    ``target = max(abs(grad(Lres))) / mean(abs(grad(Li)))``, followed by
    ``weight = (1 - alpha) * weight + alpha * target``.
    The supplied residual loss includes the PDE coefficients. All
    supplied trainable network parameters enter the statistics; unused
    parameters count as zeros in the mean. This is max/mean balancing,
    not equalization of L2 gradient norms across all loss terms.

    With ``balance_residuals=True``, first balance the four unweighted PDE
    losses using their mean absolute parameter gradients G_j. Targets are
    proportional to 1/G_j, normalized to the sum of the configured weights
    of the usable equations, then smoothed and bounded. The resulting PDE
    loss becomes the reference for data adaptation. This optional extension
    is separate from the cited max/mean data-weighting rule.

    Call ``update`` on Adam iterations selected by ``PhysicsInformedNN.fit``,
    before assembling the weighted total and before backward. ``fit`` owns
    the update schedule and increments ``adam_steps`` after each Adam step,
    including the initial fixed-weight ``warmup_iterations``. Updates begin
    on the first step after warm-up, then repeat at ``update_frequency``.
    This class stores the counter for checkpointing but never advances it.
    Other phases never change the weights.

    Configured coefficients initialize adaptation. Zero or omitted data
    coefficients stay disabled. PDE coefficients stay fixed unless residual
    balancing is enabled. Missing, detached, nonfinite or tiny-gradient
    losses are skipped. ``epsilon`` is a skip threshold, not an additive
    denominator term. Optional positive bounds apply to successful updates.
    Candidates exceeding the loss tensor's dtype range are skipped.

    ``weights_for('validation')`` and ``weights_for('test')`` return the
    original configured weights. ``weights_for('lbfgs')`` returns the final
    adapted weights, which remain frozen as long as the phase is lbfgs.
    Supervised models and disabled configurations always use fixed weights.
    """

    _PHASES = ("adam", "lbfgs", "validation", "test")

    def __init__(self, config, weights, model):
        
        # Is config a mapping (dict-like)?
        if not isinstance(config, Mapping):
            raise ValueError("loss.adaptive_weighting must be a mapping")

        # Is weights a mapping (dict-like)?
        if not isinstance(weights, Mapping):
            raise ValueError("weights must be a mapping of names to scalars")

        # Enable adaptation only for physics-informed models.
        # TODO: Consider enabling for supervised models with multiple 
        # data modalities.
        enabled = config.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("loss.adaptive_weighting.enabled must be a boolean")

        # Enable only for physics-informed models.
        if enabled and model == "pinn":
            self.enabled = True
        else:
            self.enabled = False

        # Balance PDE gradients against each other before using the aggregate
        self.balance_residuals = config.get("balance_residuals", False)
        if not isinstance(self.balance_residuals, bool):
            raise ValueError("loss.adaptive_weighting.balance_residuals must be a boolean")

        # The training loop uses the warm-up and interval to schedule updates.
        # The warm-up iterations value give the number of initial Adam steps
        # before the activation of the adaptive weighting.
        self.warmup_iterations = config.get("warmup_iterations", 0)
        if type(self.warmup_iterations) is not int or self.warmup_iterations < 0:
            raise ValueError("warmup_iterations must be a nonnegative integer")

        # Frequency that the weights are updated.
        self.update_frequency = config.get("update_frequency", 10)
        if type(self.update_frequency) is not int or self.update_frequency <= 0:
            raise ValueError("update_frequency must be a positive integer")

        # Smoothing factor for the EMA
        self.alpha = self._finite_float(config.get("alpha", 0.9), "alpha")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")

        # Minimum useful gradient magnitude for each loss term.
        self.epsilon = self._finite_float(config.get("epsilon", 1e-12), "epsilon")
        if self.epsilon <= 0.0:
            raise ValueError("epsilon must be finite and positive")

        # Optional limits on adapted weights.
        self.min_weight = self._optional_bound(
            config.get("min_weight"), "min_weight"
        )
        self.max_weight = self._optional_bound(
            config.get("max_weight"), "max_weight"
        )
        if self.min_weight is not None and self.max_weight is not None:
            if self.min_weight > self.max_weight:
                raise ValueError("min_weight must be <= max_weight")

        # Keep the configured weights for validation and disabled terms.
        self._initial_weights = self._validated_weights(weights)
        self.weights = self._initial_weights.copy()
        self.adam_steps = 0

    def _finite_float(self, value, name):
        """Convert a scalar setting to a finite float; reject booleans."""

        # Check if this is a boolean 
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a finite number")
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{name} must be a finite number") from error
        if not math.isfinite(result):
            raise ValueError(f"{name} must be a finite number")
        return result

    def _optional_bound(self, value, name):
        """Return an optional finite, strictly positive weight bound."""
        if value is None:
            return None
        value = self._finite_float(value, name)
        if value <= 0.0:
            raise ValueError(f"{name} must be positive or null")
        return value

    def _validated_weights(self, weights):
        """Copy finite, nonnegative scalar coefficients."""
        validated_weights = {}
        for name, value in weights.items():
            if not isinstance(name, str):
                raise ValueError("Weight names must be strings")

            weight = self._finite_float(value, name)
            if weight < 0.0:
                raise ValueError("Loss weights must be nonnegative")
            validated_weights[name] = weight

        return validated_weights
