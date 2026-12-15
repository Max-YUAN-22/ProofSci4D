"""Epistemic Value-of-Information (VoI/$) Runtime for 4D Scientific Hypothesis Exploration."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List

import numpy as np


@dataclass
class HypothesisCandidate:
    candidate_id: str
    domain: str  # "4d_aidd" or "4d_dental"
    prior_mean: float
    prior_std: float
    true_quality: float  # Hidden ground-truth 4D stability/clinical score in [0, 1]
    cheap_3d_cost: float = 0.05
    expensive_4d_cost: float = 1.00
    evaluated_3d: bool = False
    evaluated_4d: bool = False
    posterior_mean: float = 0.0
    posterior_std: float = 0.0

    def __post_init__(self) -> None:
        self.posterior_mean = self.prior_mean
        self.posterior_std = self.prior_std


def expected_improvement(mean: float, std: float, best_so_far: float) -> float:
    """Closed-form Gaussian Expected Improvement (VoI proxy)."""
    if std <= 1e-8:
        return 0.0
    z = (mean - best_so_far) / std
    # Standard normal PDF and CDF via math.erf (zero extra dependency overhead)
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return max(0.0, (mean - best_so_far) * cdf + std * pdf)


def run_epistemic_voi_allocation(
    candidates: List[HypothesisCandidate],
    total_budget_usd: float,
    strategy: str = "epistemic_voi",  # "uniform_4d", "greedy_3d_then_4d", "epistemic_voi"
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare compute allocation strategies for discovering top 4D-AIDD / 4D-Dental candidates.

    - `uniform_4d`: Runs expensive 4D simulation directly on candidates until budget runs out.
    - `greedy_3d_then_4d`: Screens all candidates with cheap 3D proxy, then runs 4D on top-K.
    - `epistemic_voi`: Dynamically picks the next (candidate, fidelity in {3D, 4D}) action maximizing
      Expected Information Gain per Dollar (VoI / Cost) using Bayesian posterior updates!
    """
    rng = np.random.default_rng(seed)
    cands = [
        HypothesisCandidate(
            candidate_id=c.candidate_id,
            domain=c.domain,
            prior_mean=c.prior_mean,
            prior_std=c.prior_std,
            true_quality=c.true_quality,
            cheap_3d_cost=c.cheap_3d_cost,
            expensive_4d_cost=c.expensive_4d_cost,
        )
        for c in candidates
    ]

    spent = 0.0
    evals_3d = 0
    evals_4d = 0
    best_confirmed_4d = 0.0
    best_true_found = 0.0

    def _observe_3d(c: HypothesisCandidate) -> None:
        nonlocal spent, evals_3d
        spent += c.cheap_3d_cost
        evals_3d += 1
        c.evaluated_3d = True
        noise_std = 0.12
        obs = float(np.clip(c.true_quality + rng.normal(0.0, noise_std), 0.0, 1.0))
        # Exact conjugate Gaussian posterior update
        prec_prior = 1.0 / (c.posterior_std ** 2)
        prec_obs = 1.0 / (noise_std ** 2)
        c.posterior_mean = (prec_prior * c.posterior_mean + prec_obs * obs) / (prec_prior + prec_obs)
        c.posterior_std = math.sqrt(1.0 / (prec_prior + prec_obs))

    def _observe_4d(c: HypothesisCandidate) -> None:
        nonlocal spent, evals_4d, best_confirmed_4d, best_true_found
        spent += c.expensive_4d_cost
        evals_4d += 1
        c.evaluated_4d = True
        noise_std = 0.02
        obs = float(np.clip(c.true_quality + rng.normal(0.0, noise_std), 0.0, 1.0))
        c.posterior_mean = obs
        c.posterior_std = noise_std
        if obs > best_confirmed_4d:
            best_confirmed_4d = obs
        if c.true_quality > best_true_found:
            best_true_found = c.true_quality

    if strategy == "uniform_4d":
        for c in cands:
            if spent + c.expensive_4d_cost > total_budget_usd:
                break
            _observe_4d(c)

    elif strategy == "greedy_3d_then_4d":
        for c in cands:
            if spent + c.cheap_3d_cost > total_budget_usd:
                break
            _observe_3d(c)
        for c in sorted(cands, key=lambda x: -x.posterior_mean):
            if spent + c.expensive_4d_cost > total_budget_usd:
                break
            _observe_4d(c)

    elif strategy == "epistemic_voi":
        # Principled Multi-Fidelity VoI/$ loop:
        # 1) Measure 3D screening VoI against the best known posterior incumbent (not 0.0)
        #    so mediocre unscreened candidates stop wasting budget once strong hits emerge.
        # 2) Reserve budget awareness: promote top 3D-screened candidates to 4D confirmation
        #    as soon as their expected confirmation value per dollar exceeds further 3D screening.
        while True:
            best_action = None
            best_score = -1.0
            remaining_budget = total_budget_usd - spent
            screened_means = [c.posterior_mean for c in cands if c.evaluated_3d and not c.evaluated_4d]
            top_screened = max(screened_means) if screened_means else 0.0
            incumbent_for_3d = max(best_confirmed_4d, 0.90 * top_screened, 0.55)

            # Force/prioritize 4D confirmation if remaining budget can only fund <= 4 more 4D runs
            # and we already have screened candidates waiting for confirmation.
            in_confirm_phase = (remaining_budget <= 4.5 * cands[0].expensive_4d_cost) and bool(screened_means)

            for c in cands:
                if not in_confirm_phase and not c.evaluated_3d and spent + c.cheap_3d_cost <= total_budget_usd:
                    voi_3d = 0.50 * expected_improvement(c.posterior_mean, c.posterior_std, incumbent_for_3d)
                    score_3d = voi_3d / c.cheap_3d_cost
                    if score_3d > best_score:
                        best_score = score_3d
                        best_action = ("3d", c)
                if not c.evaluated_4d and spent + c.expensive_4d_cost <= total_budget_usd:
                    voi_4d = expected_improvement(c.posterior_mean, c.posterior_std, best_confirmed_4d)
                    if c.evaluated_3d:
                        voi_4d += 0.50 * max(0.0, c.posterior_mean - best_confirmed_4d)
                    score_4d = voi_4d / c.expensive_4d_cost
                    if score_4d > best_score:
                        best_score = score_4d
                        best_action = ("4d", c)

            if best_action is None or best_score <= 1e-9:
                break
            fid, cand = best_action
            if fid == "3d":
                _observe_3d(cand)
            else:
                _observe_4d(cand)

    oracle_best = max(c.true_quality for c in cands)
    return {
        "strategy": strategy,
        "spent_usd": round(spent, 2),
        "evals_3d": evals_3d,
        "evals_4d": evals_4d,
        "best_true_4d_discovered": round(best_true_found, 4),
        "oracle_best": round(oracle_best, 4),
        "regret": round(oracle_best - best_true_found, 4),
    }
