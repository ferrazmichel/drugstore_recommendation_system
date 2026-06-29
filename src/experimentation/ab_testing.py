"""
A/B Testing & Experiment Design module for the recommendation system.

Implements:
- Experiment assignment (deterministic hashing for consistency)
- Multi-armed bandit for dynamic traffic allocation (Thompson Sampling)
- Metrics collection and statistical significance testing
- Experiment lifecycle management

Inspired by platforms like Eppo, Statsig, and internal experimentation systems.
"""
import hashlib
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum
from scipy import stats
from datetime import datetime
import logging
import json

logger = logging.getLogger(__name__)


class ExperimentStatus(Enum):
    DRAFT = "draft"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    ROLLED_BACK = "rolled_back"


@dataclass
class Variant:
    name: str
    weight: float  # Traffic allocation weight (0-1)
    config: Dict  # Variant-specific configuration
    description: str = ""


@dataclass
class ExperimentConfig:
    """Configuration for an A/B experiment."""
    experiment_id: str
    name: str
    description: str
    variants: List[Variant]
    primary_metric: str  # e.g., "conversion_rate", "revenue_per_user"
    secondary_metrics: List[str] = field(default_factory=list)
    min_sample_size: int = 1000  # Minimum users per variant for significance
    significance_level: float = 0.05
    min_detectable_effect: float = 0.02  # 2% MDE
    status: ExperimentStatus = ExperimentStatus.DRAFT
    start_date: Optional[str] = None
    end_date: Optional[str] = None


class ExperimentAssigner:
    """
    Deterministic experiment assignment using consistent hashing.

    Ensures:
    - Same user always sees same variant (consistency)
    - Uniform distribution across variants
    - No cross-experiment contamination (uses experiment_id as salt)
    """

    def assign_variant(
        self,
        user_id: str,
        experiment: ExperimentConfig,
    ) -> Optional[Variant]:
        """
        Assign a user to an experiment variant.

        Uses MD5 hash of (experiment_id + user_id) mapped to [0, 1)
        then assigns based on cumulative weight thresholds.

        Args:
            user_id: The user to assign
            experiment: The experiment configuration

        Returns:
            The assigned Variant, or None if experiment is not running
        """
        if experiment.status != ExperimentStatus.RUNNING:
            return None

        # Deterministic hash
        hash_input = f"{experiment.experiment_id}:{user_id}"
        hash_value = int(hashlib.md5(hash_input.encode()).hexdigest(), 16)
        bucket = (hash_value % 10000) / 10000.0  # [0, 1) with 0.01% granularity

        # Assign to variant based on cumulative weights
        cumulative = 0.0
        for variant in experiment.variants:
            cumulative += variant.weight
            if bucket < cumulative:
                return variant

        # Fallback to last variant (handles floating point edge cases)
        return experiment.variants[-1]

    def is_in_experiment(
        self,
        user_id: str,
        experiment: ExperimentConfig,
        traffic_percentage: float = 1.0,
    ) -> bool:
        """
        Check if user is in the experiment (traffic gating).

        Allows ramping experiments to a fraction of total traffic.
        """
        hash_input = f"gate:{experiment.experiment_id}:{user_id}"
        hash_value = int(hashlib.md5(hash_input.encode()).hexdigest(), 16)
        bucket = (hash_value % 10000) / 10000.0
        return bucket < traffic_percentage


class ThompsonSamplingBandit:
    """
    Multi-armed bandit using Thompson Sampling for dynamic traffic allocation.

    Use this instead of fixed A/B splits when:
    - You want to minimize regret during the experiment
    - You have many variants to test
    - You want automatic convergence to the best variant

    Uses Beta distribution for binary outcomes (click/no-click, purchase/no-purchase).
    """

    def __init__(self, variant_names: List[str]):
        self.variant_names = variant_names
        # Beta distribution parameters: (successes + 1, failures + 1)
        self.alpha = {name: 1.0 for name in variant_names}  # Prior successes
        self.beta = {name: 1.0 for name in variant_names}  # Prior failures

    def select_variant(self) -> str:
        """
        Select a variant using Thompson Sampling.

        Draws from each variant's Beta posterior and selects the highest.
        """
        samples = {
            name: np.random.beta(self.alpha[name], self.beta[name])
            for name in self.variant_names
        }
        return max(samples, key=samples.get)

    def update(self, variant_name: str, reward: float):
        """
        Update beliefs after observing a reward.

        Args:
            variant_name: Which variant was shown
            reward: 1.0 for success (click, purchase), 0.0 for failure
        """
        if variant_name not in self.variant_names:
            raise ValueError(f"Unknown variant: {variant_name}")

        if reward > 0:
            self.alpha[variant_name] += reward
        else:
            self.beta[variant_name] += 1.0

    def get_allocation_probabilities(self, n_simulations: int = 10000) -> Dict[str, float]:
        """
        Estimate current probability of each variant being the best.

        Useful for monitoring and deciding when to stop the experiment.
        """
        wins = {name: 0 for name in self.variant_names}

        for _ in range(n_simulations):
            samples = {
                name: np.random.beta(self.alpha[name], self.beta[name])
                for name in self.variant_names
            }
            winner = max(samples, key=samples.get)
            wins[winner] += 1

        return {name: count / n_simulations for name, count in wins.items()}

    def get_stats(self) -> Dict[str, Dict]:
        """Get current statistics for each variant."""
        return {
            name: {
                "successes": self.alpha[name] - 1,
                "failures": self.beta[name] - 1,
                "mean": self.alpha[name] / (self.alpha[name] + self.beta[name]),
                "total_samples": (self.alpha[name] - 1) + (self.beta[name] - 1),
            }
            for name in self.variant_names
        }


class ExperimentAnalyzer:
    """
    Statistical analysis for experiment results.

    Provides:
    - Frequentist hypothesis testing (t-test, chi-squared)
    - Confidence intervals
    - Power analysis
    - Sequential testing (for early stopping)
    """

    def __init__(self, significance_level: float = 0.05):
        self.significance_level = significance_level

    def analyze_binary_metric(
        self,
        control_successes: int,
        control_total: int,
        treatment_successes: int,
        treatment_total: int,
    ) -> Dict:
        """
        Analyze a binary metric (e.g., conversion rate) using proportions z-test.

        Returns:
            Dict with p-value, confidence interval, lift, and significance flag
        """
        control_rate = control_successes / max(control_total, 1)
        treatment_rate = treatment_successes / max(treatment_total, 1)

        # Pooled proportion
        pooled = (control_successes + treatment_successes) / (control_total + treatment_total)
        se = np.sqrt(pooled * (1 - pooled) * (1 / control_total + 1 / treatment_total))

        if se == 0:
            return {
                "control_rate": control_rate,
                "treatment_rate": treatment_rate,
                "lift": 0.0,
                "p_value": 1.0,
                "is_significant": False,
                "confidence_interval": (0.0, 0.0),
            }

        z_stat = (treatment_rate - control_rate) / se
        p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

        # 95% confidence interval for the difference
        z_critical = stats.norm.ppf(1 - self.significance_level / 2)
        ci_lower = (treatment_rate - control_rate) - z_critical * se
        ci_upper = (treatment_rate - control_rate) + z_critical * se

        lift = (treatment_rate - control_rate) / max(control_rate, 1e-10)

        return {
            "control_rate": control_rate,
            "treatment_rate": treatment_rate,
            "lift": lift,
            "lift_percentage": lift * 100,
            "p_value": p_value,
            "z_statistic": z_stat,
            "is_significant": p_value < self.significance_level,
            "confidence_interval": (ci_lower, ci_upper),
            "sample_size_control": control_total,
            "sample_size_treatment": treatment_total,
        }

    def analyze_continuous_metric(
        self,
        control_values: np.ndarray,
        treatment_values: np.ndarray,
    ) -> Dict:
        """
        Analyze a continuous metric (e.g., revenue per user) using Welch's t-test.
        """
        t_stat, p_value = stats.ttest_ind(control_values, treatment_values, equal_var=False)

        control_mean = np.mean(control_values)
        treatment_mean = np.mean(treatment_values)
        lift = (treatment_mean - control_mean) / max(abs(control_mean), 1e-10)

        # Confidence interval using bootstrap
        ci_lower, ci_upper = self._bootstrap_ci(control_values, treatment_values)

        return {
            "control_mean": control_mean,
            "treatment_mean": treatment_mean,
            "control_std": np.std(control_values),
            "treatment_std": np.std(treatment_values),
            "lift": lift,
            "lift_percentage": lift * 100,
            "p_value": p_value,
            "t_statistic": t_stat,
            "is_significant": p_value < self.significance_level,
            "confidence_interval": (ci_lower, ci_upper),
        }

    def _bootstrap_ci(
        self,
        control: np.ndarray,
        treatment: np.ndarray,
        n_bootstrap: int = 5000,
    ) -> Tuple[float, float]:
        """Compute bootstrap confidence interval for the difference in means."""
        diffs = []
        for _ in range(n_bootstrap):
            c_sample = np.random.choice(control, size=len(control), replace=True)
            t_sample = np.random.choice(treatment, size=len(treatment), replace=True)
            diffs.append(np.mean(t_sample) - np.mean(c_sample))

        alpha = self.significance_level
        return (
            np.percentile(diffs, alpha / 2 * 100),
            np.percentile(diffs, (1 - alpha / 2) * 100),
        )

    def compute_required_sample_size(
        self,
        baseline_rate: float,
        min_detectable_effect: float,
        power: float = 0.8,
    ) -> int:
        """
        Compute required sample size per variant for a given MDE and power.

        Uses the formula for two-proportion z-test.
        """
        p1 = baseline_rate
        p2 = baseline_rate * (1 + min_detectable_effect)

        z_alpha = stats.norm.ppf(1 - self.significance_level / 2)
        z_beta = stats.norm.ppf(power)

        pooled_var = p1 * (1 - p1) + p2 * (1 - p2)
        n = ((z_alpha + z_beta) ** 2 * pooled_var) / (p2 - p1) ** 2

        return int(np.ceil(n))

    def check_sequential_significance(
        self,
        p_values_over_time: List[float],
        alpha_spending_function: str = "obrien_fleming",
    ) -> Dict:
        """
        Sequential testing with alpha-spending to allow early stopping.

        Prevents inflating Type I error from peeking at results.

        Args:
            p_values_over_time: P-values at each interim analysis
            alpha_spending_function: "obrien_fleming" or "pocock"

        Returns:
            Dict with adjusted thresholds and stopping decision
        """
        n_looks = len(p_values_over_time)
        if n_looks == 0:
            return {"should_stop": False, "reason": "no data"}

        # O'Brien-Fleming spending function
        if alpha_spending_function == "obrien_fleming":
            # Approximate: boundary decreases with more looks
            boundaries = [
                self.significance_level * (k / n_looks) ** 2
                for k in range(1, n_looks + 1)
            ]
        else:  # Pocock: constant boundary
            boundaries = [self.significance_level / n_looks] * n_looks

        latest_p = p_values_over_time[-1]
        current_boundary = boundaries[-1]

        return {
            "should_stop": latest_p < current_boundary,
            "latest_p_value": latest_p,
            "adjusted_threshold": current_boundary,
            "n_interim_analyses": n_looks,
            "spending_function": alpha_spending_function,
        }


# ─────────────────────────────────────────────────────────────────
# Pre-configured experiments for the drugstore recommendation system
# ─────────────────────────────────────────────────────────────────

EXPERIMENTS = {
    "rec_model_v2": ExperimentConfig(
        experiment_id="exp_001",
        name="Recommendation Model V2 vs V1",
        description="Test new Two-Tower model with seasonal features against current production model",
        variants=[
            Variant(name="control", weight=0.5, config={"model_version": "v1.0.0"}),
            Variant(name="treatment", weight=0.5, config={"model_version": "v2.0.0"}),
        ],
        primary_metric="conversion_rate",
        secondary_metrics=["revenue_per_user", "ctr", "items_per_session"],
        min_sample_size=5000,
        status=ExperimentStatus.RUNNING,
    ),
    "replenishment_nudge": ExperimentConfig(
        experiment_id="exp_002",
        name="Replenishment Nudge Position",
        description="Test showing replenishment suggestions in different positions on the homepage",
        variants=[
            Variant(name="control", weight=0.33, config={"position": "none"}),
            Variant(name="top_banner", weight=0.33, config={"position": "top"}),
            Variant(name="sidebar", weight=0.34, config={"position": "sidebar"}),
        ],
        primary_metric="replenishment_conversion_rate",
        secondary_metrics=["revenue_per_user", "return_rate_7d"],
        min_sample_size=3000,
        status=ExperimentStatus.RUNNING,
    ),
    "ranking_diversity": ExperimentConfig(
        experiment_id="exp_003",
        name="Category Diversity in Rankings",
        description="Test different levels of category diversity in final recommendations",
        variants=[
            Variant(name="low_diversity", weight=0.33, config={"max_per_category": 5}),
            Variant(name="medium_diversity", weight=0.34, config={"max_per_category": 3}),
            Variant(name="high_diversity", weight=0.33, config={"max_per_category": 2}),
        ],
        primary_metric="ctr",
        secondary_metrics=["conversion_rate", "category_coverage"],
        min_sample_size=4000,
        status=ExperimentStatus.RUNNING,
    ),
}
