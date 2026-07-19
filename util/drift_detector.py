from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

try:
    from scipy.stats import ks_2samp
except ImportError:  # pragma: no cover
    ks_2samp = None


@dataclass
class DriftReport:
    drift: bool
    ks_p_value: Optional[float] = None
    ks_statistic: Optional[float] = None
    uncertainty: Optional[float] = None
    uncertainty_threshold: Optional[float] = None
    reasons: list[str] = field(default_factory=list)


class DriftDetector:
    def __init__(
        self,
        ks_p_value_threshold: float = 0.01,
        uncertainty_spike_factor: float = 3.0,
        uncertainty_history_size: int = 50,
        min_uncertainty_history: int = 20,
        cooldown_steps: int = 50,
        consecutive_hits_required: int = 2,
    ):
        self.ks_p_value_threshold = ks_p_value_threshold
        self.uncertainty_spike_factor = uncertainty_spike_factor
        self.uncertainty_history_size = uncertainty_history_size
        self.min_uncertainty_history = min_uncertainty_history
        self.uncertainty_history = deque(maxlen=uncertainty_history_size)
        self.cooldown_steps = cooldown_steps
        self.consecutive_hits_required = consecutive_hits_required
        self.last_drift_step = -cooldown_steps - 1
        self.consecutive_hit_count = 0

    @staticmethod
    def _to_numpy(window):
        if window is None:
            return None
        if isinstance(window, torch.Tensor):
            window = window.detach().cpu().numpy()
        return np.asarray(window)

    def _ks_test(self, current_window, reference_window):
        if ks_2samp is None:
            return None, None
        current_window = self._to_numpy(current_window)
        reference_window = self._to_numpy(reference_window)
        if current_window is None or reference_window is None:
            return None, None
        current_flat = current_window.reshape(-1)
        reference_flat = reference_window.reshape(-1)
        if current_flat.size == 0 or reference_flat.size == 0:
            return None, None
        statistic, p_value = ks_2samp(current_flat, reference_flat)
        return float(statistic), float(p_value)

    def _uncertainty_check(self, uncertainty: Optional[float]):
        if uncertainty is None:
            return False, None
        uncertainty_value = float(np.asarray(uncertainty).mean())
        self.uncertainty_history.append(uncertainty_value)
        if len(self.uncertainty_history) < self.min_uncertainty_history:
            return False, None
        history = np.asarray(self.uncertainty_history, dtype=np.float64)
        mean_value = float(history.mean())
        std_value = float(history.std())
        threshold = mean_value + self.uncertainty_spike_factor * std_value
        return uncertainty_value > threshold, threshold

    def detect(self, current_window, reference_window, uncertainty: Optional[float] = None, current_step: int = 0) -> DriftReport:
        reasons = []
        ks_statistic, p_value = self._ks_test(current_window, reference_window)
        uncertainty_value = None if uncertainty is None else float(np.asarray(uncertainty).mean())
        uncertainty_threshold = None

        # Check for drift signals
        ks_signal = p_value is not None and p_value < self.ks_p_value_threshold
        uncertainty_drift, uncertainty_threshold = self._uncertainty_check(uncertainty)
        uncertainty_signal = uncertainty_drift

        # Do not accumulate hits during cooldown; reset the counter instead.
        in_cooldown = (current_step - self.last_drift_step) < self.cooldown_steps
        if in_cooldown:
            self.consecutive_hit_count = 0
        elif ks_signal or uncertainty_signal:
            self.consecutive_hit_count += 1
        else:
            self.consecutive_hit_count = 0

        # Decide drift based on: consecutive hits met AND cooldown expired
        drift_detected = (self.consecutive_hit_count >= self.consecutive_hits_required) and not in_cooldown

        if drift_detected:
            if ks_signal:
                reasons.append(f"ks(p={p_value:.6f})")
            if uncertainty_signal:
                reasons.append("uncertainty_spike")
            self.last_drift_step = current_step
            self.consecutive_hit_count = 0

        return DriftReport(
            drift=drift_detected,
            ks_p_value=p_value,
            ks_statistic=ks_statistic,
            uncertainty=uncertainty_value,
            uncertainty_threshold=uncertainty_threshold,
            reasons=reasons,
        )
