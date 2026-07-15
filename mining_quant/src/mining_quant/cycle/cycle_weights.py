"""
Cycle-phase-dependent factor weights (α, β, γ).

Isolated from the classifier so that the factor engine can import just
the weight mapping without pulling in the full signal computation stack.
Weights are loaded from ``config/cycle_params.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import yaml


_DEFAULT_WEIGHTS: dict[str, dict[str, float]] = {
    "trough":        {"alpha": 0.50, "beta": 0.35, "gamma": 0.15},
    "early_upcycle": {"alpha": 0.25, "beta": 0.30, "gamma": 0.45},
    "mid_upcycle":   {"alpha": 0.35, "beta": 0.30, "gamma": 0.35},
    "late_upcycle":  {"alpha": 0.50, "beta": 0.20, "gamma": 0.30},
    "downcycle":     {"alpha": 0.55, "beta": 0.25, "gamma": 0.20},
}


class CycleWeights:
    """Maps cycle phase labels to factor weight triples (α, β, γ).

    Parameters
    ----------
    params_file : Path or None
        Path to ``cycle_params.yaml``. If None, built-in defaults are used.

    Notes
    -----
    The weights are guaranteed to sum to 1.0 for every phase. If a loaded
    YAML file produces weights that do not sum to 1.0, a ValueError is raised.
    """

    def __init__(self, params_file: Path | None = None) -> None:
        if params_file is not None and Path(params_file).exists():
            self._weights = self._load_from_yaml(Path(params_file))
        else:
            self._weights = _DEFAULT_WEIGHTS

        self._validate_weights()

    # ------------------------------------------------------------------ public

    def get_weights(self, phase: str) -> dict[str, float]:
        """Return (alpha, beta, gamma) for the given phase.

        Parameters
        ----------
        phase : str
            Phase label (e.g. ``"trough"``, ``"early_upcycle"``).
            Case-insensitive.

        Returns
        -------
        dict with keys 'alpha', 'beta', 'gamma'

        Raises
        ------
        KeyError
            If the phase label is not recognised.
        """
        key = phase.lower()
        if key not in self._weights:
            raise KeyError(
                f"Unknown cycle phase '{phase}'. "
                f"Valid phases: {list(self._weights.keys())}"
            )
        return dict(self._weights[key])

    def all_phases(self) -> list[str]:
        """Return all known phase labels.

        Returns
        -------
        list of str
        """
        return list(self._weights.keys())

    # ------------------------------------------------------------------ private

    @staticmethod
    def _load_from_yaml(filepath: Path) -> dict[str, dict[str, float]]:
        with open(filepath) as f:
            data = yaml.safe_load(f)

        phases = data.get("phases", {})
        weights: dict[str, dict[str, float]] = {}
        for phase_key, phase_data in phases.items():
            weights[phase_key] = {
                "alpha": float(phase_data.get("alpha", 1 / 3)),
                "beta": float(phase_data.get("beta", 1 / 3)),
                "gamma": float(phase_data.get("gamma", 1 / 3)),
            }
        return weights

    def _validate_weights(self) -> None:
        for phase, w in self._weights.items():
            total = w["alpha"] + w["beta"] + w["gamma"]
            if abs(total - 1.0) > 1e-6:
                raise ValueError(
                    f"Weights for phase '{phase}' sum to {total:.6f}, not 1.0. "
                    f"Check cycle_params.yaml."
                )
