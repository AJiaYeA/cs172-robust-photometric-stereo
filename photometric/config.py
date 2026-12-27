"""Load the experiment configuration from YAML."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "main.yaml"


def load_config(path=DEFAULT_CONFIG):
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def irls_options(config):
    """Map the YAML C settings onto solve_irls keyword arguments."""
    settings = config["methods"]["C"]
    return {
        "sigma_factor": float(settings["sigma_factor"]),
        "mad_factor": float(settings["mad_factor"]),
        "scale_floor": float(settings["scale_floor"]),
        "relative_tolerance": float(settings["relative_tolerance"]),
        "denominator_floor": float(settings["relative_denominator_floor"]),
        "max_iterations": int(settings["max_iterations"]),
    }
