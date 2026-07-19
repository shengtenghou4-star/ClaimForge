"""ClaimForge: insurance claims decision intelligence and portfolio risk."""

from .modeling import ModelBundle, load_bundle, train_model

__all__ = ["ModelBundle", "load_bundle", "train_model"]
__version__ = "0.6.0"
