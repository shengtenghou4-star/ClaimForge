"""ClaimForge: insurance fraud and portfolio risk intelligence."""

from .modeling import ModelBundle, load_bundle, train_model

__all__ = ["ModelBundle", "load_bundle", "train_model"]
__version__ = "0.1.0"
