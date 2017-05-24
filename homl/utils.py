"""Utilitaires transverses : graines aléatoires, choix du device, chemins de données."""

import os
import random
from pathlib import Path

import numpy as np

#: Racine du dépôt et dossier de cache des jeux de données (non versionné).
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("HOML_DATA", ROOT / "datasets"))


def seed_everything(seed=42):
    """Fixe les graines de ``random``, NumPy et (si installé) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    """``cuda`` si un GPU est disponible, sinon ``mps`` (Mac) ou ``cpu``."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def data_path(*parts, mkdir=True):
    """Chemin dans le cache local des données (créé au besoin)."""
    p = DATA_DIR.joinpath(*parts)
    if mkdir:
        (p if not p.suffix else p.parent).mkdir(parents=True, exist_ok=True)
    return p


def count_params(model, trainable_only=True):
    """Nombre de paramètres d'un ``nn.Module``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
