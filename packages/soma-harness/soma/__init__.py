# SPDX-License-Identifier: GPL-3.0-or-later
"""Soma: a thin, verifier-gated agent harness for local open-weight models."""
from .bundle import Bundle, BundleError
from .crafts import MountedCraft, CraftRouter
from .experience import ExperienceLog
from .handbook import Handbook
from .models import Endpoint, ModelRouter
from .orchestrator import Soma
from .skills import SkillStore
from .verify import CommandVerifier, Verifier, run_gate

__version__ = "0.1.0"
__all__ = [
    "Bundle", "BundleError", "MountedCraft", "CraftRouter", "ExperienceLog", "Handbook",
    "Endpoint", "ModelRouter", "Soma", "SkillStore", "CommandVerifier", "Verifier", "run_gate",
]
