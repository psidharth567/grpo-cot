"""Hackable GRPO training primitives."""

# Ensure default plugins register on import.
from . import data_plugins as _data_plugins  # noqa: F401
from . import objectives as _objectives  # noqa: F401
from . import reward_plugins as _reward_plugins  # noqa: F401
