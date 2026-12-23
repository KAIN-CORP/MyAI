"""Confirmation policy for desktop actions requested by the model."""

SAFE_ACTIONS = frozenset({"get_running_apps", "get_sysinfo"})


def requires_confirmation(action: str) -> bool:
    return action not in SAFE_ACTIONS
