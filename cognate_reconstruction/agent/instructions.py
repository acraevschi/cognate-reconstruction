"""Load the versioned behavioral instructions packaged with the agent."""

from __future__ import annotations

from importlib.resources import files

INVENTORY_PROTOCOLS: tuple[str, ...] = ("stored-hypothesis", "full-payload")
"""Canonical inventory protocols accepted by the agent runtime."""

_INVENTORY_PROTOCOL_ALIASES: dict[str, str] = {
    "stored-hypothesis-v2": "stored-hypothesis",
}


def normalize_inventory_protocol(protocol: str) -> str:
    """Normalize an inventory protocol name, mapping legacy aliases to canonical form.

    `"stored-hypothesis-v2"` is accepted as a backwards-compatible alias for
    `"stored-hypothesis"`. Unknown values raise `ValueError`.
    """
    canonical = _INVENTORY_PROTOCOL_ALIASES.get(protocol, protocol)
    if canonical not in INVENTORY_PROTOCOLS:
        raise ValueError("unknown inventory protocol")
    return canonical


def load_agent_instructions(*, inventory_protocol: str = "stored-hypothesis") -> str:
    canonical = normalize_inventory_protocol(inventory_protocol)
    prompts_dir = files("cognate_reconstruction.agent").joinpath("prompts")
    base = prompts_dir.joinpath("system_prompt.md").read_text(encoding="utf-8")
    if canonical == "stored-hypothesis":
        addendum = prompts_dir.joinpath("stored_hypothesis.md").read_text(
            encoding="utf-8"
        )
        return base.rstrip("\n") + "\n\n" + addendum.lstrip("\n")
    return base


def load_family_workspace_instructions() -> str:
    """Load the unified FamilyWorkspace comparative-linguist system prompt."""
    prompts_dir = files("cognate_reconstruction.agent").joinpath("prompts")
    return prompts_dir.joinpath("family_workspace_prompt.md").read_text(
        encoding="utf-8"
    )
