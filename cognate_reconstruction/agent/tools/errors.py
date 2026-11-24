"""Tool rejections: the error type tools raise, and DSL parsing that uses it.

``ToolInputError`` itself is defined in
:mod:`cognate_reconstruction.agent.error_codes`, next to the closed code
vocabulary it names, and is re-exported here because that is where tool authors
look for it. It cannot live in this package: ``agent/context.py`` raises it too,
and importing anything from ``agent.tools`` there would close an import cycle.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence

from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.rules.parser import NoOpRuleError, parse_rule
from cognate_reconstruction.schemas.rules import ParsedSoundRule

__all__ = ["ToolInputError", "offender_digest", "parse_rule_or_reject"]


def offender_digest(identifiers: Iterable[str]) -> str:
    """A stable name for *which* items failed a check.

    Goes into `ToolInputError.subject`, which the stall detector compares for
    equality and never parses, and which never reaches the model. Sorted, so
    the order the model happened to write them in cannot make two identical
    failures look different. Hashed, so the value stays short when a node
    commits thirty sets.

    Shared rather than restated because the two callers are the same idea seen
    twice: `verify_commitments` names the sets whose reflexes or support are
    wrong, and `commit_reconstruction` names the rules or sets still missing a
    rationale. Both want the detector to tell "the same mistake on a new item"
    from "the same mistake again".
    """
    return hashlib.sha256(
        ",".join(sorted(identifiers)).encode()
    ).hexdigest()[:16]


def parse_rule_or_reject(
    dsl: str,
    *,
    rule_id: str | None = None,
    phoneme_classes: Mapping[str, Sequence[str]] | None = None,
    phoneme_class_mode: str = "off",
) -> ParsedSoundRule:
    """Parse one rule, converting a parser refusal into a coded rejection.

    Both outcomes are exploratory: the model proposed a sound law and the
    deterministic parser evaluated it. The two codes stay distinct because a rule
    that does not parse and a rule that changes nothing call for different
    repairs.
    """
    effective_classes = None if phoneme_class_mode == "off" else phoneme_classes
    try:
        return parse_rule(
            dsl,
            rule_id=rule_id,
            phoneme_classes=effective_classes,
            phoneme_class_mode=phoneme_class_mode,
        )
    except NoOpRuleError as error:
        raise ToolInputError(str(error), code="no-op-rule") from error
    except ValueError as error:
        msg = str(error)
        if phoneme_class_mode == "off" and (
            "phoneme classes are disabled" in msg
            or ("phoneme class" in msg and "$" in dsl)
        ):
            raise ToolInputError(
                msg,
                code="phoneme-classes-disabled",
                remediation=(
                    "Phoneme classes are disabled (--phoneme-class-mode off). "
                    "Write explicit segment disjunctions like '{p, t, k, ʔ}' "
                    "instead of '$CLASS_ID', or enable --phoneme-class-mode model|file."
                ),
            ) from error
        if (
            "unknown phoneme class" in msg
            or "invalid phoneme class" in msg
            or "phoneme class reference" in msg
        ):
            known = sorted(phoneme_classes.keys()) if phoneme_classes else []
            hint = (
                f"Active phoneme classes: {[f'${cid}' for cid in known]}."
                if known
                else "No phoneme classes are currently defined for this node."
            )
            raise ToolInputError(
                msg,
                code="invalid-phoneme-class",
                remediation=(
                    f"{hint} Define classes in test_proto_assembly(phoneme_classes=...) "
                    "in model mode, or write explicit '{a, b}' sets."
                ),
            ) from error
        raise ToolInputError(msg, code="dsl-parse-error") from error
