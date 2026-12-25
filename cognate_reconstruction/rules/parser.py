"""Parser for the sound-law and conditioning-environment DSL."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

from cognate_reconstruction.phonology.features import normalize_stress_spacing_in_dsl
from cognate_reconstruction.schemas.rules import (
    ContextExpression,
    ParsedSoundRule,
    RuleEnvironment,
    SegmentExpression,
)

_NEGATION_ERROR = (
    "negation ('!') is not supported in conditioning environments; "
    "express the elsewhere branch with conditioning=None or rule ordering"
)
_FORBIDDEN_LITERAL_CHARS = frozenset("#_>/{},!$@")
_FORBIDDEN_CLASS_ID_CHARS = frozenset("#>/{},!$@")
_PROSODIC_MODIFIER_ERROR = (
    "prosodic modifier ('@...', e.g. @stressed/@unstressed/@onset/@coda) is not "
    "supported by legacy parse_rule/parse_environment; use ForwardRuleEngine.parse() instead"
)


class NoOpRuleError(ValueError):
    """A syntactically valid rule that cannot change any token sequence.

    A subclass rather than a message check: callers that need to tell "the model
    wrote nonsense" apart from "the model wrote a rule that does nothing" should
    not have to match on prose. It stays a ``ValueError`` so existing handling is
    unaffected.
    """


def _tokens(text: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    stripped = text.strip()
    if stripped in {"", "Ø", "∅"}:
        if allow_empty:
            return ()
        raise ValueError("empty segment expression is not allowed here")
    if "@" in stripped:
        raise ValueError(_PROSODIC_MODIFIER_ERROR)
    if "#" in stripped or "_" in stripped:
        raise ValueError("word boundary and focus markers are only valid in environments")
    tokens = tuple(stripped.split()) if any(char.isspace() for char in stripped) else (stripped,)
    for token in tokens:
        if token in {"Ø", "∅"}:
            raise ValueError(
                "empty deletion marker 'Ø' is only allowed as a lone replacement"
            )
        for char in token:
            if char in _FORBIDDEN_LITERAL_CHARS:
                raise ValueError(
                    f"invalid DSL syntax character {char!r} in segment token {token!r}"
                )
    return tokens


def _validate_literal_token(token: str) -> str:
    stripped = token.strip()
    if not stripped or stripped in {"Ø", "∅"}:
        raise ValueError("empty segment expression is not allowed here")
    if "@" in stripped:
        raise ValueError(f"{_PROSODIC_MODIFIER_ERROR} (got {stripped!r})")
    if any(ch.isspace() for ch in stripped):
        raise ValueError(f"whitespace is not allowed inside context token {stripped!r}")
    if "#" in stripped or "_" in stripped:
        raise ValueError("word boundary and focus markers are only valid in environments")
    for char in stripped:
        if char in _FORBIDDEN_LITERAL_CHARS:
            raise ValueError(
                f"invalid character {char!r} in conditioning environment token {stripped!r}"
            )
    return stripped


def _expand_context_item(
    item: str,
    *,
    phoneme_classes: Mapping[str, Sequence[str]] | None = None,
    phoneme_class_mode: str = "off",
) -> tuple[str, ...]:
    if item.startswith("$"):
        class_id = item[1:]
        if not class_id:
            raise ValueError("phoneme class reference '$' must name a class")
        if any(ch.isspace() for ch in class_id) or any(
            ch in _FORBIDDEN_CLASS_ID_CHARS for ch in class_id
        ):
            raise ValueError(f"invalid phoneme class reference '${class_id}'")
        if phoneme_class_mode == "off":
            raise ValueError(
                f"phoneme class reference '${class_id}' is not allowed when "
                "phoneme classes are disabled (--phoneme-class-mode off)"
            )
        members = (phoneme_classes or {}).get(class_id)
        if not members:
            raise ValueError(f"unknown phoneme class '${class_id}'")
        return tuple(_validate_literal_token(member) for member in members)
    return (_validate_literal_token(item),)


def _is_class_alnum(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _find_focus_positions(
    raw_environment: str,
    *,
    phoneme_classes: Mapping[str, Sequence[str]] | None = None,
    phoneme_class_mode: str = "off",
) -> list[int]:
    """Return indices of focus '_' markers, ignoring '_' inside '$CLASS_ID' names."""
    positions: list[int] = []
    class_spans: list[tuple[int, int, bool]] = []
    brace_depth = 0
    i = 0
    n = len(raw_environment)
    while i < n:
        ch = raw_environment[i]
        if ch == "{":
            brace_depth += 1
            i += 1
            continue
        if ch == "}":
            brace_depth = max(0, brace_depth - 1)
            i += 1
            continue
        if ch == "$":
            j = i + 1
            while j < n:
                nxt = raw_environment[j]
                if _is_class_alnum(nxt):
                    j += 1
                elif nxt == "_" and j + 1 < n and _is_class_alnum(raw_environment[j + 1]):
                    j += 1
                else:
                    break
            class_spans.append((i, j, brace_depth > 0))
            i = j
            continue
        if ch == "_":
            positions.append(i)
        i += 1

    if positions:
        return positions

    # No standalone '_' was found outside '$...' runs. Handle unspaced forms
    # like '$V_i' or '$STOP_CODA_i' where a top-level '$' token directly abuts
    # the focus '_' followed by an alphanumeric right-context segment.
    known_classes = (
        frozenset(phoneme_classes.keys())
        if phoneme_classes and phoneme_class_mode != "off"
        else frozenset()
    )
    known_prefix_positions: list[int] = []
    fallback_positions: list[int] = []
    for start_idx, end_idx, in_braces in class_spans:
        if in_braces:
            continue
        full_name = raw_environment[start_idx + 1 : end_idx]
        internal_underscores = [
            u
            for u in range(start_idx + 2, end_idx)
            if raw_environment[u] == "_"
        ]
        if not internal_underscores:
            continue
        matched_known = [
            u
            for u in internal_underscores
            if raw_environment[start_idx + 1 : u] in known_classes
        ]
        if matched_known:
            known_prefix_positions.extend(matched_known)
            continue
        if full_name in known_classes:
            # Known class ID with no focus marker (e.g. bare '$STOP_CODA').
            continue
        fallback_positions.extend(internal_underscores)

    if known_prefix_positions:
        return known_prefix_positions
    return fallback_positions


def _parse_context_side(
    text: str,
    *,
    phoneme_classes: Mapping[str, Sequence[str]] | None = None,
    phoneme_class_mode: str = "off",
) -> tuple[tuple[str, ...], ...]:
    slots: list[tuple[str, ...]] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        if text[i] == "{":
            close = text.find("}", i + 1)
            if close == -1:
                raise ValueError("unclosed '{' in conditioning environment")
            inner = text[i + 1 : close]
            if "{" in inner:
                raise ValueError("nested '{' is not allowed in conditioning environment")
            if not inner.strip():
                raise ValueError("empty '{}' disjunction is not allowed in conditioning environment")
            slot_tokens: list[str] = []
            for raw_item in inner.split(","):
                item = raw_item.strip()
                if not item:
                    raise ValueError("empty item in '{...}' disjunction")
                slot_tokens.extend(
                    _expand_context_item(
                        item,
                        phoneme_classes=phoneme_classes,
                        phoneme_class_mode=phoneme_class_mode,
                    )
                )
            slots.append(tuple(sorted(set(slot_tokens))))
            i = close + 1
        elif text[i] == "}":
            raise ValueError("unexpected '}' in conditioning environment")
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in "{}":
                j += 1
            item = text[i:j]
            expanded = _expand_context_item(
                item,
                phoneme_classes=phoneme_classes,
                phoneme_class_mode=phoneme_class_mode,
            )
            slots.append(tuple(sorted(set(expanded))))
            i = j
    return tuple(slots)


def parse_environment(
    raw_environment: str,
    *,
    phoneme_classes: Mapping[str, Sequence[str]] | None = None,
    phoneme_class_mode: str = "off",
) -> RuleEnvironment:
    """Parse a conditioning environment DSL string into a canonical ``RuleEnvironment``."""
    if not isinstance(raw_environment, str):
        raise ValueError("conditioning environment must be a string")
    raw_environment = normalize_stress_spacing_in_dsl(raw_environment)
    if "!" in raw_environment:
        raise ValueError(_NEGATION_ERROR)
    if ">" in raw_environment or "/" in raw_environment:
        raise ValueError("conditioning environment must not contain '>' or '/'")
    focus_positions = _find_focus_positions(
        raw_environment,
        phoneme_classes=phoneme_classes,
        phoneme_class_mode=phoneme_class_mode,
    )
    if len(focus_positions) != 1:
        raise ValueError("an explicit environment must contain exactly one '_'")
    focus_idx = focus_positions[0]
    raw_left = raw_environment[:focus_idx]
    raw_right = raw_environment[focus_idx + 1 :]
    left_text = raw_left.strip()
    right_text = raw_right.strip()
    word_initial = left_text.startswith("#")
    word_final = right_text.endswith("#")
    if word_initial:
        left_text = left_text[1:].strip()
    if word_final:
        right_text = right_text[:-1].strip()
    if "#" in left_text or "#" in right_text:
        raise ValueError("'#' is only valid at an outer word boundary")
    left_slots = (
        _parse_context_side(
            left_text,
            phoneme_classes=phoneme_classes,
            phoneme_class_mode=phoneme_class_mode,
        )
        if left_text
        else None
    )
    right_slots = (
        _parse_context_side(
            right_text,
            phoneme_classes=phoneme_classes,
            phoneme_class_mode=phoneme_class_mode,
        )
        if right_text
        else None
    )
    environment = RuleEnvironment(
        left=ContextExpression(slots=left_slots) if left_slots else None,
        right=ContextExpression(slots=right_slots) if right_slots else None,
        word_initial=word_initial,
        word_final=word_final,
    )
    if environment == RuleEnvironment():
        return RuleEnvironment()
    return environment


def parse_rule(
    source: str,
    *,
    rule_id: str | None = None,
    phoneme_classes: Mapping[str, Sequence[str]] | None = None,
    phoneme_class_mode: str = "off",
) -> ParsedSoundRule:
    """Parse ``target > replacement / environment`` into a literal AST."""
    source = normalize_stress_spacing_in_dsl(source)
    if "!" in source:
        raise ValueError(_NEGATION_ERROR)
    if source.count(">") != 1:
        raise ValueError("a sound rule must contain exactly one '>'")
    change, separator, raw_environment = source.partition("/")
    if separator and "/" in raw_environment:
        raise ValueError("a sound rule may contain at most one environment separator")
    raw_target, raw_replacement = change.split(">", 1)

    if separator:
        environment = parse_environment(
            raw_environment,
            phoneme_classes=phoneme_classes,
            phoneme_class_mode=phoneme_class_mode,
        )
    else:
        environment = RuleEnvironment()

    target_tokens = _tokens(raw_target)
    replacement_tokens = _tokens(raw_replacement, allow_empty=True)
    if target_tokens == replacement_tokens:
        raise NoOpRuleError(
            "a sound rule must change its target; represent identity "
            "reconstruction with an empty rule set"
        )

    normalized_source = source.strip()
    stable_id = rule_id or (
        f"rule-{hashlib.sha256(normalized_source.encode()).hexdigest()[:12]}"
    )
    return ParsedSoundRule(
        rule_id=stable_id,
        source=normalized_source,
        target=SegmentExpression(tokens=target_tokens),
        replacement=SegmentExpression(tokens=replacement_tokens),
        environment=environment,
    )
