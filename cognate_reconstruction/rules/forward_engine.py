"""Unified 10-operation ``ForwardRuleEngine`` across segmental and prosodic tiers.

Executes all 10 ``ForwardRuleOperation``s deterministically in parent-to-child
order with lossless ``FormAnalysis`` index remapping:
1. ``SUBSTITUTE`` (literal, positional braced ``{a, b} > {c, d}`` ``set_map``, ``[±feature]`` delta, ``$CLASS_ID``, ``{a, b}``)
2. ``DELETE`` (``WOULD_EMPTY_FORM`` non-empty stem guard)
3. ``EPENTHESIS`` (zero-width ``MatchLocation``, requires context/``#``/``@pos``)
4. ``COALESCE`` (2+ -> 1 fusion with ``fused:<u1>+<u2>`` remap)
5. ``SPLIT`` (1 -> 2+ diphthongization/affrication)
6. ``METATHESIS`` (indexed ``\\1``, ``\\2`` back-references)
7. ``COMPENSATORY_LENGTHENING`` (linked coda loss + nucleus lengthening)
8. ``VOWEL_HARMONY`` (non-local ``[tier=vowel]`` projection skipping consonants)
9. ``TONOGENESIS_CODA`` (coupled coda loss/change ``& TONE:=...``)
10. ``REGISTROGENESIS_ONSET`` (coupled onset devoicing ``& REGISTER:=...``)
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

from cognate_reconstruction.phonology.features import (
    BUILTIN_BIPA_NATURAL_CLASSES,
    PRIMARY_STRESS_MARK,
    SECONDARY_STRESS_MARK,
    apply_feature_delta,
    apply_stress_mark,
    has_stress_mark,
    is_tone_token,
    is_vowel_segment,
    parse_bipa_segment,
    parse_feature_spec,
    segment_matches_builtin_class,
    segment_matches_features,
    strip_stress_from_segment,
    strip_stress_marks,
)
from cognate_reconstruction.phonology.prosody import (
    DEFAULT_SYLLABLE_GRAMMAR,
    SyllableGrammar,
    _syllabify_domain,
    analyze_prosodic_word,
)
from cognate_reconstruction.rules.engine import remap_form_analysis_for_rule
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.evidence import FormAnalysis
from cognate_reconstruction.schemas.forward import (
    ForwardDerivationTrace,
    ForwardFormStep,
    ForwardReplacementAtom,
    ForwardRuleOperation,
    ForwardTokenMatcher,
    ParsedForwardRule,
    ProsodicTier,
    SyllablePositionAnchor,
)
from cognate_reconstruction.schemas.prosody import ProsodicWordStructure
from cognate_reconstruction.schemas.rules import (
    ApplicationStatus,
    FormRuleResult,
    MatchLocation,
)

_GAP_TOKENS = frozenset({"Ø", "∅", "0", "NONE", "null"})
_FORBIDDEN_REPLACEMENT_LITERAL_CHARS = frozenset({"{", "}", ",", "$"})
_TIER_DIRECTIVE_RE = re.compile(r"\[\s*tier\s*=\s*([a-zA-Z_]+)\s*\]")
_COUPLED_TONE_RE = re.compile(r"&\s*TONE\s*:=\s*(\S+)", re.IGNORECASE)
_COUPLED_REG_RE = re.compile(r"&\s*REGISTER\s*:=\s*([HLhl])", re.IGNORECASE)
_OP_PREFIX_RE = re.compile(
    r"^\s*(SUBSTITUTE|DELETE|EPENTHESIS|COALESCE|SPLIT|METATHESIS|"
    r"COMPENSATORY_LENGTHENING|VOWEL_HARMONY|TONOGENESIS_CODA|REGISTROGENESIS_ONSET)\s*:\s*(.+)$",
    re.IGNORECASE,
)
_PROSODIC_PREFIX_RE = re.compile(
    r"^@([a-zA-Z_]+(?::[a-zA-Z_]+)?)(?:\[([^\]]+)\])?:(.+)$"
)
_PROSODIC_STANDALONE_RE = re.compile(
    r"^@([a-zA-Z_]+(?::[a-zA-Z_]+)?)(?:\[([^\]]+)\])?$"
)
_CLASS_WITH_FEATS_RE = re.compile(r"^\$([A-Za-z_][A-Za-z0-9_]*)\[([^\]]+)\]$")
_CLASS_ONLY_RE = re.compile(r"^\$([A-Za-z_][A-Za-z0-9_]*)$")
_FEAT_ONLY_RE = re.compile(r"^\[([^\]]+)\]$")
_BACKREF_DELTA_RE = re.compile(r"^\\([1-9][0-9]*)\[([^\]]+)\]$")
_BACKREF_RE = re.compile(r"^\\([1-9][0-9]*)$")

_VALID_PROSODIC_ANCHORS: frozenset[str] = frozenset(
    {
        "any",
        "onset",
        "medial",
        "nucleus",
        "coda",
        "stressed",
        "unstressed",
        "checked_stop_coda",
        "sonorant_coda",
        "open",
    }
)

_VALID_STRESS_POLICIES: frozenset[str] = frozenset(
    {
        "initial",
        "penultimate",
        "final",
        "weight_sensitive",
        "none",
    }
)
_STRESS_DSL_RE = re.compile(r"^\s*STRESS\s*>", re.IGNORECASE)
_SYLLABLE_GRAMMAR_DSL_RE = re.compile(r"^\s*SYLLABLE_GRAMMAR\s*>", re.IGNORECASE)

_GrammarOverrideValue = bool | int | tuple[str, ...]
_GrammarOverrides = tuple[tuple[str, _GrammarOverrideValue], ...]

_BOOL_TRUE_TOKENS: frozenset[str] = frozenset({"true", "t", "yes", "y", "1", "+"})
_BOOL_FALSE_TOKENS: frozenset[str] = frozenset({"false", "f", "no", "n", "0", "-"})
_SYLLABLE_GRAMMAR_INT_KEYS: frozenset[str] = frozenset({"max_onset", "max_coda"})
_SYLLABLE_GRAMMAR_BOOL_KEYS: frozenset[str] = frozenset(
    {
        "allow_medial_glide",
        "medial_glide_only",
        "allow_s_appendix",
        "sonority_sequencing",
        "allow_initial_geminates",
        "allow_medial_liquid",
    }
)
_SYLLABLE_GRAMMAR_KEY_ALIASES: Mapping[str, str] = {
    "medial_glide": "allow_medial_glide",
    "medial_liquid": "allow_medial_liquid",
    "s_appendix": "allow_s_appendix",
    "ssp": "sonority_sequencing",
}


def is_stress_shift_dsl(dsl: str) -> bool:
    """Return True iff ``dsl`` is a syllable-tier ``STRESS > ...`` shift rule."""
    return bool(_STRESS_DSL_RE.match(dsl))


def is_stress_shift_rule(rule: ParsedForwardRule) -> bool:
    """Return True iff ``rule`` is a parsed syllable-tier ``STRESS > ...`` shift rule."""
    return (
        rule.tier == ProsodicTier.SYLLABLE
        and rule.operation == ForwardRuleOperation.SUBSTITUTE
        and len(rule.targets) == 1
        and rule.targets[0].kind == "literal"
        and rule.targets[0].literals == ("STRESS",)
        and len(rule.replacements) == 1
        and rule.replacements[0].kind == "literal"
        and rule.replacements[0].literal in _VALID_STRESS_POLICIES
    )


def is_syllable_grammar_dsl(dsl: str) -> bool:
    """Return True iff ``dsl`` is a syllable-tier ``SYLLABLE_GRAMMAR > ...`` directive."""
    return bool(_SYLLABLE_GRAMMAR_DSL_RE.match(dsl))


def is_syllable_grammar_rule(rule: ParsedForwardRule) -> bool:
    """Return True iff ``rule`` is a parsed syllable-tier ``SYLLABLE_GRAMMAR > ...`` directive."""
    return (
        rule.tier == ProsodicTier.SYLLABLE
        and rule.operation == ForwardRuleOperation.SUBSTITUTE
        and len(rule.targets) == 1
        and rule.targets[0].kind == "literal"
        and rule.targets[0].literals == ("SYLLABLE_GRAMMAR",)
    )


def _parse_syllable_grammar_overrides(raw: str) -> _GrammarOverrides:
    """Parse comma- or space-separated ``key=value`` syllable grammar parameter overrides."""
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Empty syllable grammar parameter specification")
    parts = [p for p in re.split(r"[\s,]+", cleaned) if p]
    if not parts:
        raise ValueError("Empty syllable grammar parameter specification")
    if len(parts) == 1 and parts[0].lower() in {"default", "reset"}:
        return (
            ("allow_initial_geminates", DEFAULT_SYLLABLE_GRAMMAR.allow_initial_geminates),
            ("allow_medial_glide", DEFAULT_SYLLABLE_GRAMMAR.allow_medial_glide),
            ("allow_medial_liquid", DEFAULT_SYLLABLE_GRAMMAR.allow_medial_liquid),
            ("allow_s_appendix", DEFAULT_SYLLABLE_GRAMMAR.allow_s_appendix),
            ("licensed_onset_classes", DEFAULT_SYLLABLE_GRAMMAR.licensed_onset_classes),
            ("max_coda", DEFAULT_SYLLABLE_GRAMMAR.max_coda),
            ("max_onset", DEFAULT_SYLLABLE_GRAMMAR.max_onset),
            ("medial_glide_only", DEFAULT_SYLLABLE_GRAMMAR.medial_glide_only),
            ("sonority_sequencing", DEFAULT_SYLLABLE_GRAMMAR.sonority_sequencing),
        )

    parsed: dict[str, _GrammarOverrideValue] = {}
    for part in parts:
        if "=" not in part:
            raise ValueError(
                f"Expected 'key=value' in syllable grammar parameters, got {part!r} in {raw!r}"
            )
        raw_key, raw_val = part.split("=", 1)
        key_clean = raw_key.strip().lower()
        key = _SYLLABLE_GRAMMAR_KEY_ALIASES.get(key_clean, key_clean)
        val_clean = raw_val.strip()
        if not val_clean:
            raise ValueError(f"Empty value for syllable grammar parameter {raw_key!r} in {raw!r}")

        parsed_val: _GrammarOverrideValue
        if key in _SYLLABLE_GRAMMAR_INT_KEYS:
            try:
                int_val = int(val_clean)
            except ValueError as err:
                raise ValueError(
                    f"Syllable grammar parameter {key!r} must be a non-negative integer, got {val_clean!r}"
                ) from err
            if int_val < 0:
                raise ValueError(
                    f"Syllable grammar parameter {key!r} must be >= 0, got {int_val}"
                )
            parsed_val = int_val
        elif key in _SYLLABLE_GRAMMAR_BOOL_KEYS:
            low = val_clean.lower()
            if low in _BOOL_TRUE_TOKENS:
                parsed_val = True
            elif low in _BOOL_FALSE_TOKENS:
                parsed_val = False
            else:
                raise ValueError(
                    f"Syllable grammar parameter {key!r} must be boolean (true/false/+/−/1/0), got {val_clean!r}"
                )
        elif key == "licensed_onset_classes":
            low = val_clean.lower()
            if low in {"none", "empty", "()"}:
                parsed_val = ()
            else:
                parsed_val = tuple(
                    tok.strip()
                    for tok in re.split(r"[+|]+", val_clean)
                    if tok.strip()
                )
        else:
            supported = sorted(
                (*_SYLLABLE_GRAMMAR_INT_KEYS, *_SYLLABLE_GRAMMAR_BOOL_KEYS, "licensed_onset_classes")
            )
            raise ValueError(
                f"Unsupported syllable grammar parameter {raw_key!r} in {raw!r}; "
                f"expected one of {supported}"
            )

        if key in parsed and parsed[key] != parsed_val:
            raise ValueError(
                f"Conflicting values for syllable grammar parameter {key!r}: "
                f"{parsed[key]!r} vs {parsed_val!r}"
            )
        parsed[key] = parsed_val

    return tuple(sorted(parsed.items()))


def _merge_syllable_grammar_overrides(
    existing: _GrammarOverrides,
    extra: _GrammarOverrides,
    context: str,
) -> _GrammarOverrides:
    if not extra:
        return existing
    if not existing:
        return extra
    merged: dict[str, _GrammarOverrideValue] = dict(existing)
    for k, v in extra:
        if k in merged and merged[k] != v:
            raise ValueError(
                f"Conflicting syllable grammar override for {k!r} ({merged[k]!r} vs {v!r}) in {context!r}"
            )
        merged[k] = v
    return tuple(sorted(merged.items()))


def _split_bracket_items(raw: str) -> list[str]:
    """Split comma/whitespace-separated bracket specs while keeping nested ``[...]`` intact."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in raw.strip():
        if ch == "[":
            depth += 1
            buf.append(ch)
        elif ch == "]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif (ch.isspace() or ch == ",") and depth == 0:
            if buf:
                parts.append("".join(buf))
                buf.clear()
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf))
    return parts


def _normalize_prosodic_anchor(raw: str) -> SyllablePositionAnchor:
    cleaned = raw.strip().lower()
    if cleaned.startswith("syllable_type:"):
        cleaned = cleaned.split(":", 1)[1].strip()
    if cleaned not in _VALID_PROSODIC_ANCHORS:
        raise ValueError(
            f"Unsupported prosodic anchor '@{raw}'; expected one of {sorted(_VALID_PROSODIC_ANCHORS)}"
        )
    return cleaned  # type: ignore[return-value]


def _tokenize_clause(text: str) -> list[str]:
    """Split a DSL clause into tokens while keeping ``{...}`` and ``[...]`` intact."""
    tokens: list[str] = []
    buf: list[str] = []
    brace_depth = 0
    bracket_depth = 0
    for ch in text.strip():
        if ch == "{":
            brace_depth += 1
            buf.append(ch)
        elif ch == "}":
            if brace_depth == 0:
                raise ValueError(
                    f"Unbalanced braces or brackets in forward rule clause: {text!r}"
                )
            brace_depth -= 1
            buf.append(ch)
        elif ch == "[":
            bracket_depth += 1
            buf.append(ch)
        elif ch == "]":
            if bracket_depth == 0:
                raise ValueError(
                    f"Unbalanced braces or brackets in forward rule clause: {text!r}"
                )
            bracket_depth -= 1
            buf.append(ch)
        elif ch.isspace() and brace_depth == 0 and bracket_depth == 0:
            if buf:
                tokens.append("".join(buf))
                buf.clear()
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))
    if brace_depth != 0 or bracket_depth != 0:
        raise ValueError(f"Unbalanced braces or brackets in forward rule clause: {text!r}")
    return tokens


def _parse_feature_list(raw: str) -> tuple[str, ...]:
    parts = [p for p in re.split(r"[\s,]+", raw.strip()) if p]
    if not parts:
        raise ValueError(f"Empty feature specification '[{raw}]'")
    validated: list[str] = []
    for part in parts:
        fname, fval = parse_feature_spec(part)
        validated.append(f"{fval}{fname}")
    return tuple(validated)


def _parse_bracket_specs(
    raw: str,
) -> tuple[tuple[str, ...], SyllablePositionAnchor | None, _GrammarOverrides]:
    """Parse ``[+feat, -feat, @stressed]`` or ``[@coda[max_onset=1]]``."""
    parts = _split_bracket_items(raw)
    if not parts:
        raise ValueError(f"Empty feature/prosodic specification '[{raw}]'")
    validated_feats: list[str] = []
    prosodic: SyllablePositionAnchor | None = None
    grammar_overrides: _GrammarOverrides = ()
    for part in parts:
        if part.startswith("@"):
            m_sa = _PROSODIC_STANDALONE_RE.match(part)
            if m_sa:
                anchor = _normalize_prosodic_anchor(m_sa.group(1))
                if m_sa.group(2) is not None:
                    grammar_overrides = _merge_syllable_grammar_overrides(
                        grammar_overrides,
                        _parse_syllable_grammar_overrides(m_sa.group(2)),
                        raw,
                    )
            else:
                anchor = _normalize_prosodic_anchor(part[1:])
            if prosodic is not None and prosodic != anchor:
                raise ValueError(
                    f"Conflicting prosodic anchors '@{prosodic}' and '@{anchor}' in '[{raw}]'"
                )
            prosodic = anchor
        else:
            fname, fval = parse_feature_spec(part)
            validated_feats.append(f"{fval}{fname}")
    return tuple(validated_feats), prosodic, grammar_overrides


def _merge_prosodic_slots(
    prefix_slot: SyllablePositionAnchor,
    bracket_slot: SyllablePositionAnchor | None,
    raw_tok: str,
) -> SyllablePositionAnchor:
    if bracket_slot is None or bracket_slot == "any":
        return prefix_slot
    if prefix_slot != "any" and prefix_slot != bracket_slot:
        raise ValueError(
            f"Conflicting prosodic anchors '@{prefix_slot}' and '@{bracket_slot}' on {raw_tok!r}"
        )
    return bracket_slot


def _parse_braced_items(
    raw_tok: str,
    tok: str,
    *,
    allow_duplicates: bool,
    role: str,
) -> tuple[str, ...]:
    """Parse ``{a, b, c}`` preserving exact positional order."""
    inner = tok[1:-1]
    if not inner.strip():
        raise ValueError(f"Empty braced {role} {raw_tok!r} in forward rule")
    items: list[str] = []
    for raw_item in inner.split(","):
        item = unicodedata.normalize("NFC", raw_item.strip())
        if not item:
            raise ValueError(
                f"Malformed braced {role} {raw_tok!r} with empty element in forward rule"
            )
        if any(ch in _FORBIDDEN_REPLACEMENT_LITERAL_CHARS for ch in item):
            raise ValueError(
                f"Unparsed DSL syntax character in item {item!r} inside braced {role} {raw_tok!r}"
            )
        if item in _GAP_TOKENS:
            raise ValueError(
                f"Gap token {item!r} is not allowed inside braced {role} {raw_tok!r}"
            )
        items.append(item)
    if not allow_duplicates:
        seen: set[str] = set()
        dups: list[str] = []
        for item in items:
            if item in seen:
                dups.append(item)
            else:
                seen.add(item)
        if dups:
            raise ValueError(
                f"Duplicate item(s) {dups!r} in braced {role} {raw_tok!r} in forward rule"
            )
    return tuple(items)


def _parse_token_matcher_with_grammar(
    raw_tok: str,
    *,
    phoneme_classes: Mapping[str, Sequence[str]] | None = None,
) -> tuple[ForwardTokenMatcher, _GrammarOverrides]:
    tok = unicodedata.normalize("NFC", raw_tok.strip())
    if not tok:
        raise ValueError("Empty token matcher in forward rule")
    prosodic_slot: SyllablePositionAnchor = "any"
    grammar_overrides: _GrammarOverrides = ()
    m_pref = _PROSODIC_PREFIX_RE.match(tok)
    if m_pref:
        prosodic_slot = _normalize_prosodic_anchor(m_pref.group(1))
        if m_pref.group(2) is not None:
            grammar_overrides = _merge_syllable_grammar_overrides(
                grammar_overrides,
                _parse_syllable_grammar_overrides(m_pref.group(2)),
                raw_tok,
            )
        tok = m_pref.group(3).strip()

    # Extract optional trailing `[+feat, @stressed]` modifier on any atom.
    bracket_feats: tuple[str, ...] = ()
    bracket_slot: SyllablePositionAnchor | None = None
    if tok.endswith("]") and "[" in tok:
        lb = tok.index("[")
        stem = tok[:lb].strip()
        inner = tok[lb + 1 : -1]
        bracket_feats, bracket_slot, bracket_grammar = _parse_bracket_specs(inner)
        grammar_overrides = _merge_syllable_grammar_overrides(
            grammar_overrides, bracket_grammar, raw_tok
        )
        prosodic_slot = _merge_prosodic_slots(prosodic_slot, bracket_slot, raw_tok)
        if not stem:
            return (
                ForwardTokenMatcher(
                    kind="feature_predicate",
                    feature_predicates=bracket_feats,
                    prosodic_slot=prosodic_slot,
                ),
                grammar_overrides,
            )
        tok = stem

    if tok in _GAP_TOKENS:
        return (
            ForwardTokenMatcher(kind="zero", prosodic_slot=prosodic_slot),
            grammar_overrides,
        )
    if tok == "V":
        return (
            ForwardTokenMatcher(
                kind="any_vowel",
                class_id="VOWEL",
                feature_predicates=bracket_feats,
                prosodic_slot=prosodic_slot,
            ),
            grammar_overrides,
        )
    if tok == f"{PRIMARY_STRESS_MARK}V":
        return (
            ForwardTokenMatcher(
                kind="any_vowel",
                class_id="VOWEL",
                feature_predicates=bracket_feats,
                prosodic_slot=_merge_prosodic_slots(prosodic_slot, "stressed", raw_tok),
            ),
            grammar_overrides,
        )
    if tok == "C":
        return (
            ForwardTokenMatcher(
                kind="any_consonant",
                class_id="CONSONANT",
                feature_predicates=bracket_feats,
                prosodic_slot=prosodic_slot,
            ),
            grammar_overrides,
        )

    # Disjunction {a, b, c} (no duplicate LHS items allowed; preserves exact positional order)
    if tok.startswith("{") and tok.endswith("}"):
        members = _parse_braced_items(
            raw_tok, tok, allow_duplicates=False, role="disjunction"
        )
        return (
            ForwardTokenMatcher(
                kind="disjunction",
                literals=members,
                feature_predicates=bracket_feats,
                prosodic_slot=prosodic_slot,
            ),
            grammar_overrides,
        )

    # $CLASS (with or without parsed bracket features/prosodic slot)
    m_c = _CLASS_ONLY_RE.match(tok)
    if m_c:
        cid = m_c.group(1)
        if cid not in BUILTIN_BIPA_NATURAL_CLASSES and cid != "TONE" and not (
            phoneme_classes and cid in phoneme_classes
        ):
            raise ValueError(f"Unknown phoneme class '${cid}' in forward rule")
        return (
            ForwardTokenMatcher(
                kind="class",
                class_id=cid,
                feature_predicates=bracket_feats,
                prosodic_slot=prosodic_slot,
            ),
            grammar_overrides,
        )

    return (
        ForwardTokenMatcher(
            kind="literal",
            literals=(tok,),
            feature_predicates=bracket_feats,
            prosodic_slot=prosodic_slot,
        ),
        grammar_overrides,
    )


def _parse_token_matcher(
    raw_tok: str,
    *,
    phoneme_classes: Mapping[str, Sequence[str]] | None = None,
) -> ForwardTokenMatcher:
    matcher, _ = _parse_token_matcher_with_grammar(
        raw_tok, phoneme_classes=phoneme_classes
    )
    return matcher


def _parse_replacement_atom(
    raw_tok: str,
    *,
    lhs_matcher: ForwardTokenMatcher | None = None,
) -> ForwardReplacementAtom:
    tok = unicodedata.normalize("NFC", raw_tok.strip())
    if not tok:
        raise ValueError("Empty replacement atom in forward rule")
    if tok in _GAP_TOKENS:
        return ForwardReplacementAtom(kind="zero")
    m_bd = _BACKREF_DELTA_RE.match(tok)
    if m_bd:
        return ForwardReplacementAtom(
            kind="backref_delta",
            backref_index=int(m_bd.group(1)),
            feature_deltas=_parse_feature_list(m_bd.group(2)),
        )
    m_b = _BACKREF_RE.match(tok)
    if m_b:
        return ForwardReplacementAtom(
            kind="backref",
            backref_index=int(m_b.group(1)),
        )
    m_f = _FEAT_ONLY_RE.match(tok)
    if m_f:
        return ForwardReplacementAtom(
            kind="feature_delta",
            feature_deltas=_parse_feature_list(m_f.group(1)),
        )
    if tok.startswith("{") and tok.endswith("}"):
        rhs_items = _parse_braced_items(
            raw_tok, tok, allow_duplicates=True, role="replacement"
        )
        if lhs_matcher is None or lhs_matcher.kind != "disjunction":
            raise ValueError(
                f"Braced replacement {raw_tok!r} requires a paired explicit braced LHS target list "
                f"of equal length ({len(rhs_items)})"
            )
        if len(lhs_matcher.literals) != len(rhs_items):
            raise ValueError(
                f"Braced set_map length mismatch: LHS has {len(lhs_matcher.literals)} item(s) "
                f"{list(lhs_matcher.literals)!r}, RHS {raw_tok!r} has {len(rhs_items)} item(s) "
                f"{list(rhs_items)!r}"
            )
        return ForwardReplacementAtom(
            kind="set_map",
            set_map=tuple(zip(lhs_matcher.literals, rhs_items, strict=True)),
        )
    bad_chars = sorted(ch for ch in _FORBIDDEN_REPLACEMENT_LITERAL_CHARS if ch in tok)
    if bad_chars:
        raise ValueError(
            f"Unparsed DSL syntax character(s) {bad_chars!r} in replacement literal {raw_tok!r}"
        )
    return ForwardReplacementAtom(kind="literal", literal=tok)


def _parse_environment_clause(
    env_text: str,
    *,
    phoneme_classes: Mapping[str, Sequence[str]] | None = None,
) -> tuple[
    tuple[ForwardTokenMatcher, ...],
    tuple[ForwardTokenMatcher, ...],
    bool,
    bool,
    SyllablePositionAnchor,
    Literal["left", "right", "either"],
    ProsodicTier | None,
    _GrammarOverrides,
]:
    cleaned = env_text.strip()
    tier_override: ProsodicTier | None = None
    m_tier = _TIER_DIRECTIVE_RE.search(cleaned)
    if m_tier:
        raw_tier = m_tier.group(1).strip().lower()
        try:
            tier_override = ProsodicTier(raw_tier)
        except ValueError as err:
            raise ValueError(f"Unsupported tier directive '[tier={raw_tier}]'") from err
        cleaned = _TIER_DIRECTIVE_RE.sub("", cleaned).strip()

    if not cleaned or cleaned == "_":
        return (), (), False, False, "any", "either", tier_override, ()

    # Standalone prosodic anchor environment without explicit `_`, e.g. `/ @stressed` or `/ @coda[max_onset=1]`.
    m_sa = _PROSODIC_STANDALONE_RE.match(cleaned)
    if m_sa:
        anchor = _normalize_prosodic_anchor(m_sa.group(1))
        gram_ov: _GrammarOverrides = (
            _parse_syllable_grammar_overrides(m_sa.group(2))
            if m_sa.group(2) is not None
            else ()
        )
        return (), (), False, False, anchor, "either", tier_override, gram_ov

    # Normalize compact `#_` or `_#` or `V_V` into space-separated `_`.
    if "_" not in cleaned:
        raise ValueError(f"Rule environment must contain focus marker '_', got {env_text!r}")

    # Find focus '_' outside $CLASS_ID or @syllable_type:checked_stop_coda or [feature_name]
    focus_positions: list[int] = []
    in_bracket = 0
    for idx, ch in enumerate(cleaned):
        if ch == "[":
            in_bracket += 1
        elif ch == "]":
            in_bracket = max(0, in_bracket - 1)
        elif ch == "_" and in_bracket == 0:
            prev_ch = cleaned[idx - 1] if idx > 0 else " "
            next_ch = cleaned[idx + 1] if idx + 1 < len(cleaned) else " "
            # Part of an identifier ($VOICED_OBSTRUENT or @checked_stop_coda) iff surrounded by alnum/colon.
            if (prev_ch.isalnum() or prev_ch == ":") and (next_ch.isalnum() or next_ch == ":"):
                # Allow V_V shorthand!
                if not (prev_ch in {"V", "C"} and next_ch in {"V", "C"} and (idx < 2 or cleaned[idx - 2].isspace())):
                    continue
            focus_positions.append(idx)

    if len(focus_positions) != 1:
        raise ValueError(
            f"Rule environment must contain exactly one focus '_', got {env_text!r}"
        )
    fpos = focus_positions[0]
    left_raw = cleaned[:fpos].strip()
    right_raw = cleaned[fpos + 1 :].strip()

    left_toks = _tokenize_clause(left_raw) if left_raw else []
    right_toks = _tokenize_clause(right_raw) if right_raw else []

    # Separate `#` word-edge markers and standalone `@prosodic[...]` anchors.
    word_initial = False
    word_final = False
    prosodic_anchor: SyllablePositionAnchor = "any"
    prosodic_side: Literal["left", "right", "either"] = "either"
    grammar_overrides: _GrammarOverrides = ()

    left_matchers: list[ForwardTokenMatcher] = []
    for i, tok in enumerate(left_toks):
        if tok == "#":
            if i != 0:
                raise ValueError(f"'#' on left side must be outermost in {env_text!r}")
            word_initial = True
        else:
            m_tok_sa = _PROSODIC_STANDALONE_RE.match(tok)
            if m_tok_sa:
                prosodic_anchor = _normalize_prosodic_anchor(m_tok_sa.group(1))
                prosodic_side = "left"
                if m_tok_sa.group(2) is not None:
                    grammar_overrides = _merge_syllable_grammar_overrides(
                        grammar_overrides,
                        _parse_syllable_grammar_overrides(m_tok_sa.group(2)),
                        env_text,
                    )
            else:
                matcher, tok_gram = _parse_token_matcher_with_grammar(
                    tok, phoneme_classes=phoneme_classes
                )
                left_matchers.append(matcher)
                grammar_overrides = _merge_syllable_grammar_overrides(
                    grammar_overrides, tok_gram, env_text
                )

    right_matchers: list[ForwardTokenMatcher] = []
    for i, tok in enumerate(right_toks):
        if tok == "#":
            if i != len(right_toks) - 1:
                raise ValueError(f"'#' on right side must be outermost in {env_text!r}")
            word_final = True
        else:
            m_tok_sa = _PROSODIC_STANDALONE_RE.match(tok)
            if m_tok_sa:
                prosodic_anchor = _normalize_prosodic_anchor(m_tok_sa.group(1))
                prosodic_side = "either" if prosodic_side == "left" else "right"
                if m_tok_sa.group(2) is not None:
                    grammar_overrides = _merge_syllable_grammar_overrides(
                        grammar_overrides,
                        _parse_syllable_grammar_overrides(m_tok_sa.group(2)),
                        env_text,
                    )
            else:
                matcher, tok_gram = _parse_token_matcher_with_grammar(
                    tok, phoneme_classes=phoneme_classes
                )
                right_matchers.append(matcher)
                grammar_overrides = _merge_syllable_grammar_overrides(
                    grammar_overrides, tok_gram, env_text
                )

    return (
        tuple(left_matchers),
        tuple(right_matchers),
        word_initial,
        word_final,
        prosodic_anchor,
        prosodic_side,
        tier_override,
        grammar_overrides,
    )


def _infer_operation(
    targets: tuple[ForwardTokenMatcher, ...],
    replacements: tuple[ForwardReplacementAtom, ...],
    tier: ProsodicTier,
    coupled_tone: str | None,
    coupled_register: str | None,
) -> ForwardRuleOperation:
    if coupled_tone is not None:
        return ForwardRuleOperation.TONOGENESIS_CODA
    if coupled_register is not None:
        return ForwardRuleOperation.REGISTROGENESIS_ONSET
    if tier == ProsodicTier.VOWEL:
        return ForwardRuleOperation.VOWEL_HARMONY
    if len(targets) == 1 and targets[0].kind == "zero":
        return ForwardRuleOperation.EPENTHESIS
    non_zero_reps = [r for r in replacements if r.kind != "zero"]
    if not non_zero_reps:
        return ForwardRuleOperation.DELETE
    if len(targets) >= 2 and any(r.kind == "backref_delta" for r in replacements) and any(
        r.kind == "zero" for r in replacements
    ):
        return ForwardRuleOperation.COMPENSATORY_LENGTHENING
    if len(targets) >= 2 and len(non_zero_reps) >= 2 and all(
        r.kind in {"backref", "backref_delta"} for r in non_zero_reps
    ):
        return ForwardRuleOperation.METATHESIS
    if len(targets) >= 2 and len(non_zero_reps) == 1:
        return ForwardRuleOperation.COALESCE
    if len(targets) == 1 and len(non_zero_reps) >= 2:
        return ForwardRuleOperation.SPLIT
    return ForwardRuleOperation.SUBSTITUTE


def parse_forward_rule(
    dsl: str,
    *,
    operation: ForwardRuleOperation | str | None = None,
    rule_id: str = "r1",
    tier: ProsodicTier | str = ProsodicTier.SEGMENTAL,
    phoneme_classes: Mapping[str, Sequence[str]] | None = None,
    respect_compound_boundary: bool = True,
    notes: str = "",
) -> ParsedForwardRule:
    """Parse any of the 10 forward sound-change DSL syntaxes into ``ParsedForwardRule``."""
    raw = unicodedata.normalize("NFC", dsl.strip())
    prefix_op: ForwardRuleOperation | None = None
    body = raw
    m_op_prefix = _OP_PREFIX_RE.match(raw)
    if m_op_prefix:
        prefix_op = ForwardRuleOperation(m_op_prefix.group(1).strip().lower())
        body = m_op_prefix.group(2).strip()

    if ">" not in body:
        raise ValueError(f"Forward rule DSL must contain '>': {dsl!r}")

    lhs_raw, rhs_and_env = body.split(">", 1)
    lhs_raw = lhs_raw.strip()
    if not lhs_raw:
        raise ValueError(f"Forward rule DSL has empty target before '>': {dsl!r}")

    # Diachronic syllable-tier stress assignment / shift rules (`STRESS > initial|penultimate|final|weight_sensitive|none`)
    if lhs_raw.upper() == "STRESS":
        if "/" in rhs_and_env:
            rhs_stress_raw, env_stress_raw = rhs_and_env.split("/", 1)
        else:
            rhs_stress_raw, env_stress_raw = rhs_and_env, "_"
        policy = _TIER_DIRECTIVE_RE.sub("", rhs_stress_raw).strip().lower()
        env_stress_clean = _TIER_DIRECTIVE_RE.sub("", env_stress_raw).strip()
        if policy not in _VALID_STRESS_POLICIES:
            raise ValueError(
                f"Unsupported STRESS shift policy {policy!r} in {dsl!r}; "
                f"expected one of {sorted(_VALID_STRESS_POLICIES)}"
            )
        if env_stress_clean not in ("", "_"):
            raise ValueError(
                f"STRESS shift rule {dsl!r} does not accept segmental environment {env_stress_clean!r}"
            )
        if prefix_op is not None and prefix_op != ForwardRuleOperation.SUBSTITUTE:
            raise ValueError(
                f"STRESS shift rule {dsl!r} must use operation='substitute' on ProsodicTier.SYLLABLE, "
                f"got prefix '{prefix_op.value.upper()}:'"
            )
        if operation is not None:
            requested_op = (
                operation
                if isinstance(operation, ForwardRuleOperation)
                else ForwardRuleOperation(str(operation).lower())
            )
            if requested_op != ForwardRuleOperation.SUBSTITUTE:
                raise ValueError(
                    f"STRESS shift rule {dsl!r} must use operation='substitute' on ProsodicTier.SYLLABLE, "
                    f"got {requested_op.value!r}"
                )
        return ParsedForwardRule(
            rule_id=rule_id,
            operation=ForwardRuleOperation.SUBSTITUTE,
            dsl=raw,
            tier=ProsodicTier.SYLLABLE,
            targets=(ForwardTokenMatcher(kind="literal", literals=("STRESS",)),),
            replacements=(ForwardReplacementAtom(kind="literal", literal=policy),),
            left_context=(),
            right_context=(),
            word_initial=False,
            word_final=False,
            environment_prosodic_anchor="any",
            environment_prosodic_side="either",
            coupled_tone_value=None,
            coupled_register_value=None,
            respect_compound_boundary=respect_compound_boundary,
            notes=notes,
        )

    # Diachronic syllable-tier grammar directive (`SYLLABLE_GRAMMAR > max_onset=1, max_coda=1, ...`)
    if lhs_raw.upper() == "SYLLABLE_GRAMMAR":
        if "/" in rhs_and_env:
            rhs_gram_raw, env_gram_raw = rhs_and_env.split("/", 1)
        else:
            rhs_gram_raw, env_gram_raw = rhs_and_env, "_"
        gram_spec = _TIER_DIRECTIVE_RE.sub("", rhs_gram_raw).strip()
        env_gram_clean = _TIER_DIRECTIVE_RE.sub("", env_gram_raw).strip()
        if env_gram_clean not in ("", "_"):
            raise ValueError(
                f"SYLLABLE_GRAMMAR directive {dsl!r} does not accept segmental environment {env_gram_clean!r}"
            )
        if prefix_op is not None and prefix_op != ForwardRuleOperation.SUBSTITUTE:
            raise ValueError(
                f"SYLLABLE_GRAMMAR directive {dsl!r} must use operation='substitute' on ProsodicTier.SYLLABLE, "
                f"got prefix '{prefix_op.value.upper()}:'"
            )
        if operation is not None:
            requested_op = (
                operation
                if isinstance(operation, ForwardRuleOperation)
                else ForwardRuleOperation(str(operation).lower())
            )
            if requested_op != ForwardRuleOperation.SUBSTITUTE:
                raise ValueError(
                    f"SYLLABLE_GRAMMAR directive {dsl!r} must use operation='substitute' on ProsodicTier.SYLLABLE, "
                    f"got {requested_op.value!r}"
                )
        gram_overrides = _parse_syllable_grammar_overrides(gram_spec)
        summary_parts: list[str] = []
        for k, v in gram_overrides:
            if isinstance(v, bool):
                summary_parts.append(f"{k}={'true' if v else 'false'}")
            elif isinstance(v, tuple):
                summary_parts.append(f"{k}={'+'.join(v) if v else 'none'}")
            else:
                summary_parts.append(f"{k}={v}")
        canonical_spec = ",".join(summary_parts) if summary_parts else "default"
        return ParsedForwardRule(
            rule_id=rule_id,
            operation=ForwardRuleOperation.SUBSTITUTE,
            dsl=raw,
            tier=ProsodicTier.SYLLABLE,
            targets=(ForwardTokenMatcher(kind="literal", literals=("SYLLABLE_GRAMMAR",)),),
            replacements=(ForwardReplacementAtom(kind="literal", literal=canonical_spec),),
            left_context=(),
            right_context=(),
            word_initial=False,
            word_final=False,
            environment_prosodic_anchor="any",
            environment_prosodic_side="either",
            coupled_tone_value=None,
            coupled_register_value=None,
            syllable_grammar_overrides=gram_overrides,
            respect_compound_boundary=respect_compound_boundary,
            notes=notes,
        )

    # Extract coupled prosodic directives (`& TONE:=⁴`, `& REGISTER:=L`) anywhere on RHS/env.
    coupled_tone: str | None = None
    coupled_register: str | None = None
    m_tone = _COUPLED_TONE_RE.search(rhs_and_env)
    if m_tone:
        coupled_tone = unicodedata.normalize("NFC", m_tone.group(1).strip())
        rhs_and_env = _COUPLED_TONE_RE.sub("", rhs_and_env).strip()
    m_reg = _COUPLED_REG_RE.search(rhs_and_env)
    if m_reg:
        coupled_register = m_reg.group(1).strip().upper()
        rhs_and_env = _COUPLED_REG_RE.sub("", rhs_and_env).strip()

    if "/" in rhs_and_env:
        rhs_raw, env_raw = rhs_and_env.split("/", 1)
    else:
        rhs_raw, env_raw = rhs_and_env, "_"
    rhs_raw = rhs_raw.strip()
    env_raw = env_raw.strip()
    if not rhs_raw:
        raise ValueError(f"Forward rule DSL has empty replacement after '>': {dsl!r}")

    lhs_tokens = _tokenize_clause(lhs_raw)
    rhs_tokens = _tokenize_clause(rhs_raw)
    parsed_targets: list[ForwardTokenMatcher] = []
    rule_grammar_overrides: _GrammarOverrides = ()
    for tok in lhs_tokens:
        matcher, tok_gram = _parse_token_matcher_with_grammar(
            tok, phoneme_classes=phoneme_classes
        )
        parsed_targets.append(matcher)
        rule_grammar_overrides = _merge_syllable_grammar_overrides(
            rule_grammar_overrides, tok_gram, dsl
        )
    targets = tuple(parsed_targets)
    pairable_lhs = len(targets) == len(rhs_tokens)
    replacements = tuple(
        _parse_replacement_atom(
            tok,
            lhs_matcher=targets[idx] if pairable_lhs else None,
        )
        for idx, tok in enumerate(rhs_tokens)
    )

    (
        left_ctx,
        right_ctx,
        word_initial,
        word_final,
        env_prosodic,
        env_prosodic_side,
        tier_override,
        env_grammar_overrides,
    ) = _parse_environment_clause(env_raw, phoneme_classes=phoneme_classes)
    rule_grammar_overrides = _merge_syllable_grammar_overrides(
        rule_grammar_overrides, env_grammar_overrides, dsl
    )

    resolved_tier = (
        tier_override
        if tier_override is not None
        else (tier if isinstance(tier, ProsodicTier) else ProsodicTier(str(tier).lower()))
    )

    inferred_op = _infer_operation(
        targets, replacements, resolved_tier, coupled_tone, coupled_register
    )
    requested_op: ForwardRuleOperation | None = None
    if operation is not None:
        requested_op = (
            operation
            if isinstance(operation, ForwardRuleOperation)
            else ForwardRuleOperation(str(operation).lower())
        )
        if prefix_op is not None:
            if (
                requested_op != ForwardRuleOperation.SUBSTITUTE
                and requested_op != prefix_op
            ):
                raise ValueError(
                    f"Conflicting explicit operation {requested_op.value!r} and DSL prefix "
                    f"'{prefix_op.value.upper()}:' in {dsl!r}"
                )
            if (
                requested_op == ForwardRuleOperation.SUBSTITUTE
                and prefix_op != ForwardRuleOperation.SUBSTITUTE
            ):
                requested_op = prefix_op
    elif prefix_op is not None:
        requested_op = prefix_op

    if requested_op is not None:
        # Never allow schema default "substitute" to silently disable unambiguous structural DSL ops.
        if (
            requested_op == ForwardRuleOperation.SUBSTITUTE
            and inferred_op != ForwardRuleOperation.SUBSTITUTE
        ):
            resolved_op = inferred_op
        else:
            resolved_op = requested_op
        # Upgrade tier automatically if VOWEL_HARMONY specified explicitly (via arg or DSL prefix).
        if resolved_op == ForwardRuleOperation.VOWEL_HARMONY and resolved_tier == ProsodicTier.SEGMENTAL:
            resolved_tier = ProsodicTier.VOWEL
    else:
        resolved_op = inferred_op

    # Operation-specific structural guards.
    non_zero_reps = [r for r in replacements if r.kind != "zero"]
    if resolved_op == ForwardRuleOperation.EPENTHESIS:
        if not (len(targets) == 1 and targets[0].kind == "zero"):
            raise ValueError(
                f"EPENTHESIS rule {dsl!r} requires zero target 'Ø' before '>'"
            )
        has_context = bool(
            left_ctx or right_ctx or word_initial or word_final or env_prosodic != "any"
        )
        if not has_context:
            raise ValueError(
                f"EPENTHESIS rule {dsl!r} requires non-empty context, '#', or '@syllable_pos'"
            )
        if not non_zero_reps:
            raise ValueError(f"EPENTHESIS rule {dsl!r} must insert at least one segment")
    if resolved_op == ForwardRuleOperation.DELETE and non_zero_reps:
        raise ValueError(f"DELETE rule {dsl!r} must replace target with zero ('Ø')")
    if resolved_op == ForwardRuleOperation.COALESCE and (
        len(targets) < 2 or len(non_zero_reps) != 1
    ):
        raise ValueError(
            f"COALESCE rule {dsl!r} requires >= 2 target slots and exactly 1 replacement segment"
        )
    if resolved_op == ForwardRuleOperation.SPLIT and (
        len(targets) != 1 or len(non_zero_reps) < 2
    ):
        raise ValueError(
            f"SPLIT rule {dsl!r} requires 1 target slot and >= 2 replacement segments"
        )
    if resolved_op == ForwardRuleOperation.METATHESIS:
        if len(targets) < 2:
            raise ValueError(f"METATHESIS rule {dsl!r} requires >= 2 target slots")
    if resolved_op == ForwardRuleOperation.COMPENSATORY_LENGTHENING:
        if len(targets) < 2:
            raise ValueError(
                f"COMPENSATORY_LENGTHENING rule {dsl!r} requires >= 2 target slots"
            )
    if resolved_op == ForwardRuleOperation.TONOGENESIS_CODA and coupled_tone is None:
        raise ValueError(
            f"TONOGENESIS_CODA rule {dsl!r} requires coupled '& TONE:=<value>'"
        )
    if resolved_op == ForwardRuleOperation.REGISTROGENESIS_ONSET and coupled_register is None:
        raise ValueError(
            f"REGISTROGENESIS_ONSET rule {dsl!r} requires coupled '& REGISTER:=H|L'"
        )
    if any(r.kind == "set_map" for r in replacements) and resolved_op not in {
        ForwardRuleOperation.SUBSTITUTE,
        ForwardRuleOperation.VOWEL_HARMONY,
        ForwardRuleOperation.TONOGENESIS_CODA,
        ForwardRuleOperation.REGISTROGENESIS_ONSET,
    }:
        raise ValueError(
            f"Braced set_map replacement in {dsl!r} is not supported for operation {resolved_op.value!r}"
        )

    return ParsedForwardRule(
        rule_id=rule_id,
        operation=resolved_op,
        dsl=raw,
        tier=resolved_tier,
        targets=targets,
        replacements=replacements,
        left_context=left_ctx,
        right_context=right_ctx,
        word_initial=word_initial,
        word_final=word_final,
        environment_prosodic_anchor=env_prosodic,
        environment_prosodic_side=env_prosodic_side,
        coupled_tone_value=coupled_tone,
        coupled_register_value=coupled_register,  # type: ignore[arg-type]
        syllable_grammar_overrides=rule_grammar_overrides,
        respect_compound_boundary=respect_compound_boundary,
        notes=notes,
    )


class ForwardRuleEngine:
    """Deterministic 10-operation parent-to-child sound-change executor."""

    def __init__(
        self,
        *,
        phoneme_classes: Mapping[str, Sequence[str]] | None = None,
        candidate_inventory: Iterable[str] | None = None,
        syllable_grammar: SyllableGrammar | None = None,
    ) -> None:
        self.phoneme_classes: dict[str, tuple[str, ...]] = {
            cid: tuple(members) for cid, members in (phoneme_classes or {}).items()
        }
        self.candidate_inventory: tuple[str, ...] | None = (
            tuple(dict.fromkeys(candidate_inventory))
            if candidate_inventory is not None
            else None
        )
        self.syllable_grammar: SyllableGrammar | None = syllable_grammar

    def _resolve_rule_grammar(
        self,
        rule: ParsedForwardRule,
        syllable_grammar: SyllableGrammar | None = None,
    ) -> SyllableGrammar:
        base = (
            syllable_grammar
            if syllable_grammar is not None
            else (
                self.syllable_grammar
                if self.syllable_grammar is not None
                else DEFAULT_SYLLABLE_GRAMMAR
            )
        )
        if rule.syllable_grammar_overrides:
            return base.with_overrides(rule.syllable_grammar_overrides)
        return base

    def parse(
        self,
        dsl: str,
        *,
        operation: ForwardRuleOperation | str | None = None,
        rule_id: str = "r1",
        tier: ProsodicTier | str = ProsodicTier.SEGMENTAL,
        respect_compound_boundary: bool = True,
        notes: str = "",
    ) -> ParsedForwardRule:
        return parse_forward_rule(
            dsl,
            operation=operation,
            rule_id=rule_id,
            tier=tier,
            phoneme_classes=self.phoneme_classes,
            respect_compound_boundary=respect_compound_boundary,
            notes=notes,
        )

    def _matches_prosodic(
        self,
        anchor: SyllablePositionAnchor,
        prosody: ProsodicWordStructure,
        token_index: int,
    ) -> bool:
        if anchor == "any":
            return True
        if token_index < 0 or token_index >= len(prosody.slot_roles):
            return False
        role = prosody.slot_roles[token_index]
        if anchor in {"onset", "medial", "nucleus", "coda"}:
            return role == anchor
        syl = prosody.syllable_for_index(token_index)
        if syl is None:
            return False
        if anchor == "stressed":
            return syl.stressed
        if anchor == "unstressed":
            return not syl.stressed
        if anchor in {"checked_stop_coda", "sonorant_coda", "open"}:
            return syl.syllable_type == anchor
        return False

    def _matches_token(
        self,
        matcher: ForwardTokenMatcher,
        token: str,
        prosody: ProsodicWordStructure | None = None,
        token_index: int | None = None,
    ) -> bool:
        if token in MORPHOLOGICAL_BOUNDARY_TOKENS:
            return matcher.kind == "literal" and token in matcher.literals
        if (
            matcher.prosodic_slot != "any"
            and prosody is not None
            and token_index is not None
            and not self._matches_prosodic(matcher.prosodic_slot, prosody, token_index)
        ):
            return False

        base_tok, tok_stress = strip_stress_from_segment(token)
        if matcher.kind in ("literal", "disjunction"):
            matched_lit = False
            for lit in matcher.literals:
                lit_base, lit_stress = strip_stress_from_segment(lit)
                if lit_stress:
                    if lit_stress == tok_stress and lit_base == base_tok:
                        matched_lit = True
                        break
                elif lit_base == base_tok:
                    matched_lit = True
                    break
            if not matched_lit:
                return False
            if matcher.feature_predicates:
                return segment_matches_features(token, matcher.feature_predicates)
            return True
        if matcher.kind == "any_vowel":
            if not is_vowel_segment(token):
                return False
            if matcher.feature_predicates:
                return segment_matches_features(token, matcher.feature_predicates)
            return True
        if matcher.kind == "any_consonant":
            if (
                is_vowel_segment(token)
                or is_tone_token(token)
                or token in MORPHOLOGICAL_BOUNDARY_TOKENS
            ):
                return False
            if matcher.feature_predicates:
                return segment_matches_features(token, matcher.feature_predicates)
            return True
        if matcher.kind == "feature_predicate":
            return (
                segment_matches_features(token, matcher.feature_predicates)
                if matcher.feature_predicates
                else True
            )
        if matcher.kind == "class" and matcher.class_id is not None:
            if matcher.class_id in self.phoneme_classes:
                members = self.phoneme_classes[matcher.class_id]
                in_class = token in members or any(
                    strip_stress_marks(m) == base_tok for m in members
                )
            else:
                in_class = segment_matches_builtin_class(token, matcher.class_id)
            if not in_class:
                return False
            if matcher.feature_predicates:
                return segment_matches_features(token, matcher.feature_predicates)
            return True
        return False

    def _compound_domain_bounds(
        self,
        segments: tuple[str, ...],
        index: int,
        respect_compound_boundary: bool,
    ) -> tuple[int, int]:
        """Return ``[dom_start, dom_end)`` delimited by ``+`` when ``respect_compound_boundary``."""
        if not respect_compound_boundary:
            return 0, len(segments)
        lo = index
        while lo > 0 and segments[lo - 1] != "+":
            lo -= 1
        hi = index
        while hi < len(segments) and segments[hi] != "+":
            hi += 1
        return lo, hi

    def _environment_matches(
        self,
        rule: ParsedForwardRule,
        segments: tuple[str, ...],
        prosody: ProsodicWordStructure,
        span_start: int,
        span_end: int,
    ) -> bool:
        anchor_idx = span_start if span_start < len(segments) else max(0, span_start - 1)
        dom_start, dom_end = self._compound_domain_bounds(
            segments, anchor_idx, rule.respect_compound_boundary
        )

        # Prosodic environment anchor check.
        if rule.environment_prosodic_anchor != "any":
            env_anchor = rule.environment_prosodic_anchor
            if span_start == span_end:
                # Epenthesis: respect left-vs-right placement of standalone @prosodic anchor relative to '_'.
                r_idx = span_end
                while r_idx < dom_end and segments[r_idx] == "-":
                    r_idx += 1
                l_idx = span_start - 1
                while l_idx >= dom_start and segments[l_idx] == "-":
                    l_idx -= 1
                right_ok = r_idx < dom_end and self._matches_prosodic(env_anchor, prosody, r_idx)
                left_ok = l_idx >= dom_start and self._matches_prosodic(env_anchor, prosody, l_idx)
                if rule.environment_prosodic_side == "right":
                    if not right_ok:
                        return False
                elif rule.environment_prosodic_side == "left":
                    if not left_ok:
                        return False
                elif not (right_ok or left_ok):
                    return False
            elif env_anchor in {"stressed", "unstressed", "checked_stop_coda", "sonorant_coda", "open"}:
                if not any(
                    self._matches_prosodic(env_anchor, prosody, idx)
                    for idx in range(span_start, span_end)
                ):
                    return False
            elif env_anchor == "coda":
                span_len = span_end - span_start
                if span_len == 1:
                    if not self._matches_prosodic("coda", prosody, span_start):
                        return False
                else:
                    # For 2-token rules: either last matched token is coda (e.g. $VOWEL $STOP in CL)
                    # OR token immediately following the span is coda (e.g. $LIQUID $VOWEL before @coda in metathesis).
                    last_is_coda = self._matches_prosodic("coda", prosody, span_end - 1)
                    next_idx = span_end
                    while next_idx < dom_end and segments[next_idx] == "-":
                        next_idx += 1
                    next_is_coda = next_idx < dom_end and self._matches_prosodic("coda", prosody, next_idx)
                    if not (last_is_coda or next_is_coda):
                        return False
            else:
                if not any(
                    self._matches_prosodic(env_anchor, prosody, idx)
                    for idx in range(span_start, span_end)
                ):
                    return False

        # Left context (transparent across `-`, stops at `+` domain boundary).
        cursor = span_start - 1
        for matcher in reversed(rule.left_context):
            while cursor >= dom_start and (
                segments[cursor] == "-" or is_tone_token(segments[cursor])
            ):
                cursor -= 1
            if cursor < dom_start or not self._matches_token(matcher, segments[cursor], prosody, cursor):
                return False
            cursor -= 1
        if rule.word_initial:
            while cursor >= dom_start and (
                segments[cursor] == "-" or is_tone_token(segments[cursor])
            ):
                cursor -= 1
            if cursor >= dom_start:
                return False

        # Right context (transparent across `-`, stops at `+` domain boundary).
        cursor = span_end
        for matcher in rule.right_context:
            while cursor < dom_end and (
                segments[cursor] == "-" or is_tone_token(segments[cursor])
            ):
                cursor += 1
            if cursor >= dom_end or not self._matches_token(matcher, segments[cursor], prosody, cursor):
                return False
            cursor += 1
        if rule.word_final:
            while cursor < dom_end and (
                segments[cursor] == "-" or is_tone_token(segments[cursor])
            ):
                cursor += 1
            if cursor < dom_end:
                return False

        return True

    @staticmethod
    def _rule_explicitly_targets_stress(rule: ParsedForwardRule) -> bool:
        return any(
            has_stress_mark(lit) for m in rule.targets for lit in m.literals
        )

    @staticmethod
    def _extract_span_stress(tokens: Sequence[str]) -> str:
        if any(PRIMARY_STRESS_MARK in tok for tok in tokens):
            return PRIMARY_STRESS_MARK
        if any(SECONDARY_STRESS_MARK in tok for tok in tokens):
            return SECONDARY_STRESS_MARK
        return ""

    @staticmethod
    def _resolve_set_map_target(
        atom: ForwardReplacementAtom,
        src_tok: str,
    ) -> tuple[str, bool]:
        """Resolve ``src_tok`` against positional ``atom.set_map`` -> ``(target, matched_explicit_stress)``."""
        for lhs_key, rhs_val in atom.set_map:
            if lhs_key == src_tok:
                return rhs_val, has_stress_mark(lhs_key)
        src_base, _ = strip_stress_from_segment(src_tok)
        for lhs_key, rhs_val in atom.set_map:
            lhs_base, lhs_stress = strip_stress_from_segment(lhs_key)
            if not lhs_stress and lhs_base == src_base:
                return rhs_val, False
        raise ValueError(
            f"Matched segment {src_tok!r} not found in braced set_map {atom.set_map!r}"
        )

    def _materialize_replacement(
        self,
        rule: ParsedForwardRule,
        matched_tokens: tuple[str, ...],
    ) -> tuple[str, ...]:
        explicit_stress_target = self._rule_explicitly_targets_stress(rule)
        non_zero_atoms = [a for a in rule.replacements if a.kind != "zero"]
        one_to_one = len(non_zero_atoms) == len(matched_tokens) and len(matched_tokens) > 0

        out: list[str] = []
        non_zero_pos = 0
        for idx, atom in enumerate(rule.replacements):
            if atom.kind == "zero":
                continue
            if atom.kind == "literal" and atom.literal is not None:
                lit_out = atom.literal
                if (
                    not explicit_stress_target
                    and one_to_one
                    and not has_stress_mark(lit_out)
                ):
                    src_tok = matched_tokens[non_zero_pos]
                    _, src_stress = strip_stress_from_segment(src_tok)
                    # Only copy stress positionally when syllabic class matches (prevents
                    # literal metathesis `a r > r a` from moving vowel ˈ onto consonant `r`).
                    if src_stress and (
                        is_vowel_segment(src_tok) == is_vowel_segment(lit_out)
                    ):
                        lit_out = apply_stress_mark(lit_out, src_stress)
                out.append(lit_out)
            elif atom.kind == "set_map":
                if non_zero_pos >= len(matched_tokens):
                    raise ValueError(
                        f"Braced set_map position {non_zero_pos} out of range for {len(matched_tokens)} matched token(s)"
                    )
                src_tok = matched_tokens[non_zero_pos]
                mapped_out, matched_explicit_stress = self._resolve_set_map_target(
                    atom, src_tok
                )
                if (
                    not matched_explicit_stress
                    and one_to_one
                    and not has_stress_mark(mapped_out)
                ):
                    _, src_stress = strip_stress_from_segment(src_tok)
                    if src_stress and (
                        is_vowel_segment(src_tok) == is_vowel_segment(mapped_out)
                    ):
                        mapped_out = apply_stress_mark(mapped_out, src_stress)
                out.append(mapped_out)
            elif atom.kind == "feature_delta":
                src = matched_tokens[min(idx, len(matched_tokens) - 1)]
                res = apply_feature_delta(
                    src,
                    atom.feature_deltas,
                    candidate_inventory=self.candidate_inventory,
                )
                if explicit_stress_target:
                    res = strip_stress_marks(res)
                out.append(res)
            elif atom.kind == "backref" and atom.backref_index is not None:
                ref = atom.backref_index - 1
                if ref >= len(matched_tokens):
                    raise ValueError(
                        f"Backreference \\{atom.backref_index} out of range for {len(matched_tokens)} targets"
                    )
                out.append(matched_tokens[ref])
            elif atom.kind == "backref_delta" and atom.backref_index is not None:
                ref = atom.backref_index - 1
                if ref >= len(matched_tokens):
                    raise ValueError(
                        f"Backreference \\{atom.backref_index} out of range for {len(matched_tokens)} targets"
                    )
                res = apply_feature_delta(
                    matched_tokens[ref],
                    atom.feature_deltas,
                    candidate_inventory=self.candidate_inventory,
                )
                if explicit_stress_target:
                    res = strip_stress_marks(res)
                out.append(res)
            non_zero_pos += 1

        # Preserve input stress on length-changing ops (COALESCE, SPLIT, COMPENSATORY_LENGTHENING):
        # if any input carried stress and no output token carries stress yet, dock it on the
        # first vowel output (else first segmental output).
        if not explicit_stress_target and out and matched_tokens:
            span_stress = self._extract_span_stress(matched_tokens)
            if span_stress and not any(has_stress_mark(tok) for tok in out):
                dock_idx = next(
                    (i for i, tok in enumerate(out) if is_vowel_segment(tok)),
                    0,
                )
                out[dock_idx] = apply_stress_mark(out[dock_idx], span_stress)
        return tuple(out)

    def _find_target_span(
        self,
        rule: ParsedForwardRule,
        segments: tuple[str, ...],
        prosody: ProsodicWordStructure,
        start_idx: int,
    ) -> tuple[int, tuple[str, ...]] | None:
        """Match ``rule.targets`` starting at ``start_idx`` within one ``+``-domain (transparent across ``-``)."""
        if start_idx >= len(segments) or segments[start_idx] in MORPHOLOGICAL_BOUNDARY_TOKENS:
            return None
        _, dom_end = self._compound_domain_bounds(
            segments, start_idx, rule.respect_compound_boundary
        )
        matched: list[str] = []
        cursor = start_idx
        for t_idx, matcher in enumerate(rule.targets):
            if t_idx > 0:
                while cursor < dom_end and segments[cursor] == "-":
                    cursor += 1
            if cursor >= dom_end or segments[cursor] == "+":
                return None
            if not self._matches_token(matcher, segments[cursor], prosody, cursor):
                return None
            matched.append(segments[cursor])
            cursor += 1
        return cursor, tuple(matched)

    def _apply_vowel_harmony(
        self,
        rule: ParsedForwardRule,
        segments: tuple[str, ...],
        prosody: ProsodicWordStructure,
        analysis: FormAnalysis | None,
        form_id: str,
    ) -> ForwardFormStep:
        """Execute non-local ``[tier=vowel]`` harmony skipping consonants and transparent neutral vowels."""
        progressive = bool(rule.left_context) or not bool(rule.right_context)
        trigger_matcher = (
            rule.left_context[-1]
            if rule.left_context
            else (rule.right_context[0] if rule.right_context else None)
        )
        target_matcher = rule.targets[0]
        non_identity_rhs_bases: frozenset[str] = frozenset(
            strip_stress_marks(rhs_val)
            for atom in rule.replacements
            if atom.kind == "set_map"
            for lhs_key, rhs_val in atom.set_map
            if strip_stress_marks(lhs_key) != strip_stress_marks(rhs_val)
        )

        out = list(segments)
        locations: list[MatchLocation] = []

        def _is_active_harmony_target(tok: str) -> bool:
            if not self._matches_token(target_matcher, tok, None, None):
                return False
            cand_rep = self._materialize_replacement(rule, (tok,))
            return len(cand_rep) == 1 and cand_rep[0] != tok

        def _is_neutral_harmony_vowel(scan_idx: int) -> bool:
            cur_tok = out[scan_idx]
            orig_tok = segments[scan_idx]
            if cur_tok != orig_tok:
                return False
            if _is_active_harmony_target(cur_tok):
                return False
            if non_identity_rhs_bases and strip_stress_marks(cur_tok) in non_identity_rhs_bases:
                return False
            return True

        # Split into `+`-delimited domains when respecting compound boundaries.
        domains: list[tuple[int, int]] = []
        start = 0
        for idx, tok in enumerate(segments):
            if rule.respect_compound_boundary and tok == "+":
                if idx > start:
                    domains.append((start, idx))
                start = idx + 1
        if start < len(segments):
            domains.append((start, len(segments)))

        for dom_lo, dom_hi in domains:
            vowel_indices = [i for i in range(dom_lo, dom_hi) if is_vowel_segment(out[i])]
            if len(vowel_indices) < 2:
                continue
            if progressive:
                for pos in range(1, len(vowel_indices)):
                    curr_idx = vowel_indices[pos]
                    if not self._matches_token(target_matcher, out[curr_idx], prosody, curr_idx):
                        continue
                    rep = self._materialize_replacement(rule, (out[curr_idx],))
                    if len(rep) != 1 or rep[0] == out[curr_idx]:
                        continue
                    if trigger_matcher is not None:
                        triggered = False
                        for scan_pos in range(pos - 1, -1, -1):
                            prev_idx = vowel_indices[scan_pos]
                            if self._matches_token(trigger_matcher, out[prev_idx], prosody, prev_idx):
                                triggered = True
                                break
                            if not _is_neutral_harmony_vowel(prev_idx):
                                break
                        if not triggered:
                            continue
                    out[curr_idx] = rep[0]
                    locations.append(
                        MatchLocation(
                            start_token=curr_idx,
                            end_token=curr_idx + 1,
                            replacement_length=1,
                        )
                    )
            else:
                for pos in range(len(vowel_indices) - 2, -1, -1):
                    curr_idx = vowel_indices[pos]
                    if not self._matches_token(target_matcher, out[curr_idx], prosody, curr_idx):
                        continue
                    rep = self._materialize_replacement(rule, (out[curr_idx],))
                    if len(rep) != 1 or rep[0] == out[curr_idx]:
                        continue
                    if trigger_matcher is not None:
                        triggered = False
                        for scan_pos in range(pos + 1, len(vowel_indices)):
                            next_idx = vowel_indices[scan_pos]
                            if self._matches_token(trigger_matcher, out[next_idx], prosody, next_idx):
                                triggered = True
                                break
                            if not _is_neutral_harmony_vowel(next_idx):
                                break
                        if not triggered:
                            continue
                    out[curr_idx] = rep[0]
                    locations.append(
                        MatchLocation(
                            start_token=curr_idx,
                            end_token=curr_idx + 1,
                            replacement_length=1,
                        )
                    )

        locations.sort(key=lambda loc: loc.start_token)
        out_tuple = tuple(out)
        applied = bool(locations)
        status = ApplicationStatus.APPLIED if applied else ApplicationStatus.TARGET_ABSENT
        remapped = analysis
        if applied and analysis is not None:
            fr = FormRuleResult(
                form_id=form_id,
                input_segments=segments,
                output_segments=out_tuple,
                status=status,
                locations=tuple(locations),
                explanation="vowel harmony applied",
            )
            remapped = remap_form_analysis_for_rule(
                analysis, rule, fr, lossless=True, rule_id=rule.rule_id
            )
        return ForwardFormStep(
            rule_id=rule.rule_id,
            operation=rule.operation,
            dsl=rule.dsl,
            input_segments=segments,
            output_segments=out_tuple,
            status=status,
            locations=tuple(locations),
            applied=applied,
            remapped_analysis=remapped,
            explanation=(
                f"vowel harmony applied at {len(locations)} vowel-tier position(s)"
                if applied
                else "no vowel-tier harmony trigger/target pair matched"
            ),
        )

    @staticmethod
    def _find_orphaned_affix_boundary_indices(
        segs: tuple[str, ...],
        spans: Sequence[tuple[int, int, tuple[str, ...]]],
    ) -> list[int]:
        """Return original indices of unedited ``'-'`` tokens left orphaned after ``spans``.

        Strips leading ``'-'``, trailing ``'-'``, ``'-'`` adjacent to ``'+'``, or
        duplicate ``'-'`` created when deletion/coalescence empties an affix span
        (mirroring SynthPhylo ``adjust_boundaries_for_kept_indices``). Never touches ``'+'``.
        """
        if "-" not in segs or not spans:
            return []

        tagged: list[tuple[int | None, str]] = []
        cursor = 0
        for s_tok, e_tok, rep_toks in spans:
            if s_tok < cursor:
                continue
            for k in range(cursor, s_tok):
                tagged.append((k, segs[k]))
            for tok in rep_toks:
                tagged.append((None, tok))
            cursor = e_tok
        for k in range(cursor, len(segs)):
            tagged.append((k, segs[k]))

        def _is_seg(tok: str) -> bool:
            return tok not in MORPHOLOGICAL_BOUNDARY_TOKENS and not is_tone_token(tok)

        # Split tagged stream by opaque '+' compound boundaries (never drop '+').
        chunks: list[list[tuple[int | None, str]]] = []
        cur_chunk: list[tuple[int | None, str]] = []
        for item in tagged:
            if item[1] == "+":
                chunks.append(cur_chunk)
                cur_chunk = []
            else:
                cur_chunk.append(item)
        chunks.append(cur_chunk)

        orphaned: list[int] = []
        for chunk in chunks:
            # Partition chunk into sub-runs separated by unedited '-' tokens.
            sub_has_seg: list[bool] = []
            dashes: list[int] = []
            cur_has = False
            for orig_idx, tok in chunk:
                if tok == "-" and orig_idx is not None:
                    sub_has_seg.append(cur_has)
                    dashes.append(orig_idx)
                    cur_has = False
                elif _is_seg(tok):
                    cur_has = True
            sub_has_seg.append(cur_has)

            if not dashes:
                continue

            # Precompute suffix OR of sub_has_seg: any segmental token in sub[i+1..]?
            n_subs = len(sub_has_seg)
            has_seg_after = [False] * len(dashes)
            running_after = False
            for i in range(len(dashes) - 1, -1, -1):
                if sub_has_seg[i + 1]:
                    running_after = True
                has_seg_after[i] = running_after

            seen_seg_before = False
            seen_seg_since_kept_dash = False
            kept_any_dash = False
            for i, dash_orig_idx in enumerate(dashes):
                if sub_has_seg[i]:
                    seen_seg_before = True
                    seen_seg_since_kept_dash = True
                if not seen_seg_before or not has_seg_after[i]:
                    orphaned.append(dash_orig_idx)
                elif kept_any_dash and not seen_seg_since_kept_dash:
                    orphaned.append(dash_orig_idx)
                else:
                    kept_any_dash = True
                    seen_seg_since_kept_dash = False

        return sorted(set(orphaned))

    def _apply_prosodic_coupled(
        self,
        rule: ParsedForwardRule,
        segments: tuple[str, ...],
        prosody: ProsodicWordStructure,
        analysis: FormAnalysis | None,
        form_id: str,
    ) -> ForwardFormStep:
        """Execute ``TONOGENESIS_CODA`` or ``REGISTROGENESIS_ONSET`` syllable-by-syllable."""
        edits: list[tuple[int, int, tuple[str, ...], str]] = []
        target_matcher = rule.targets[0]

        for syl in prosody.syllables:
            if rule.operation == ForwardRuleOperation.TONOGENESIS_CODA:
                candidate_indices = syl.coda_indices
                matched_indices: list[int] = []
                # Scan codas right-to-left matching SynthPhylo's apply_coda_tonogenesis_to_form.
                for idx in reversed(candidate_indices):
                    if self._matches_token(
                        target_matcher, segments[idx], prosody, idx
                    ) and self._environment_matches(rule, segments, prosody, idx, idx + 1):
                        matched_indices.append(idx)
                        break
            else:
                candidate_indices = syl.onset_indices
                matched_indices = [
                    idx
                    for idx in candidate_indices
                    if self._matches_token(
                        target_matcher, segments[idx], prosody, idx
                    )
                    and self._environment_matches(rule, segments, prosody, idx, idx + 1)
                ]
            if not matched_indices:
                continue

            deleted_in_syl: set[int] = set()
            for matched_idx in matched_indices:
                rep = self._materialize_replacement(rule, (segments[matched_idx],))
                # Coupled segmental edit (omit vacuous no-op segmental edit).
                if rep != (segments[matched_idx],):
                    edits.append((matched_idx, matched_idx + 1, rep, "left_piece"))
                    if not rep:
                        deleted_in_syl.add(matched_idx)

            # Coupled tone / register insertion or replacement at syllable end
            # (at most ONE tone/register edit per syllable even on multi-C onsets).
            supraseg_val = (
                rule.coupled_tone_value
                if rule.operation == ForwardRuleOperation.TONOGENESIS_CODA
                else rule.coupled_register_value
            )
            if supraseg_val is not None:
                if syl.tone_indices:
                    t_start = syl.tone_indices[0]
                    t_end = syl.tone_indices[-1] + 1
                    if segments[t_start:t_end] != (supraseg_val,):
                        edits.append((t_start, t_end, (supraseg_val,), "left_piece"))
                else:
                    # Dock tone/register right after the last surviving index of this
                    # syllable (after any remaining coda; before any boundary whose
                    # trailing coda was deleted).
                    surviving = [i for i in syl.all_indices if i not in deleted_in_syl]
                    insert_pos = (
                        max(surviving) + 1 if surviving else max(syl.all_indices) + 1
                    )
                    edits.append((insert_pos, insert_pos, (supraseg_val,), "left_piece"))

        if not edits:
            return ForwardFormStep(
                rule_id=rule.rule_id,
                operation=rule.operation,
                dsl=rule.dsl,
                input_segments=segments,
                output_segments=segments,
                status=ApplicationStatus.TARGET_ABSENT,
                locations=(),
                applied=False,
                remapped_analysis=analysis,
                explanation=f"{rule.operation.value}: no matching syllable trigger",
            )

        # Merge/sort edits by span start without overlap.
        edits.sort(key=lambda e: (e[0], e[1]))
        non_overlapping: list[tuple[int, int, tuple[str, ...], str]] = []
        chk_cursor = 0
        for e in edits:
            if e[0] < chk_cursor:
                continue
            non_overlapping.append(e)
            chk_cursor = e[1]
        orphaned_dashes = self._find_orphaned_affix_boundary_indices(
            segments,
            [(s_tok, e_tok, rep_toks) for s_tok, e_tok, rep_toks, _ in non_overlapping],
        )
        if orphaned_dashes:
            for d_idx in orphaned_dashes:
                non_overlapping.append((d_idx, d_idx + 1, (), "left_piece"))
            non_overlapping.sort(key=lambda e: (e[0], e[1]))

        out: list[str] = []
        locs: list[MatchLocation] = []
        cursor = 0
        for s_tok, e_tok, rep_toks, anchor in non_overlapping:
            if s_tok < cursor:
                continue
            out.extend(segments[cursor:s_tok])
            out.extend(rep_toks)
            locs.append(
                MatchLocation(
                    start_token=s_tok,
                    end_token=e_tok,
                    replacement_length=len(rep_toks),
                    insertion_anchor=anchor,  # type: ignore[arg-type]
                )
            )
            cursor = e_tok
        out.extend(segments[cursor:])
        out_tuple = tuple(out)

        # Guard against emptying form.
        if not any(t not in MORPHOLOGICAL_BOUNDARY_TOKENS and not is_tone_token(t) for t in out_tuple):
            return ForwardFormStep(
                rule_id=rule.rule_id,
                operation=rule.operation,
                dsl=rule.dsl,
                input_segments=segments,
                output_segments=segments,
                status=ApplicationStatus.WOULD_EMPTY_FORM,
                locations=(),
                applied=False,
                remapped_analysis=analysis,
                explanation="coupled prosodic rule refused: would empty segmental stem",
            )

        remapped = analysis
        if analysis is not None:
            fr = FormRuleResult(
                form_id=form_id,
                input_segments=segments,
                output_segments=out_tuple,
                status=ApplicationStatus.APPLIED,
                locations=tuple(locs),
                explanation=f"{rule.operation.value} applied",
            )
            remapped = remap_form_analysis_for_rule(
                analysis, rule, fr, lossless=True, rule_id=rule.rule_id
            )
        return ForwardFormStep(
            rule_id=rule.rule_id,
            operation=rule.operation,
            dsl=rule.dsl,
            input_segments=segments,
            output_segments=out_tuple,
            status=ApplicationStatus.APPLIED,
            locations=tuple(locs),
            applied=True,
            remapped_analysis=remapped,
            explanation=f"{rule.operation.value} applied on {len(locs)} edit site(s)",
        )

    @staticmethod
    def _apply_stress_policy_to_segments(
        segments: tuple[str, ...],
        policy: str,
        *,
        respect_compound_boundary: bool = True,
        syllable_grammar: SyllableGrammar | None = None,
    ) -> tuple[str, ...]:
        """Compute primary stress placement for ``policy`` per ``+``-delimited domain."""
        assert policy in _VALID_STRESS_POLICIES

        # Split into `+`-delimited prosodic domains (transparent across `-`).
        domains: list[tuple[int, int]] = []
        start = 0
        for idx, tok in enumerate(segments):
            if respect_compound_boundary and tok == "+":
                if idx > start:
                    domains.append((start, idx))
                start = idx + 1
        if start < len(segments):
            domains.append((start, len(segments)))

        out = list(segments)
        for dom_lo, dom_hi in domains:
            # 1. Strip existing ˈ/ˌ from all tokens in this prosodic domain.
            for idx in range(dom_lo, dom_hi):
                if out[idx] not in MORPHOLOGICAL_BOUNDARY_TOKENS:
                    cleaned = strip_stress_marks(out[idx])
                    if cleaned:
                        out[idx] = cleaned

            if policy == "none":
                continue

            # 2. Syllabify transparently across `-` inside the domain.
            dom_non_affix = [
                idx for idx in range(dom_lo, dom_hi) if out[idx] != "-"
            ]
            if not dom_non_affix:
                continue
            syls = _syllabify_domain(
                dom_non_affix,
                out,
                start_syl_index=0,
                domain_has_explicit_stress=True,
                syllable_grammar=syllable_grammar,
            )
            num_syls = len(syls)
            if num_syls == 0:
                continue

            if policy == "initial":
                target_syl = syls[0]
            elif policy == "final":
                target_syl = syls[-1]
            elif policy == "penultimate":
                target_syl = syls[max(0, num_syls - 2)]
            else:  # weight_sensitive (matching SynthPhylo _pick_stressed_index)
                if num_syls == 1:
                    target_syl = syls[0]
                else:
                    heavy_flags = [
                        (
                            bool(syl.coda_indices)
                            or len(syl.nucleus_indices) >= 2
                            or any(
                                parse_bipa_segment(out[i]).features["long"] == "+"
                                or "ː" in out[i]
                                or "ˑ" in out[i]
                                for i in syl.nucleus_indices
                            )
                        )
                        for syl in syls
                    ]
                    if num_syls == 2:
                        target_syl = (
                            syls[1]
                            if (heavy_flags[1] and not heavy_flags[0])
                            else syls[0]
                        )
                    else:
                        target_syl = (
                            syls[num_syls - 2]
                            if heavy_flags[num_syls - 2]
                            else syls[num_syls - 3]
                        )

            if target_syl.nucleus_indices:
                nuc_idx = target_syl.nucleus_indices[0]
                out[nuc_idx] = apply_stress_mark(out[nuc_idx], PRIMARY_STRESS_MARK)

        return tuple(out)

    def _apply_stress_shift(
        self,
        rule: ParsedForwardRule,
        segments: tuple[str, ...],
        analysis: FormAnalysis | None,
        form_id: str,
        *,
        syllable_grammar: SyllableGrammar | None = None,
    ) -> ForwardFormStep:
        """Execute a syllable-tier ``STRESS > ...`` shift rule per ``+``-delimited domain."""
        policy = rule.replacements[0].literal
        assert policy in _VALID_STRESS_POLICIES

        out_tuple = self._apply_stress_policy_to_segments(
            segments,
            policy,
            respect_compound_boundary=rule.respect_compound_boundary,
            syllable_grammar=syllable_grammar,
        )
        locs = tuple(
            MatchLocation(
                start_token=i,
                end_token=i + 1,
                replacement_length=1,
            )
            for i in range(len(segments))
            if out_tuple[i] != segments[i]
        )
        applied = bool(locs)
        status = (
            ApplicationStatus.APPLIED
            if applied
            else ApplicationStatus.CONTEXT_MISMATCH
        )
        remapped = analysis
        if applied and analysis is not None:
            fr = FormRuleResult(
                form_id=form_id,
                input_segments=segments,
                output_segments=out_tuple,
                status=status,
                locations=locs,
                explanation=f"STRESS > {policy} applied",
            )
            remapped = remap_form_analysis_for_rule(
                analysis, rule, fr, lossless=True, rule_id=rule.rule_id
            )
        return ForwardFormStep(
            rule_id=rule.rule_id,
            operation=rule.operation,
            dsl=rule.dsl,
            input_segments=segments,
            output_segments=out_tuple,
            status=status,
            locations=locs,
            applied=applied,
            remapped_analysis=remapped,
            explanation=(
                f"STRESS > {policy} updated {len(locs)} token(s)"
                if applied
                else f"STRESS > {policy} left stress placement unchanged"
            ),
        )

    def apply_rule(
        self,
        rule: ParsedForwardRule,
        segments: Sequence[str],
        *,
        analysis: FormAnalysis | None = None,
        form_id: str = "form",
        syllable_grammar: SyllableGrammar | None = None,
    ) -> ForwardFormStep:
        """Apply one ``ParsedForwardRule`` to ``segments`` with lossless ``FormAnalysis`` remap."""
        segs = tuple(unicodedata.normalize("NFC", s) for s in segments)
        if not segs:
            return ForwardFormStep(
                rule_id=rule.rule_id,
                operation=rule.operation,
                dsl=rule.dsl,
                input_segments=(),
                output_segments=(),
                status=ApplicationStatus.TARGET_ABSENT,
                applied=False,
                remapped_analysis=analysis,
                explanation="empty input segments",
            )

        if is_syllable_grammar_rule(rule):
            spec = rule.replacements[0].literal if rule.replacements else "default"
            return ForwardFormStep(
                rule_id=rule.rule_id,
                operation=rule.operation,
                dsl=rule.dsl,
                input_segments=segs,
                output_segments=segs,
                status=ApplicationStatus.CONTEXT_MISMATCH,
                locations=(),
                applied=False,
                remapped_analysis=analysis,
                explanation=f"SYLLABLE_GRAMMAR directive active ({spec})",
            )

        eff_grammar = self._resolve_rule_grammar(rule, syllable_grammar)

        if is_stress_shift_rule(rule):
            return self._apply_stress_shift(
                rule, segs, analysis, form_id, syllable_grammar=eff_grammar
            )

        prosody = analyze_prosodic_word(
            segs, form_id=form_id, syllable_grammar=eff_grammar
        )

        if rule.operation == ForwardRuleOperation.VOWEL_HARMONY or rule.tier == ProsodicTier.VOWEL:
            return self._apply_vowel_harmony(rule, segs, prosody, analysis, form_id)

        if rule.operation in {
            ForwardRuleOperation.TONOGENESIS_CODA,
            ForwardRuleOperation.REGISTROGENESIS_ONSET,
        }:
            return self._apply_prosodic_coupled(rule, segs, prosody, analysis, form_id)

        # Zero-width EPENTHESIS.
        if rule.operation == ForwardRuleOperation.EPENTHESIS:
            inserted = self._materialize_replacement(rule, ())
            raw_sites: list[int] = []
            for pos in range(len(segs) + 1):
                if self._environment_matches(rule, segs, prosody, pos, pos):
                    raw_sites.append(pos)
            # Collapse consecutive zero-width sites straddling transparent '-' affix
            # boundary tokens or standalone tone tokens (which _environment_matches skips).
            insert_sites: list[int] = []
            for pos in raw_sites:
                if insert_sites and all(
                    segs[k] == "-" or is_tone_token(segs[k])
                    for k in range(insert_sites[-1], pos)
                ):
                    continue
                insert_sites.append(pos)
            if not insert_sites:
                return ForwardFormStep(
                    rule_id=rule.rule_id,
                    operation=rule.operation,
                    dsl=rule.dsl,
                    input_segments=segs,
                    output_segments=segs,
                    status=ApplicationStatus.CONTEXT_MISMATCH,
                    locations=(),
                    applied=False,
                    remapped_analysis=analysis,
                    explanation="epenthesis environment did not match",
                )
            out: list[str] = []
            locs: list[MatchLocation] = []
            cursor = 0
            for pos in insert_sites:
                out.extend(segs[cursor:pos])
                out.extend(inserted)
                anchor: str = "left_piece" if pos > 0 else "right_piece"
                locs.append(
                    MatchLocation(
                        start_token=pos,
                        end_token=pos,
                        replacement_length=len(inserted),
                        insertion_anchor=anchor,  # type: ignore[arg-type]
                    )
                )
                cursor = pos
            out.extend(segs[cursor:])
            out_tuple = tuple(out)
            remapped = analysis
            if analysis is not None:
                fr = FormRuleResult(
                    form_id=form_id,
                    input_segments=segs,
                    output_segments=out_tuple,
                    status=ApplicationStatus.APPLIED,
                    locations=tuple(locs),
                    explanation="epenthesis applied",
                )
                remapped = remap_form_analysis_for_rule(
                    analysis, rule, fr, lossless=True, rule_id=rule.rule_id
                )
            return ForwardFormStep(
                rule_id=rule.rule_id,
                operation=rule.operation,
                dsl=rule.dsl,
                input_segments=segs,
                output_segments=out_tuple,
                status=ApplicationStatus.APPLIED,
                locations=tuple(locs),
                applied=True,
                remapped_analysis=remapped,
                explanation=f"epenthesis inserted {list(inserted)} at {len(locs)} position(s)",
            )

        # Segmental span operations: SUBSTITUTE, DELETE, COALESCE, SPLIT, METATHESIS, COMPENSATORY_LENGTHENING.
        target_hits = 0
        applied_spans: list[tuple[int, int, tuple[str, ...]]] = []
        idx = 0
        while idx < len(segs):
            found = self._find_target_span(rule, segs, prosody, idx)
            if found is None:
                idx += 1
                continue
            span_end, matched_tokens = found
            target_hits += 1
            if self._environment_matches(rule, segs, prosody, idx, span_end):
                rep = self._materialize_replacement(rule, matched_tokens)
                # Preserve internal '-' on COMPENSATORY_LENGTHENING when the affix
                # after the deleted coda still retains segmental tokens (mirroring
                # SynthPhylo boundary retention), while allowing orphaned '-' cleanup
                # to drop it when the affix is emptied (e.g. `j e a - n -> j e aː`).
                if (
                    rule.operation == ForwardRuleOperation.COMPENSATORY_LENGTHENING
                    and len(rule.targets) == 2
                    and len(rep) == 1
                    and "-" in segs[idx:span_end]
                ):
                    _, dom_end = self._compound_domain_bounds(
                        segs, idx, rule.respect_compound_boundary
                    )
                    affix_continues = False
                    for k in range(span_end, dom_end):
                        if segs[k] in MORPHOLOGICAL_BOUNDARY_TOKENS:
                            break
                        if not is_tone_token(segs[k]):
                            affix_continues = True
                            break
                    if affix_continues:
                        if rep != (segs[idx],):
                            applied_spans.append((idx, idx + 1, rep))
                        applied_spans.append((span_end - 1, span_end, ()))
                    else:
                        applied_spans.append((idx, span_end, rep))
                elif rep != segs[idx:span_end]:
                    applied_spans.append((idx, span_end, rep))
                idx = span_end
            else:
                idx += 1

        if target_hits == 0:
            return ForwardFormStep(
                rule_id=rule.rule_id,
                operation=rule.operation,
                dsl=rule.dsl,
                input_segments=segs,
                output_segments=segs,
                status=ApplicationStatus.TARGET_ABSENT,
                locations=(),
                applied=False,
                remapped_analysis=analysis,
                explanation="target absent",
            )
        if not applied_spans:
            return ForwardFormStep(
                rule_id=rule.rule_id,
                operation=rule.operation,
                dsl=rule.dsl,
                input_segments=segs,
                output_segments=segs,
                status=ApplicationStatus.CONTEXT_MISMATCH,
                locations=(),
                applied=False,
                remapped_analysis=analysis,
                explanation="target present but environment mismatched or change was vacuous",
            )

        # Clean up any '-' affix boundary tokens orphaned by deletion/coalescence
        # (never touching '+'), keeping MatchLocations aligned for lossless FormAnalysis remap.
        orphaned_dashes = self._find_orphaned_affix_boundary_indices(segs, applied_spans)
        if orphaned_dashes:
            for d_idx in orphaned_dashes:
                applied_spans.append((d_idx, d_idx + 1, ()))
            applied_spans.sort(key=lambda sp: (sp[0], sp[1]))

        explicit_stress_target = self._rule_explicitly_targets_stress(rule)
        deleted_stress_sites: list[tuple[int, int, str]] = []
        out_list: list[str] = []
        locs_list: list[MatchLocation] = []
        cursor = 0
        for s_tok, e_tok, rep_toks in applied_spans:
            out_list.extend(segs[cursor:s_tok])
            if not rep_toks and not explicit_stress_target:
                del_stress = self._extract_span_stress(segs[s_tok:e_tok])
                if del_stress:
                    dom_idx = (
                        sum(1 for k in range(s_tok) if segs[k] == "+")
                        if rule.respect_compound_boundary
                        else 0
                    )
                    deleted_stress_sites.append((dom_idx, len(out_list), del_stress))
            out_list.extend(rep_toks)
            locs_list.append(
                MatchLocation(
                    start_token=s_tok,
                    end_token=e_tok,
                    replacement_length=len(rep_toks),
                )
            )
            cursor = e_tok
        out_list.extend(segs[cursor:])

        # Re-dock primary/secondary stress ˈ/ˌ when DELETE removes a stress-bearing token
        # so the domain never silently reverts to fake syllable-0 default stress (prefer
        # preceding vowel, else following vowel, strictly within the same '+'-delimited domain).
        if deleted_stress_sites:
            out_domains: list[tuple[int, int]] = []
            d_start = 0
            for pos_i, tok in enumerate(out_list):
                if rule.respect_compound_boundary and tok == "+":
                    out_domains.append((d_start, pos_i))
                    d_start = pos_i + 1
            out_domains.append((d_start, len(out_list)))

            for dom_idx, del_out_pos, del_stress in deleted_stress_sites:
                if dom_idx < 0 or dom_idx >= len(out_domains):
                    continue
                d_lo, d_hi = out_domains[dom_idx]
                if any(has_stress_mark(out_list[k]) for k in range(d_lo, d_hi)):
                    continue
                left_vowels = [
                    k
                    for k in range(d_lo, min(del_out_pos, d_hi))
                    if is_vowel_segment(out_list[k])
                ]
                right_vowels = [
                    k
                    for k in range(max(d_lo, del_out_pos), d_hi)
                    if is_vowel_segment(out_list[k])
                ]
                dock_idx = (
                    left_vowels[-1]
                    if left_vowels
                    else (right_vowels[0] if right_vowels else None)
                )
                if dock_idx is not None:
                    out_list[dock_idx] = apply_stress_mark(
                        out_list[dock_idx], del_stress
                    )

        out_tuple = tuple(out_list)

        # WOULD_EMPTY_FORM guard.
        has_phonetic = any(
            tok not in MORPHOLOGICAL_BOUNDARY_TOKENS and not is_tone_token(tok)
            for tok in out_tuple
        )
        if not has_phonetic:
            return ForwardFormStep(
                rule_id=rule.rule_id,
                operation=rule.operation,
                dsl=rule.dsl,
                input_segments=segs,
                output_segments=segs,
                status=ApplicationStatus.WOULD_EMPTY_FORM,
                locations=(),
                applied=False,
                remapped_analysis=analysis,
                explanation=(
                    "rule matched, but applying it would empty the stem; "
                    "form carried through unchanged (WOULD_EMPTY_FORM)"
                ),
            )

        remapped = analysis
        if analysis is not None:
            fr = FormRuleResult(
                form_id=form_id,
                input_segments=segs,
                output_segments=out_tuple,
                status=ApplicationStatus.APPLIED,
                locations=tuple(locs_list),
                explanation=f"{rule.operation.value} applied",
            )
            remapped = remap_form_analysis_for_rule(
                analysis, rule, fr, lossless=True, rule_id=rule.rule_id
            )
        return ForwardFormStep(
            rule_id=rule.rule_id,
            operation=rule.operation,
            dsl=rule.dsl,
            input_segments=segs,
            output_segments=out_tuple,
            status=ApplicationStatus.APPLIED,
            locations=tuple(locs_list),
            applied=True,
            remapped_analysis=remapped,
            explanation=f"{rule.operation.value} applied at {len(locs_list)} location(s)",
        )

    def apply_cascade(
        self,
        rules: Sequence[ParsedForwardRule],
        segments: Sequence[str],
        *,
        concept_id: str = "concept",
        parent_form_id: str | None = None,
        analysis: FormAnalysis | None = None,
        syllable_grammar: SyllableGrammar | None = None,
        active_stress_policy: str | None = None,
        resync_weight_sensitive_stress: bool = True,
    ) -> ForwardDerivationTrace:
        """Apply an ordered cascade ``rules[0] >> ... >> rules[k-1]`` to one form."""
        orig_segs = tuple(unicodedata.normalize("NFC", s) for s in segments)
        cur_segs = orig_segs
        cur_analysis = analysis
        cur_grammar: SyllableGrammar = (
            syllable_grammar
            if syllable_grammar is not None
            else (
                self.syllable_grammar
                if self.syllable_grammar is not None
                else DEFAULT_SYLLABLE_GRAMMAR
            )
        )
        cur_stress_policy: str | None = (
            active_stress_policy.strip().lower()
            if active_stress_policy
            else None
        )
        if (
            cur_stress_policy == "weight_sensitive"
            and resync_weight_sensitive_stress
            and cur_segs
            and not any(has_stress_mark(tok) for tok in cur_segs)
        ):
            cur_segs = self._apply_stress_policy_to_segments(
                cur_segs,
                "weight_sensitive",
                syllable_grammar=cur_grammar,
            )

        steps: list[ForwardFormStep] = []
        for rule in rules:
            if is_syllable_grammar_rule(rule):
                cur_grammar = cur_grammar.with_overrides(rule.syllable_grammar_overrides)
                step = self.apply_rule(
                    rule,
                    cur_segs,
                    analysis=cur_analysis,
                    form_id=parent_form_id or concept_id,
                    syllable_grammar=cur_grammar,
                )
                if (
                    cur_stress_policy == "weight_sensitive"
                    and resync_weight_sensitive_stress
                    and cur_segs
                    and any(has_stress_mark(tok) for tok in cur_segs)
                ):
                    resynced = self._apply_stress_policy_to_segments(
                        cur_segs,
                        "weight_sensitive",
                        respect_compound_boundary=rule.respect_compound_boundary,
                        syllable_grammar=cur_grammar,
                    )
                    if resynced != cur_segs:
                        cur_segs = resynced
                        step = step.model_copy(update={"output_segments": resynced})
                steps.append(step)
                continue

            if is_stress_shift_rule(rule):
                cur_stress_policy = rule.replacements[0].literal
                step = self.apply_rule(
                    rule,
                    cur_segs,
                    analysis=cur_analysis,
                    form_id=parent_form_id or concept_id,
                    syllable_grammar=cur_grammar,
                )
                steps.append(step)
                cur_segs = step.output_segments
                cur_analysis = step.remapped_analysis
                continue

            step = self.apply_rule(
                rule,
                cur_segs,
                analysis=cur_analysis,
                form_id=parent_form_id or concept_id,
                syllable_grammar=cur_grammar,
            )
            cur_segs = step.output_segments
            cur_analysis = step.remapped_analysis
            if (
                cur_stress_policy == "weight_sensitive"
                and resync_weight_sensitive_stress
                and step.applied
                and step.output_segments != step.input_segments
                and not self._rule_explicitly_targets_stress(rule)
            ):
                resynced = self._apply_stress_policy_to_segments(
                    cur_segs,
                    "weight_sensitive",
                    respect_compound_boundary=rule.respect_compound_boundary,
                    syllable_grammar=cur_grammar,
                )
                if resynced != cur_segs:
                    cur_segs = resynced
                    step = step.model_copy(update={"output_segments": resynced})
            steps.append(step)

        return ForwardDerivationTrace(
            concept_id=concept_id,
            parent_form_id=parent_form_id,
            input_segments=orig_segs,
            predicted_segments=cur_segs,
            steps=tuple(steps),
            final_analysis=cur_analysis,
        )


__all__ = [
    "ForwardRuleEngine",
    "SyllableGrammar",
    "is_stress_shift_dsl",
    "is_stress_shift_rule",
    "is_syllable_grammar_dsl",
    "is_syllable_grammar_rule",
    "parse_forward_rule",
]
