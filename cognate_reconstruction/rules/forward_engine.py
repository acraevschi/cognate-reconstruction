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

import dataclasses
import functools
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

from cognate_reconstruction.phonology.features import (
    BUILTIN_BIPA_NATURAL_CLASSES,
    PRIMARY_STRESS_MARK,
    SECONDARY_STRESS_MARK,
    _SYNTHESIS_POOL,
    apply_feature_delta,
    apply_stress_mark,
    has_stress_mark,
    is_tone_token,
    is_vowel_segment,
    normalize_stress_spacing_in_dsl,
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
    opaque_compound_boundary_indices,
)
from cognate_reconstruction.phonology.tonal import (
    ToneConstraintConfig,
    ToneLevel,
    _group_syllables_by_domain,
    _is_checked_tone_category_name,
    _is_reduced_minor_presyllable,
    build_anchored_match_locations,
    chao_to_targets,
    dock_tones_on_new_nuclei,
    extract_nucleus_docked_tones,
    format_chao_tone,
    identify_affix_token_roles,
    infer_tone_category,
    is_chao_tone_token,
    is_checked_syllable_tokens,
    is_equipollent_syllable_tone_system,
    is_implosive_token,
    merge_coalesced_tones,
    normalize_tone_targets,
    parse_chao_tone,
    realize_tone_autosegment,
    reconcile_and_constrain_tones,
    resolve_floating_tones_for_bare_deletion,
    resolve_redocked_tone_category,
    serialize_bare_with_docked_tones,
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
_COUPLED_AFFIX_TONE_RE = re.compile(r"&\s*AFFIX_TONE\s*:=\s*([A-Za-z_]+)", re.IGNORECASE)
_BRACKET_AFFIX_TONE_RE = re.compile(r"\[\s*affix_tone\s*=\s*([A-Za-z_]+)\s*\]", re.IGNORECASE)
_TONE_SPLIT_H_RE = re.compile(r"&\s*TONE_SPLIT_H\s*:=\s*\{([^}]*)\}", re.IGNORECASE)
_TONE_SPLIT_L_RE = re.compile(r"&\s*TONE_SPLIT_L\s*:=\s*\{([^}]*)\}", re.IGNORECASE)
_SONORANT_REG_RE = re.compile(r"&\s*SONORANT_REGISTER\s*:=\s*(low|high)", re.IGNORECASE)
_VALID_AFFIX_TONE_POLICIES: frozenset[str] = frozenset(
    {"toneless", "stem_spread", "default_low", "polar"}
)
_OP_PREFIX_RE = re.compile(
    r"^\s*(SUBSTITUTE|DELETE|EPENTHESIS|COALESCE|SPLIT|METATHESIS|"
    r"COMPENSATORY_LENGTHENING|VOWEL_HARMONY|TONOGENESIS_CODA|REGISTROGENESIS_ONSET)\s*:\s*(.+)$",
    re.IGNORECASE,
)
_PROSODIC_PREFIX_RE = re.compile(
    r"^@([a-zA-Z_]+(?::[a-zA-Z_]+)?)(?:\[([^\]]+)\])?:(.+)$"
)
_PROSODIC_STANDALONE_RE = re.compile(
    r"^@((?:(?i:syllable_type):)?[a-zA-Z_]+)(?:\[([^\]]+)\])?$"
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
        "initial_syllable",
        "final_syllable",
        "penultimate_syllable",
    }
)

_BASE_DETERMINISTIC_STRESS_POLICIES: frozenset[str] = frozenset(
    {
        "initial",
        "penultimate",
        "final",
        "weight_sensitive",
    }
)
_POLYSYLLABIC_STRESS_POLICIES: frozenset[str] = frozenset(
    f"{p}_polysyllabic" for p in _BASE_DETERMINISTIC_STRESS_POLICIES
)
_DETERMINISTIC_STRESS_POLICIES: frozenset[str] = (
    _BASE_DETERMINISTIC_STRESS_POLICIES | _POLYSYLLABIC_STRESS_POLICIES
)
_VALID_STRESS_POLICIES: frozenset[str] = _DETERMINISTIC_STRESS_POLICIES | frozenset({"none"})
_ALL_STRESS_POLICIES: frozenset[str] = _VALID_STRESS_POLICIES | frozenset({"lexical"})
_POLYSYLLABIC_ENV_ALIASES: frozenset[str] = frozenset({"polysyllabic", "@polysyllabic"})
_STRESS_DSL_RE = re.compile(r"^\s*STRESS\s*>", re.IGNORECASE)
_SYLLABLE_GRAMMAR_DSL_RE = re.compile(r"^\s*SYLLABLE_GRAMMAR\s*>", re.IGNORECASE)

_GrammarOverrideValue = bool | int | tuple[str, ...]
_GrammarOverrides = tuple[tuple[str, _GrammarOverrideValue], ...]

_BOOL_TRUE_TOKENS: frozenset[str] = frozenset({"true", "t", "yes", "y", "1", "+"})
_BOOL_FALSE_TOKENS: frozenset[str] = frozenset({"false", "f", "no", "n", "0", "-"})


def _normalize_tone_inventory_map(
    tone_inventory: Sequence[str] | Mapping[str, str],
) -> dict[str, str]:
    """Normalize a tone inventory mapping or Chao sequence into ``{category: chao}``."""
    if isinstance(tone_inventory, Mapping):
        out: dict[str, str] = {}
        for cat, chao in tone_inventory.items():
            c_str = str(cat).strip()
            t_str = unicodedata.normalize("NFC", str(chao).strip())
            if c_str and is_chao_tone_token(t_str):
                out[c_str] = t_str
        return out
    out_seq: dict[str, str] = {}
    for tok in tone_inventory:
        t_str = unicodedata.normalize("NFC", str(tok).strip())
        if is_chao_tone_token(t_str):
            out_seq.setdefault(t_str, t_str)
    return out_seq


def _collect_attested_chao_tones(
    *token_streams: Iterable[str] | None,
) -> dict[str, str]:
    """Collect unique attested Chao tone tokens across token streams into a lookup map."""
    found: dict[str, str] = {}
    for stream in token_streams:
        if stream is None:
            continue
        for tok in stream:
            t_str = unicodedata.normalize("NFC", str(tok).strip())
            if is_chao_tone_token(t_str):
                found.setdefault(t_str, t_str)
    return found


def _parse_tone_split_map(raw_inner: str, directive_name: str) -> tuple[tuple[str, str], ...]:
    """Parse ``{old_chao>new_chao, ⁴⁴@checked>⁵⁵, Ø>⁵⁵}`` register split map."""
    entries: list[tuple[str, str]] = []
    for raw_item in raw_inner.split(","):
        item = raw_item.strip()
        if not item:
            continue
        if ">" not in item:
            raise ValueError(
                f"Expected 'old>new' entry in {directive_name}:={{{raw_inner}}}, got {item!r}"
            )
        lhs_part, rhs_part = item.split(">", 1)
        lhs_clean = unicodedata.normalize("NFC", lhs_part.strip())
        rhs_clean = unicodedata.normalize("NFC", rhs_part.strip())
        if not lhs_clean or not rhs_clean:
            raise ValueError(
                f"Empty side in {directive_name} entry {item!r}"
            )
        # Normalize gap aliases (`∅`, `0`, `NONE`, `null`) to canonical `Ø` (preserving `@checked`/`@smooth`).
        if "@" in lhs_clean:
            base_l, qual_l = lhs_clean.split("@", 1)
            base_l = "Ø" if base_l.strip() in _GAP_TOKENS else base_l.strip()
            lhs_clean = f"{base_l}@{qual_l.strip().lower()}"
        elif lhs_clean in _GAP_TOKENS:
            lhs_clean = "Ø"
        if rhs_clean in _GAP_TOKENS:
            rhs_clean = "Ø"
        entries.append((lhs_clean, rhs_clean))
    if not entries:
        raise ValueError(f"Empty {directive_name} mapping '{{{raw_inner}}}'")
    return tuple(entries)


_SYLLABLE_GRAMMAR_INT_KEYS: frozenset[str] = frozenset({"max_onset", "max_coda"})
_SYLLABLE_GRAMMAR_BOOL_KEYS: frozenset[str] = frozenset(
    {
        "allow_medial_glide",
        "medial_glide_only",
        "allow_s_appendix",
        "sonority_sequencing",
        "allow_initial_geminates",
        "allow_medial_liquid",
        "compound_boundary_opaque",
        "affix_boundary_transparent",
        "require_syllabic_compound_members",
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
            ("affix_boundary_transparent", DEFAULT_SYLLABLE_GRAMMAR.affix_boundary_transparent),
            ("allow_initial_geminates", DEFAULT_SYLLABLE_GRAMMAR.allow_initial_geminates),
            ("allow_medial_glide", DEFAULT_SYLLABLE_GRAMMAR.allow_medial_glide),
            ("allow_medial_liquid", DEFAULT_SYLLABLE_GRAMMAR.allow_medial_liquid),
            ("allow_s_appendix", DEFAULT_SYLLABLE_GRAMMAR.allow_s_appendix),
            ("compound_boundary_opaque", DEFAULT_SYLLABLE_GRAMMAR.compound_boundary_opaque),
            ("licensed_onset_classes", DEFAULT_SYLLABLE_GRAMMAR.licensed_onset_classes),
            ("max_coda", DEFAULT_SYLLABLE_GRAMMAR.max_coda),
            ("max_onset", DEFAULT_SYLLABLE_GRAMMAR.max_onset),
            ("medial_glide_only", DEFAULT_SYLLABLE_GRAMMAR.medial_glide_only),
            (
                "require_syllabic_compound_members",
                DEFAULT_SYLLABLE_GRAMMAR.require_syllabic_compound_members,
            ),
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
    text = normalize_stress_spacing_in_dsl(text)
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
    inner = normalize_stress_spacing_in_dsl(tok[1:-1])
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
                if matcher.kind == "disjunction" and "#" in matcher.literals:
                    if i != 0:
                        raise ValueError(
                            f"Word-edge '#' inside braced disjunction {tok!r} on left side "
                            f"must be outermost in {env_text!r}"
                        )
                    if matcher.literals == ("#",):
                        if matcher.feature_predicates or matcher.prosodic_slot != "any":
                            raise ValueError(
                                f"Standalone word-edge '{{#}}' cannot carry features or prosodic slot in {env_text!r}"
                            )
                        word_initial = True
                        grammar_overrides = _merge_syllable_grammar_overrides(
                            grammar_overrides, tok_gram, env_text
                        )
                        continue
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
                if matcher.kind == "disjunction" and "#" in matcher.literals:
                    if i != len(right_toks) - 1:
                        raise ValueError(
                            f"Word-edge '#' inside braced disjunction {tok!r} on right side "
                            f"must be outermost in {env_text!r}"
                        )
                    if matcher.literals == ("#",):
                        if matcher.feature_predicates or matcher.prosodic_slot != "any":
                            raise ValueError(
                                f"Standalone word-edge '{{#}}' cannot carry features or prosodic slot in {env_text!r}"
                            )
                        word_final = True
                        grammar_overrides = _merge_syllable_grammar_overrides(
                            grammar_overrides, tok_gram, env_text
                        )
                        continue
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


def _matcher_is_pure_vowel(
    matcher: ForwardTokenMatcher,
    *,
    phoneme_classes: Mapping[str, Sequence[str]] | None = None,
) -> bool:
    """Return True iff ``matcher`` matches strictly vowel segments (never consonants/zero/tones)."""
    if matcher.kind in {"zero", "any_consonant"}:
        return False

    pred_map: dict[str, str] = {}
    for pred in matcher.feature_predicates:
        try:
            fname, fval = parse_feature_spec(pred)
        except ValueError:
            return False
        pred_map[fname] = fval
    if pred_map.get("syllabic") == "-" or pred_map.get("consonantal") == "+":
        return False

    if matcher.kind == "any_vowel":
        return True

    if matcher.kind in {"literal", "disjunction"}:
        return bool(matcher.literals) and all(
            lit != "#" and is_vowel_segment(lit) for lit in matcher.literals
        )

    if matcher.kind == "class":
        cid = matcher.class_id
        if not cid or cid == "TONE":
            return False
        if phoneme_classes and cid in phoneme_classes:
            members = phoneme_classes[cid]
            return bool(members) and all(is_vowel_segment(seg) for seg in members)
        builtin_preds = BUILTIN_BIPA_NATURAL_CLASSES.get(cid)
        if builtin_preds is None:
            return False
        combined_map: dict[str, str] = {}
        for pred in builtin_preds:
            fname, fval = parse_feature_spec(pred)
            combined_map[fname] = fval
        combined_map.update(pred_map)
        if combined_map.get("syllabic") == "-" or combined_map.get("consonantal") == "+":
            return False
        return combined_map.get("syllabic") == "+"

    if matcher.kind == "feature_predicate":
        if not pred_map:
            return False
        if pred_map.get("syllabic") == "+":
            return True
        any_vowel_match = False
        for seg in _SYNTHESIS_POOL:
            if segment_matches_features(seg, matcher.feature_predicates):
                if not is_vowel_segment(seg):
                    return False
                any_vowel_match = True
        return any_vowel_match

    return False


def _replacement_atom_is_vowel_compatible(atom: ForwardReplacementAtom) -> bool:
    """Return True iff ``atom`` is a non-zero vowel-compatible 1-to-1 replacement spec."""
    if atom.kind in {"zero", "backref", "backref_delta"}:
        return False
    if atom.kind == "literal":
        return bool(atom.literal) and is_vowel_segment(atom.literal)
    if atom.kind == "set_map":
        return bool(atom.set_map) and all(
            is_vowel_segment(lhs) and is_vowel_segment(rhs)
            for lhs, rhs in atom.set_map
        )
    if atom.kind == "feature_delta":
        if not atom.feature_deltas:
            return False
        for pred in atom.feature_deltas:
            try:
                fname, fval = parse_feature_spec(pred)
            except ValueError:
                return False
            if (fname == "syllabic" and fval == "-") or (
                fname == "consonantal" and fval == "+"
            ):
                return False
        return True
    return False


def _is_pure_vowel_projection_context(
    targets: tuple[ForwardTokenMatcher, ...],
    replacements: tuple[ForwardReplacementAtom, ...],
    left_context: tuple[ForwardTokenMatcher, ...],
    right_context: tuple[ForwardTokenMatcher, ...],
    *,
    word_initial: bool = False,
    word_final: bool = False,
    env_prosodic: SyllablePositionAnchor = "any",
    phoneme_classes: Mapping[str, Sequence[str]] | None = None,
    allow_word_boundary: bool = False,
) -> bool:
    """Return True iff a rule's targets, replacements, and single-vowel trigger fit vowel-tier harmony."""
    if len(targets) != 1 or len(replacements) != 1:
        return False
    if not _matcher_is_pure_vowel(targets[0], phoneme_classes=phoneme_classes):
        return False
    if not _replacement_atom_is_vowel_compatible(replacements[0]):
        return False
    if env_prosodic != "any":
        return False
    if (word_initial or word_final) and not allow_word_boundary:
        return False
    if len(left_context) + len(right_context) != 1:
        return False
    trigger = left_context[0] if left_context else right_context[0]
    return _matcher_is_pure_vowel(trigger, phoneme_classes=phoneme_classes)


def _infer_operation(
    targets: tuple[ForwardTokenMatcher, ...],
    replacements: tuple[ForwardReplacementAtom, ...],
    tier: ProsodicTier,
    coupled_tone: str | None,
    coupled_register: str | None,
    has_tone_split: bool = False,
    is_pure_vowel_projection: bool = False,
) -> ForwardRuleOperation:
    if coupled_tone is not None:
        return ForwardRuleOperation.TONOGENESIS_CODA
    if coupled_register is not None or has_tone_split:
        return ForwardRuleOperation.REGISTROGENESIS_ONSET
    if tier == ProsodicTier.VOWEL and is_pure_vowel_projection:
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
    raw = normalize_stress_spacing_in_dsl(unicodedata.normalize("NFC", dsl.strip()))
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

    # Diachronic syllable-tier stress assignment / shift rules
    # (`STRESS > initial|penultimate|final|weight_sensitive|none`, plus polysyllabic-only
    # variants `STRESS > <policy>_polysyllabic` or `STRESS > <policy> / polysyllabic` that
    # leave monosyllabic words unmarked for fieldwork IPA conventions).
    if lhs_raw.upper() == "STRESS":
        if "/" in rhs_and_env:
            rhs_stress_raw, env_stress_raw = rhs_and_env.split("/", 1)
        else:
            rhs_stress_raw, env_stress_raw = rhs_and_env, "_"
        policy = _TIER_DIRECTIVE_RE.sub("", rhs_stress_raw).strip().lower()
        env_stress_clean = _TIER_DIRECTIVE_RE.sub("", env_stress_raw).strip()
        env_stress_lower = env_stress_clean.lower()
        if env_stress_lower in _POLYSYLLABIC_ENV_ALIASES:
            if policy in _BASE_DETERMINISTIC_STRESS_POLICIES:
                policy = f"{policy}_polysyllabic"
            elif policy not in _POLYSYLLABIC_STRESS_POLICIES:
                raise ValueError(
                    f"STRESS polysyllabic modifier {env_stress_clean!r} in {dsl!r} requires one of "
                    f"{sorted(_BASE_DETERMINISTIC_STRESS_POLICIES)}, got {policy!r}"
                )
        elif env_stress_clean not in ("", "_"):
            raise ValueError(
                f"STRESS shift rule {dsl!r} does not accept segmental environment {env_stress_clean!r}"
            )
        if policy not in _VALID_STRESS_POLICIES:
            raise ValueError(
                f"Unsupported STRESS shift policy {policy!r} in {dsl!r}; "
                f"expected one of {sorted(_VALID_STRESS_POLICIES)}"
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

    # Extract coupled prosodic directives (`& TONE:=⁴`, `& REGISTER:=L`,
    # `& AFFIX_TONE:=toneless` / `[affix_tone=toneless]`, `& TONE_SPLIT_H:={...}`,
    # `& TONE_SPLIT_L:={...}`, `& SONORANT_REGISTER:=low|high`) anywhere on RHS/env.
    coupled_tone: str | None = None
    coupled_register: str | None = None
    affix_tone_policy: str | None = None
    tone_split_high: tuple[tuple[str, str], ...] = ()
    tone_split_low: tuple[tuple[str, str], ...] = ()
    sonorant_register: Literal["low", "high"] = "low"

    m_tsh = _TONE_SPLIT_H_RE.search(rhs_and_env)
    if m_tsh:
        tone_split_high = _parse_tone_split_map(m_tsh.group(1), "TONE_SPLIT_H")
        rhs_and_env = _TONE_SPLIT_H_RE.sub("", rhs_and_env).strip()
    m_tsl = _TONE_SPLIT_L_RE.search(rhs_and_env)
    if m_tsl:
        tone_split_low = _parse_tone_split_map(m_tsl.group(1), "TONE_SPLIT_L")
        rhs_and_env = _TONE_SPLIT_L_RE.sub("", rhs_and_env).strip()
    m_aff = _COUPLED_AFFIX_TONE_RE.search(rhs_and_env)
    if m_aff:
        raw_aff = m_aff.group(1).strip().lower()
        if raw_aff not in _VALID_AFFIX_TONE_POLICIES:
            raise ValueError(
                f"Unsupported AFFIX_TONE policy {raw_aff!r} in {dsl!r}; "
                f"expected one of {sorted(_VALID_AFFIX_TONE_POLICIES)}"
            )
        affix_tone_policy = raw_aff
        rhs_and_env = _COUPLED_AFFIX_TONE_RE.sub("", rhs_and_env).strip()
    m_baff = _BRACKET_AFFIX_TONE_RE.search(rhs_and_env)
    if m_baff:
        raw_aff = m_baff.group(1).strip().lower()
        if raw_aff not in _VALID_AFFIX_TONE_POLICIES:
            raise ValueError(
                f"Unsupported affix_tone policy {raw_aff!r} in {dsl!r}; "
                f"expected one of {sorted(_VALID_AFFIX_TONE_POLICIES)}"
            )
        affix_tone_policy = raw_aff
        rhs_and_env = _BRACKET_AFFIX_TONE_RE.sub("", rhs_and_env).strip()
    m_son = _SONORANT_REG_RE.search(rhs_and_env)
    if m_son:
        sonorant_register = m_son.group(1).strip().lower()  # type: ignore[assignment]
        rhs_and_env = _SONORANT_REG_RE.sub("", rhs_and_env).strip()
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
        if "#" in matcher.literals:
            raise ValueError(
                f"Word-edge marker '#' is not allowed in rule LHS {lhs_raw!r} of {dsl!r}"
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

    explicit_vowel_harmony = (
        requested_op == ForwardRuleOperation.VOWEL_HARMONY
        or prefix_op == ForwardRuleOperation.VOWEL_HARMONY
    )
    pure_vowel_proj = _is_pure_vowel_projection_context(
        targets,
        replacements,
        left_ctx,
        right_ctx,
        word_initial=word_initial,
        word_final=word_final,
        env_prosodic=env_prosodic,
        phoneme_classes=phoneme_classes,
        allow_word_boundary=False,
    )

    has_tone_split = bool(tone_split_high or tone_split_low)
    inferred_op = _infer_operation(
        targets,
        replacements,
        resolved_tier,
        coupled_tone,
        coupled_register,
        has_tone_split=has_tone_split,
        is_pure_vowel_projection=pure_vowel_proj,
    )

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

    # Demote accidental tier="vowel" on non-harmony segmental rules (e.g. consonant context,
    # multi-token context, word-boundary, unconditional shift, or deletion) to SEGMENTAL so
    # (operation, tier) remain consistent without raising ValueError on persisted rules.
    if (
        resolved_tier == ProsodicTier.VOWEL
        and not explicit_vowel_harmony
        and not pure_vowel_proj
    ):
        resolved_tier = ProsodicTier.SEGMENTAL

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
    if (
        resolved_op == ForwardRuleOperation.REGISTROGENESIS_ONSET
        and coupled_register is None
        and not has_tone_split
    ):
        raise ValueError(
            f"REGISTROGENESIS_ONSET rule {dsl!r} requires coupled '& REGISTER:=H|L' "
            "or '& TONE_SPLIT_H:={...}' / '& TONE_SPLIT_L:={...}'"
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
        affix_tone_policy=affix_tone_policy,  # type: ignore[arg-type]
        tone_split_high=tone_split_high,
        tone_split_low=tone_split_low,
        sonorant_register=sonorant_register,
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
        tone_inventory: Sequence[str] | Mapping[str, str] | None = None,
        tone_constraint_config: ToneConstraintConfig | Mapping[str, Any] | None = None,
    ) -> None:
        self.phoneme_classes: dict[str, tuple[str, ...]] = {
            cid: tuple(members) for cid, members in (phoneme_classes or {}).items()
        }
        self.candidate_inventory: tuple[str, ...] | None = (
            tuple(dict.fromkeys(candidate_inventory))
            if candidate_inventory is not None
            else None
        )
        self._candidate_chao_tones: dict[str, str] = _collect_attested_chao_tones(
            self.candidate_inventory
        )
        self.syllable_grammar: SyllableGrammar | None = syllable_grammar
        self.tone_inventory: dict[str, str] | None = (
            _normalize_tone_inventory_map(tone_inventory)
            if tone_inventory is not None
            else None
        )
        self.tone_constraint_config: ToneConstraintConfig | None = (
            ToneConstraintConfig.from_mapping(tone_constraint_config)
        )

    def _resolve_tone_constraint_config(
        self,
        override: ToneConstraintConfig | Mapping[str, Any] | None = None,
    ) -> ToneConstraintConfig | None:
        if override is not None:
            return ToneConstraintConfig.from_mapping(override)
        return self.tone_constraint_config

    def _resolve_active_tone_map(
        self,
        *,
        tone_inventory: Sequence[str] | Mapping[str, str] | None = None,
        fallback_streams: Sequence[Iterable[str] | None] = (),
    ) -> dict[str, str]:
        """Resolve active Chao tone inventory: explicit arg > engine default > attested fallback."""
        if tone_inventory is not None:
            return _normalize_tone_inventory_map(tone_inventory)
        if self.tone_inventory is not None:
            return dict(self.tone_inventory)
        if not fallback_streams:
            return dict(self._candidate_chao_tones)
        found = dict(self._candidate_chao_tones)
        for stream in fallback_streams:
            if stream is None:
                continue
            for tok in stream:
                t_str = unicodedata.normalize("NFC", str(tok).strip())
                if is_chao_tone_token(t_str):
                    found.setdefault(t_str, t_str)
        return found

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

    def _opaque_plus_indices(
        self,
        segments: Sequence[str],
        respect_compound_boundary: bool,
        *,
        syllable_grammar: SyllableGrammar | None = None,
    ) -> frozenset[int]:
        """Return indices of ``'+'`` tokens acting as opaque compound boundaries."""
        if not respect_compound_boundary:
            return frozenset()
        gram = (
            syllable_grammar
            if syllable_grammar is not None
            else (
                self.syllable_grammar
                if self.syllable_grammar is not None
                else DEFAULT_SYLLABLE_GRAMMAR
            )
        )
        if not gram.compound_boundary_opaque:
            return frozenset()
        return opaque_compound_boundary_indices(
            segments,
            require_syllabic_members=gram.require_syllabic_compound_members,
        )

    @staticmethod
    def _is_transparent_boundary(
        segments: Sequence[str],
        idx: int,
        opaque_plus: frozenset[int],
    ) -> bool:
        tok = segments[idx]
        return tok in MORPHOLOGICAL_BOUNDARY_TOKENS and idx not in opaque_plus

    @staticmethod
    def _matcher_mentions_boundary(matcher: ForwardTokenMatcher) -> bool:
        return matcher.kind == "literal" and any(
            lit in MORPHOLOGICAL_BOUNDARY_TOKENS for lit in matcher.literals
        )

    def _matches_prosodic(
        self,
        anchor: SyllablePositionAnchor,
        prosody: ProsodicWordStructure,
        token_index: int,
        *,
        respect_compound_boundary: bool = True,
        opaque_plus: frozenset[int] | None = None,
        syllable_grammar: SyllableGrammar | None = None,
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
        if anchor in {"initial_syllable", "final_syllable", "penultimate_syllable"}:
            eff_opaque = (
                opaque_plus
                if opaque_plus is not None
                else self._opaque_plus_indices(
                    prosody.segments,
                    respect_compound_boundary,
                    syllable_grammar=syllable_grammar,
                )
            )
            if eff_opaque:
                dom_lo, dom_hi = self._compound_domain_bounds(
                    prosody.segments,
                    token_index,
                    respect_compound_boundary,
                    opaque_plus=eff_opaque,
                    syllable_grammar=syllable_grammar,
                )
                dom_syls = [
                    s
                    for s in prosody.syllables
                    if any(dom_lo <= i < dom_hi for i in s.all_indices)
                ]
            else:
                dom_syls = list(prosody.syllables)
            if not dom_syls:
                return False
            local_idx = next(
                (
                    i
                    for i, s in enumerate(dom_syls)
                    if s.syllable_index == syl.syllable_index
                ),
                None,
            )
            if local_idx is None:
                return False
            n_syl = len(dom_syls)
            if anchor == "initial_syllable":
                return local_idx == 0
            if anchor == "final_syllable":
                return local_idx == n_syl - 1
            if anchor == "penultimate_syllable":
                return n_syl >= 2 and local_idx == n_syl - 2
        return False

    def _matches_token(
        self,
        matcher: ForwardTokenMatcher,
        token: str,
        prosody: ProsodicWordStructure | None = None,
        token_index: int | None = None,
        *,
        respect_compound_boundary: bool = True,
        opaque_plus: frozenset[int] | None = None,
        syllable_grammar: SyllableGrammar | None = None,
    ) -> bool:
        if token in MORPHOLOGICAL_BOUNDARY_TOKENS:
            return matcher.kind == "literal" and token in matcher.literals
        if (
            matcher.prosodic_slot != "any"
            and prosody is not None
            and token_index is not None
            and not self._matches_prosodic(
                matcher.prosodic_slot,
                prosody,
                token_index,
                respect_compound_boundary=respect_compound_boundary,
                opaque_plus=opaque_plus,
                syllable_grammar=syllable_grammar,
            )
        ):
            return False

        base_tok, tok_stress = strip_stress_from_segment(token)
        if matcher.kind in ("literal", "disjunction"):
            matched_lit = False
            for lit in matcher.literals:
                if lit == "#":
                    continue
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
        *,
        opaque_plus: frozenset[int] | None = None,
        syllable_grammar: SyllableGrammar | None = None,
    ) -> tuple[int, int]:
        """Return ``[dom_start, dom_end)`` delimited by opaque ``+`` when ``respect_compound_boundary``."""
        if not respect_compound_boundary:
            return 0, len(segments)
        eff_opaque = (
            opaque_plus
            if opaque_plus is not None
            else self._opaque_plus_indices(
                segments, respect_compound_boundary, syllable_grammar=syllable_grammar
            )
        )
        if not eff_opaque:
            return 0, len(segments)
        lo = index
        while lo > 0 and (lo - 1) not in eff_opaque:
            lo -= 1
        hi = index
        while hi < len(segments) and hi not in eff_opaque:
            hi += 1
        return lo, hi

    def _environment_matches(
        self,
        rule: ParsedForwardRule,
        segments: tuple[str, ...],
        prosody: ProsodicWordStructure,
        span_start: int,
        span_end: int,
        *,
        opaque_plus: frozenset[int] | None = None,
        syllable_grammar: SyllableGrammar | None = None,
    ) -> bool:
        eff_opaque = (
            opaque_plus
            if opaque_plus is not None
            else self._opaque_plus_indices(
                segments,
                rule.respect_compound_boundary,
                syllable_grammar=syllable_grammar,
            )
        )
        anchor_idx = span_start if span_start < len(segments) else max(0, span_start - 1)
        dom_start, dom_end = self._compound_domain_bounds(
            segments,
            anchor_idx,
            rule.respect_compound_boundary,
            opaque_plus=eff_opaque,
            syllable_grammar=syllable_grammar,
        )

        # Prosodic environment anchor check.
        if rule.environment_prosodic_anchor != "any":
            env_anchor = rule.environment_prosodic_anchor
            if span_start == span_end:
                # Epenthesis: respect left-vs-right placement of standalone @prosodic anchor relative to '_'.
                r_idx = span_end
                while r_idx < dom_end and self._is_transparent_boundary(
                    segments, r_idx, eff_opaque
                ):
                    r_idx += 1
                l_idx = span_start - 1
                while l_idx >= dom_start and self._is_transparent_boundary(
                    segments, l_idx, eff_opaque
                ):
                    l_idx -= 1
                right_ok = r_idx < dom_end and self._matches_prosodic(
                    env_anchor,
                    prosody,
                    r_idx,
                    respect_compound_boundary=rule.respect_compound_boundary,
                    opaque_plus=eff_opaque,
                    syllable_grammar=syllable_grammar,
                )
                left_ok = l_idx >= dom_start and self._matches_prosodic(
                    env_anchor,
                    prosody,
                    l_idx,
                    respect_compound_boundary=rule.respect_compound_boundary,
                    opaque_plus=eff_opaque,
                    syllable_grammar=syllable_grammar,
                )
                if rule.environment_prosodic_side == "right":
                    if not right_ok:
                        return False
                elif rule.environment_prosodic_side == "left":
                    if not left_ok:
                        return False
                elif not (right_ok or left_ok):
                    return False
            elif env_anchor in {
                "stressed",
                "unstressed",
                "checked_stop_coda",
                "sonorant_coda",
                "open",
                "initial_syllable",
                "final_syllable",
                "penultimate_syllable",
            }:
                if not any(
                    self._matches_prosodic(
                        env_anchor,
                        prosody,
                        idx,
                        respect_compound_boundary=rule.respect_compound_boundary,
                        opaque_plus=eff_opaque,
                        syllable_grammar=syllable_grammar,
                    )
                    for idx in range(span_start, span_end)
                ):
                    return False
            elif env_anchor == "coda":
                span_len = span_end - span_start
                if span_len == 1:
                    if not self._matches_prosodic(
                        "coda",
                        prosody,
                        span_start,
                        respect_compound_boundary=rule.respect_compound_boundary,
                        opaque_plus=eff_opaque,
                        syllable_grammar=syllable_grammar,
                    ):
                        return False
                else:
                    # For 2-token rules: either last matched token is coda (e.g. $VOWEL $STOP in CL)
                    # OR token immediately following the span is coda (e.g. $LIQUID $VOWEL before @coda in metathesis).
                    last_is_coda = self._matches_prosodic(
                        "coda",
                        prosody,
                        span_end - 1,
                        respect_compound_boundary=rule.respect_compound_boundary,
                        opaque_plus=eff_opaque,
                        syllable_grammar=syllable_grammar,
                    )
                    next_idx = span_end
                    while next_idx < dom_end and (
                        self._is_transparent_boundary(segments, next_idx, eff_opaque)
                        or is_tone_token(segments[next_idx])
                    ):
                        next_idx += 1
                    next_is_coda = next_idx < dom_end and self._matches_prosodic(
                        "coda",
                        prosody,
                        next_idx,
                        respect_compound_boundary=rule.respect_compound_boundary,
                        opaque_plus=eff_opaque,
                        syllable_grammar=syllable_grammar,
                    )
                    if not (last_is_coda or next_is_coda):
                        return False
            else:
                if not any(
                    self._matches_prosodic(
                        env_anchor,
                        prosody,
                        idx,
                        respect_compound_boundary=rule.respect_compound_boundary,
                        opaque_plus=eff_opaque,
                        syllable_grammar=syllable_grammar,
                    )
                    for idx in range(span_start, span_end)
                ):
                    return False

        is_tone_epenthesis = (
            span_start == span_end and self._rule_replaces_explicit_tone(rule)
        )
        # Left context (transparent across `-` and sub-minimal `+`, stops at opaque `+` boundary).
        cursor = span_start - 1
        left_count = len(rule.left_context)
        for ctx_idx, matcher in enumerate(reversed(rule.left_context)):
            skip_tones = (
                not self._matcher_targets_tone(matcher)
                and not (is_tone_epenthesis and ctx_idx == 0)
            )
            skip_bnd = not self._matcher_mentions_boundary(matcher)
            while cursor >= dom_start and (
                (skip_bnd and self._is_transparent_boundary(segments, cursor, eff_opaque))
                or (skip_tones and is_tone_token(segments[cursor]))
            ):
                cursor -= 1
            if cursor < dom_start:
                if (
                    ctx_idx == left_count - 1
                    and matcher.kind == "disjunction"
                    and "#" in matcher.literals
                ):
                    break
                return False
            if not self._matches_token(
                matcher,
                segments[cursor],
                prosody,
                cursor,
                respect_compound_boundary=rule.respect_compound_boundary,
                opaque_plus=eff_opaque,
                syllable_grammar=syllable_grammar,
            ):
                return False
            cursor -= 1
        if rule.word_initial:
            skip_edge_tones = not (
                self._rule_targets_explicit_tone(rule)
                or self._rule_replaces_explicit_tone(rule)
            )
            while cursor >= dom_start and (
                self._is_transparent_boundary(segments, cursor, eff_opaque)
                or (skip_edge_tones and is_tone_token(segments[cursor]))
            ):
                cursor -= 1
            if cursor >= dom_start:
                return False

        # Right context (transparent across `-` and sub-minimal `+`, stops at opaque `+` boundary).
        cursor = span_end
        right_count = len(rule.right_context)
        for ctx_idx, matcher in enumerate(rule.right_context):
            skip_tones = (
                not self._matcher_targets_tone(matcher)
                and not (is_tone_epenthesis and ctx_idx == 0)
            )
            skip_bnd = not self._matcher_mentions_boundary(matcher)
            while cursor < dom_end and (
                (skip_bnd and self._is_transparent_boundary(segments, cursor, eff_opaque))
                or (skip_tones and is_tone_token(segments[cursor]))
            ):
                cursor += 1
            if cursor >= dom_end:
                if (
                    ctx_idx == right_count - 1
                    and matcher.kind == "disjunction"
                    and "#" in matcher.literals
                ):
                    break
                return False
            if not self._matches_token(
                matcher,
                segments[cursor],
                prosody,
                cursor,
                respect_compound_boundary=rule.respect_compound_boundary,
                opaque_plus=eff_opaque,
                syllable_grammar=syllable_grammar,
            ):
                return False
            cursor += 1
        if rule.word_final:
            skip_edge_tones = not (
                self._rule_targets_explicit_tone(rule)
                or self._rule_replaces_explicit_tone(rule)
            )
            while cursor < dom_end and (
                self._is_transparent_boundary(segments, cursor, eff_opaque)
                or (skip_edge_tones and is_tone_token(segments[cursor]))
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
        *,
        skip_intervening_tones: bool = False,
        opaque_plus: frozenset[int] | None = None,
        syllable_grammar: SyllableGrammar | None = None,
    ) -> tuple[int, tuple[str, ...]] | None:
        """Match ``rule.targets`` starting at ``start_idx`` within one opaque ``+``-domain.

        Transparent across ``-`` affix boundaries and sub-minimal ``+`` boundaries for
        multi-target rules such as ``COALESCE`` and ``COMPENSATORY_LENGTHENING``, except
        ``METATHESIS`` which blocks at overt ``-`` and transparent ``+`` (matching SynthPhylo).
        """
        if start_idx >= len(segments) or segments[start_idx] in MORPHOLOGICAL_BOUNDARY_TOKENS:
            return None
        eff_opaque = (
            opaque_plus
            if opaque_plus is not None
            else self._opaque_plus_indices(
                segments,
                rule.respect_compound_boundary,
                syllable_grammar=syllable_grammar,
            )
        )
        _, dom_end = self._compound_domain_bounds(
            segments,
            start_idx,
            rule.respect_compound_boundary,
            opaque_plus=eff_opaque,
            syllable_grammar=syllable_grammar,
        )
        matched: list[str] = []
        cursor = start_idx
        for t_idx, matcher in enumerate(rule.targets):
            if t_idx > 0:
                while cursor < dom_end and (
                    self._is_transparent_boundary(segments, cursor, eff_opaque)
                    or (skip_intervening_tones and is_tone_token(segments[cursor]))
                ):
                    if (
                        self._is_transparent_boundary(segments, cursor, eff_opaque)
                        and rule.operation == ForwardRuleOperation.METATHESIS
                    ):
                        return None
                    cursor += 1
            if cursor >= dom_end or cursor in eff_opaque:
                return None
            if not self._matches_token(
                matcher,
                segments[cursor],
                prosody,
                cursor,
                respect_compound_boundary=rule.respect_compound_boundary,
                opaque_plus=eff_opaque,
                syllable_grammar=syllable_grammar,
            ):
                return None
            matched.append(segments[cursor])
            cursor += 1
        return cursor, tuple(matched)

    def _context_has_no_consonant_matchers(self, rule: ParsedForwardRule) -> bool:
        """Return True iff ``rule`` is safe to execute on the vowel-only harmony projection."""
        if len(rule.targets) != 1 or rule.targets[0].kind == "zero":
            return False
        if len(rule.replacements) != 1 or rule.replacements[0].kind == "zero":
            return False
        if not all(
            _matcher_is_pure_vowel(m, phoneme_classes=self.phoneme_classes)
            for m in (*rule.left_context, *rule.right_context)
        ):
            return False
        if rule.operation != ForwardRuleOperation.VOWEL_HARMONY:
            return _is_pure_vowel_projection_context(
                rule.targets,
                rule.replacements,
                rule.left_context,
                rule.right_context,
                word_initial=rule.word_initial,
                word_final=rule.word_final,
                env_prosodic=rule.environment_prosodic_anchor,
                phoneme_classes=self.phoneme_classes,
                allow_word_boundary=False,
            )
        return True

    def _apply_vowel_harmony(
        self,
        rule: ParsedForwardRule,
        segments: tuple[str, ...],
        prosody: ProsodicWordStructure,
        analysis: FormAnalysis | None,
        form_id: str,
        *,
        opaque_plus: frozenset[int] | None = None,
        syllable_grammar: SyllableGrammar | None = None,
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

        # Split into opaque `+`-delimited domains when respecting compound boundaries.
        eff_opaque = (
            opaque_plus
            if opaque_plus is not None
            else self._opaque_plus_indices(
                segments,
                rule.respect_compound_boundary,
                syllable_grammar=syllable_grammar,
            )
        )
        domains: list[tuple[int, int]] = []
        start = 0
        for idx, _tok in enumerate(segments):
            if idx in eff_opaque:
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
                    if not self._matches_token(
                        target_matcher,
                        out[curr_idx],
                        prosody,
                        curr_idx,
                        respect_compound_boundary=rule.respect_compound_boundary,
                        opaque_plus=eff_opaque,
                        syllable_grammar=syllable_grammar,
                    ):
                        continue
                    if (
                        rule.environment_prosodic_anchor != "any"
                        and not self._matches_prosodic(
                            rule.environment_prosodic_anchor,
                            prosody,
                            curr_idx,
                            respect_compound_boundary=rule.respect_compound_boundary,
                            opaque_plus=eff_opaque,
                            syllable_grammar=syllable_grammar,
                        )
                    ):
                        continue
                    rep = self._materialize_replacement(rule, (out[curr_idx],))
                    if len(rep) != 1 or rep[0] == out[curr_idx]:
                        continue
                    if trigger_matcher is not None:
                        triggered = False
                        for scan_pos in range(pos - 1, -1, -1):
                            prev_idx = vowel_indices[scan_pos]
                            if self._matches_token(
                                trigger_matcher,
                                out[prev_idx],
                                prosody,
                                prev_idx,
                                respect_compound_boundary=rule.respect_compound_boundary,
                                opaque_plus=eff_opaque,
                                syllable_grammar=syllable_grammar,
                            ):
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
                    if not self._matches_token(
                        target_matcher,
                        out[curr_idx],
                        prosody,
                        curr_idx,
                        respect_compound_boundary=rule.respect_compound_boundary,
                        opaque_plus=eff_opaque,
                        syllable_grammar=syllable_grammar,
                    ):
                        continue
                    if (
                        rule.environment_prosodic_anchor != "any"
                        and not self._matches_prosodic(
                            rule.environment_prosodic_anchor,
                            prosody,
                            curr_idx,
                            respect_compound_boundary=rule.respect_compound_boundary,
                            opaque_plus=eff_opaque,
                            syllable_grammar=syllable_grammar,
                        )
                    ):
                        continue
                    rep = self._materialize_replacement(rule, (out[curr_idx],))
                    if len(rep) != 1 or rep[0] == out[curr_idx]:
                        continue
                    if trigger_matcher is not None:
                        triggered = False
                        for scan_pos in range(pos + 1, len(vowel_indices)):
                            next_idx = vowel_indices[scan_pos]
                            if self._matches_token(
                                trigger_matcher,
                                out[next_idx],
                                prosody,
                                next_idx,
                                respect_compound_boundary=rule.respect_compound_boundary,
                                opaque_plus=eff_opaque,
                                syllable_grammar=syllable_grammar,
                            ):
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

    class _class_or_instance_method:
        """Allow calling tone-inspection helpers on either an engine instance or the class."""

        def __init__(self, func: Any) -> None:
            self._func = func

        def __get__(self, instance: Any, owner: Any = None) -> Any:
            return functools.partial(self._func, instance)

    @_class_or_instance_method
    def _matcher_targets_tone(
        self: ForwardRuleEngine | None,
        matcher: ForwardTokenMatcher,
    ) -> bool:
        if matcher.kind == "class" and matcher.class_id is not None:
            if matcher.class_id == "TONE":
                return True
            if self is not None and matcher.class_id in self.phoneme_classes:
                if any(
                    is_tone_token(tok)
                    for tok in self.phoneme_classes[matcher.class_id]
                ):
                    return True
        if any(is_tone_token(lit) for lit in matcher.literals):
            return True
        if matcher.feature_predicates and any(
            "high_tone" in fp or "hitone" in fp for fp in matcher.feature_predicates
        ):
            return True
        return False

    @_class_or_instance_method
    def _rule_targets_explicit_tone(
        self: ForwardRuleEngine | None,
        rule: ParsedForwardRule,
    ) -> bool:
        check_m = (
            self._matcher_targets_tone
            if self is not None
            else ForwardRuleEngine._matcher_targets_tone
        )
        return any(check_m(m) for m in rule.targets)

    @_class_or_instance_method
    def _rule_replaces_explicit_tone(
        self: ForwardRuleEngine | None,
        rule: ParsedForwardRule,
    ) -> bool:
        del self
        for atom in rule.replacements:
            if atom.literal is not None and is_tone_token(atom.literal):
                return True
            if atom.set_map and any(
                is_tone_token(rhs_val) for _lhs, rhs_val in atom.set_map
            ):
                return True
            if atom.feature_deltas and any(
                "high_tone" in fd or "hitone" in fd for fd in atom.feature_deltas
            ):
                return True
        return False

    @_class_or_instance_method
    def _rule_references_explicit_tone(
        self: ForwardRuleEngine | None,
        rule: ParsedForwardRule,
    ) -> bool:
        check_m = (
            self._matcher_targets_tone
            if self is not None
            else ForwardRuleEngine._matcher_targets_tone
        )
        if any(check_m(m) for m in rule.targets):
            return True
        if ForwardRuleEngine._rule_replaces_explicit_tone(rule):
            return True
        return any(check_m(m) for m in (*rule.left_context, *rule.right_context))

    @staticmethod
    def _evolve_tone_inventory_for_register_split(
        parent_tone_map: Mapping[str, str],
        rule: ParsedForwardRule,
        *,
        checked_tone_categories: Sequence[str] | None = None,
    ) -> dict[str, str]:
        """Compute post-split tone inventory for ``REGISTROGENESIS_ONSET`` with split maps.

        Preserves category keys structurally matching SynthPhylo's ``_resolve_target``
        (``{cat}1`` / ``{cat}2`` when ``split_h != split_l``, keeping ``cat: h`` when
        unsplit, checking ``<chao>@checked`` first for checked categories, and falling
        back to Chao-keyed evolution for raw Chao keys or already-split ``1``/``2``
        categories when they split further). Guarantees ``set(evolved.values())`` retains
        all split outputs and unsplit parent tones.
        """
        if not (rule.tone_split_high or rule.tone_split_low):
            return dict(parent_tone_map)

        split_h = dict(rule.tone_split_high)
        split_l = dict(rule.tone_split_low)

        unqualified_lhs_chao: set[str] = set()
        all_rhs_chao: list[str] = []
        seen_rhs: set[str] = set()
        for lhs, rhs in (*rule.tone_split_high, *rule.tone_split_low):
            if "@" not in lhs and lhs not in _GAP_TOKENS and is_chao_tone_token(lhs):
                unqualified_lhs_chao.add(lhs)
            if rhs not in _GAP_TOKENS and is_chao_tone_token(rhs) and rhs not in seen_rhs:
                all_rhs_chao.append(rhs)
                seen_rhs.add(rhs)

        parent_vals = {v for v in parent_tone_map.values() if is_chao_tone_token(v)}
        dropped_lhs_chao = unqualified_lhs_chao - seen_rhs
        if seen_rhs <= parent_vals and not (dropped_lhs_chao & parent_vals):
            return dict(parent_tone_map)

        explicit_checked_cats: set[str] = (
            {str(c).strip() for c in checked_tone_categories if str(c).strip()}
            if checked_tone_categories
            else set()
        )

        def _lookup_split_val(
            smap: Mapping[str, str],
            old_chao: str,
            *,
            is_chk: bool,
        ) -> tuple[bool, str | None]:
            if is_chk and f"{old_chao}@checked" in smap:
                raw = smap[f"{old_chao}@checked"]
            elif (not is_chk) and f"{old_chao}@smooth" in smap:
                raw = smap[f"{old_chao}@smooth"]
            elif old_chao in smap:
                raw = smap[old_chao]
            else:
                return False, old_chao
            if raw in _GAP_TOKENS or not is_chao_tone_token(raw):
                return True, None
            return True, raw

        evolved: dict[str, str] = {}
        parent_had_checked = False
        for cat, chao in parent_tone_map.items():
            if not is_chao_tone_token(chao):
                continue
            is_chk = (cat in explicit_checked_cats) or _is_checked_tone_category_name(cat)
            if is_chk:
                parent_had_checked = True

            # Plain Chao-keyed maps (e.g. from Chao sequences) stay on the Chao-keyed path.
            if is_chao_tone_token(cat):
                if chao not in unqualified_lhs_chao or (
                    split_h.get(chao, chao) == chao and split_l.get(chao, chao) == chao
                ):
                    evolved[cat] = chao
                continue

            found_h, h_val = _lookup_split_val(split_h, chao, is_chk=is_chk)
            found_l, l_val = _lookup_split_val(split_l, chao, is_chk=is_chk)

            if not found_h and not found_l:
                evolved[cat] = chao
                continue

            already_split_key = len(cat) >= 2 and cat[-1] in ("1", "2")
            if already_split_key:
                # Preserve unchanged / uniformly shifted already-split keys; fall back to
                # the Chao-keyed path below if an already-split key splits further.
                if h_val is not None and h_val == l_val:
                    evolved.setdefault(cat, h_val)
                continue

            if h_val is not None and l_val is not None:
                if h_val != l_val:
                    evolved[f"{cat}1"] = h_val
                    evolved[f"{cat}2"] = l_val
                else:
                    evolved[cat] = h_val
            elif h_val is not None:
                evolved[cat] = h_val
            elif l_val is not None:
                evolved[cat] = l_val

        # If a category-keyed parent lacked checked categories (e.g. SIMPLE -> COMPLEX
        # split introducing checked tones via Ø@checked), emit D1/D2 (or D) structurally.
        parent_has_cat_keys = any(not is_chao_tone_token(k) for k in parent_tone_map)
        if (
            parent_has_cat_keys
            and not parent_had_checked
            and ("Ø@checked" in split_h or "Ø@checked" in split_l)
        ):
            raw_dh = split_h.get("Ø@checked")
            raw_dl = split_l.get("Ø@checked")
            dh = (
                raw_dh
                if (raw_dh and raw_dh not in _GAP_TOKENS and is_chao_tone_token(raw_dh))
                else None
            )
            dl = (
                raw_dl
                if (raw_dl and raw_dl not in _GAP_TOKENS and is_chao_tone_token(raw_dl))
                else None
            )
            if dh and dl:
                if dh != dl:
                    evolved.setdefault("D1", dh)
                    evolved.setdefault("D2", dl)
                else:
                    evolved.setdefault("D", dh)
            elif dh:
                evolved.setdefault("D", dh)
            elif dl:
                evolved.setdefault("D", dl)

        existing_vals = set(evolved.values())
        for rhs_chao in all_rhs_chao:
            if rhs_chao not in existing_vals:
                evolved[rhs_chao] = rhs_chao
                existing_vals.add(rhs_chao)
        return evolved

    @staticmethod
    def _evolve_tone_constraint_config_for_register_split(
        cfg: ToneConstraintConfig | None,
        parent_tone_map: Mapping[str, str],
        evolved_tone_map: Mapping[str, str],
        rule: ParsedForwardRule,
    ) -> ToneConstraintConfig | None:
        """Derive a fresh post-split ``ToneConstraintConfig`` via ``dataclasses.replace``.

        Replaces stale pre-split checked-tone fields rather than mutating ``cfg`` in
        place or taking a union with pre-split Chao values that could collide with newly
        created smooth tones.
        """
        if cfg is None or not (rule.tone_split_high or rule.tone_split_low):
            return cfg
        if cfg.tone_regime == "atonal" or cfg.tone_domain == "none":
            return cfg

        # If cfg already references strictly post-split checked categories absent from
        # parent_tone_map, preserve it untouched (idempotent on already post-split cfg).
        if cfg.checked_tone_categories and all(
            c in evolved_tone_map and c not in parent_tone_map
            for c in cfg.checked_tone_categories
        ):
            return cfg

        split_h = dict(rule.tone_split_high)
        split_l = dict(rule.tone_split_low)

        if dict(evolved_tone_map) == dict(parent_tone_map):
            cfg_cats = cfg.checked_tone_categories or ()
            has_stale_cat = any(
                c not in evolved_tone_map
                and (f"{c}1" in evolved_tone_map or f"{c}2" in evolved_tone_map)
                for c in cfg_cats
            )
            parent_is_chao_keyed = bool(parent_tone_map) and all(
                is_chao_tone_token(k) for k in parent_tone_map
            )
            has_stale_chao = False
            if parent_is_chao_keyed:
                cur_chk_set = set(cfg.checked_chao_tones)
                for old_ch in cfg.checked_chao_tones:
                    h_ch = ForwardRuleEngine._resolve_tone_split_target(
                        split_h, old_ch, is_checked=True
                    )
                    l_ch = ForwardRuleEngine._resolve_tone_split_target(
                        split_l, old_ch, is_checked=True
                    )
                    targets = {t for t in (h_ch, l_ch) if t and is_chao_tone_token(t)}
                    if targets and not (targets <= cur_chk_set):
                        has_stale_chao = True
                        break
                if not has_stale_chao and cfg.checked_opening_chao_map:
                    for old_src, old_dst in cfg.checked_opening_chao_map.items():
                        h_src = ForwardRuleEngine._resolve_tone_split_target(
                            split_h, old_src, is_checked=True
                        )
                        h_dst = ForwardRuleEngine._resolve_tone_split_target(
                            split_h, old_dst, is_checked=False
                        )
                        l_src = ForwardRuleEngine._resolve_tone_split_target(
                            split_l, old_src, is_checked=True
                        )
                        l_dst = ForwardRuleEngine._resolve_tone_split_target(
                            split_l, old_dst, is_checked=False
                        )
                        if (
                            (
                                h_src
                                and h_dst
                                and cfg.checked_opening_chao_map.get(h_src) != h_dst
                            )
                            or (
                                l_src
                                and l_dst
                                and cfg.checked_opening_chao_map.get(l_src) != l_dst
                            )
                        ):
                            has_stale_chao = True
                            break
            if not has_stale_cat and not has_stale_chao:
                return cfg

        # 1. Replace checked_tone_categories (D -> D1, D2 when split; keep D if unsplit).
        new_checked_cats: tuple[str, ...] | None
        if cfg.checked_tone_categories is None:
            new_checked_cats = None
        elif cfg.checked_tone_categories:
            evolved_cats: list[str] = []
            seen_c: set[str] = set()
            for cat in cfg.checked_tone_categories:
                split_found = [
                    c for c in (f"{cat}1", f"{cat}2") if c in evolved_tone_map
                ]
                if split_found:
                    for c in split_found:
                        if c not in seen_c:
                            evolved_cats.append(c)
                            seen_c.add(c)
                elif cat in evolved_tone_map:
                    if cat not in seen_c:
                        evolved_cats.append(cat)
                        seen_c.add(cat)
                elif cat not in parent_tone_map:
                    if cat not in seen_c:
                        evolved_cats.append(cat)
                        seen_c.add(cat)
            new_checked_cats = tuple(evolved_cats)
        else:
            parent_had_chk = any(
                _is_checked_tone_category_name(c) for c in parent_tone_map
            )
            newly_added_chk = tuple(
                c
                for c in evolved_tone_map
                if _is_checked_tone_category_name(c) and c not in parent_tone_map
            )
            new_checked_cats = (
                newly_added_chk if (not parent_had_chk and newly_added_chk) else ()
            )

        eff_checked_set: set[str] = (
            set(new_checked_cats)
            if new_checked_cats is not None
            else {c for c in evolved_tone_map if _is_checked_tone_category_name(c)}
        )

        # 2. Replace checked_opening_map ({D: A} -> {D1: A1, D2: A2} when split;
        #    {D: A} -> {D: A1} if D stays unsplit while A splits).
        new_opening_map: dict[str, str] = {}
        evolved_has_cat_keys = any(not is_chao_tone_token(k) for k in evolved_tone_map)
        for src_cat, dst_cat in cfg.checked_opening_map.items():
            src_splits = [
                reg for reg in ("1", "2") if f"{src_cat}{reg}" in evolved_tone_map
            ]
            if src_splits:
                for reg in src_splits:
                    new_src = f"{src_cat}{reg}"
                    new_dst: str | None = None
                    for cand_dst in (
                        f"{dst_cat}{reg}",
                        dst_cat,
                        f"{dst_cat}1",
                        f"{dst_cat}2",
                    ):
                        if (
                            cand_dst in evolved_tone_map
                            and cand_dst not in eff_checked_set
                        ):
                            new_dst = cand_dst
                            break
                    if new_dst is not None:
                        new_opening_map[new_src] = new_dst
            elif src_cat in evolved_tone_map:
                new_dst_u: str | None = None
                for cand_dst in (dst_cat, f"{dst_cat}1", f"{dst_cat}2"):
                    if cand_dst in evolved_tone_map and cand_dst not in eff_checked_set:
                        new_dst_u = cand_dst
                        break
                if new_dst_u is not None:
                    new_opening_map[src_cat] = new_dst_u
            elif not evolved_has_cat_keys and src_cat not in parent_tone_map:
                new_opening_map[src_cat] = dst_cat

        # 3. Replace checked_chao_tones (never union with stale pre-split Chao tones).
        new_checked_chao_list: list[str] = []
        seen_chk_chao: set[str] = set()
        for cat, chao in evolved_tone_map.items():
            if (
                cat in eff_checked_set
                and is_chao_tone_token(chao)
                and chao not in seen_chk_chao
            ):
                new_checked_chao_list.append(chao)
                seen_chk_chao.add(chao)
        if not new_checked_chao_list and cfg.checked_chao_tones and not evolved_has_cat_keys:
            for old_ch in cfg.checked_chao_tones:
                for smap in (split_h, split_l):
                    mapped = ForwardRuleEngine._resolve_tone_split_target(
                        smap, old_ch, is_checked=True
                    )
                    if (
                        mapped
                        and is_chao_tone_token(mapped)
                        and mapped not in seen_chk_chao
                    ):
                        new_checked_chao_list.append(mapped)
                        seen_chk_chao.add(mapped)
        new_checked_chao = tuple(new_checked_chao_list)

        # 4. Replace checked_opening_chao_map (never union with stale pre-split mappings).
        new_opening_chao: dict[str, str] = {}
        for src_cat, dst_cat in new_opening_map.items():
            if src_cat in evolved_tone_map and dst_cat in evolved_tone_map:
                src_ch = evolved_tone_map[src_cat]
                dst_ch = evolved_tone_map[dst_cat]
                if is_chao_tone_token(src_ch) and is_chao_tone_token(dst_ch):
                    new_opening_chao[src_ch] = dst_ch
        if (
            not new_opening_chao
            and cfg.checked_opening_chao_map
            and (not evolved_has_cat_keys or not cfg.checked_opening_map)
        ):
            for old_src_ch, old_dst_ch in cfg.checked_opening_chao_map.items():
                for smap in (split_h, split_l):
                    m_src = ForwardRuleEngine._resolve_tone_split_target(
                        smap, old_src_ch, is_checked=True
                    )
                    m_dst = ForwardRuleEngine._resolve_tone_split_target(
                        smap, old_dst_ch, is_checked=False
                    )
                    if (
                        m_src
                        and m_dst
                        and is_chao_tone_token(m_src)
                        and is_chao_tone_token(m_dst)
                    ):
                        new_opening_chao[m_src] = m_dst

        return dataclasses.replace(
            cfg,
            checked_tone_categories=new_checked_cats,
            checked_opening_map=new_opening_map,
            checked_chao_tones=new_checked_chao,
            checked_opening_chao_map=new_opening_chao,
        )

    @staticmethod
    def _resolve_tone_split_target(
        split_map: Mapping[str, str],
        old_chao: str | None,
        *,
        is_checked: bool,
    ) -> str | None:
        """Resolve register split mapping for ``(old_chao, is_checked)`` (``'Ø'`` -> ``None``)."""
        old_key = old_chao if old_chao is not None else "Ø"
        raw_out: str | None = None
        if is_checked and f"{old_key}@checked" in split_map:
            raw_out = split_map[f"{old_key}@checked"]
        elif (not is_checked) and f"{old_key}@smooth" in split_map:
            raw_out = split_map[f"{old_key}@smooth"]
        elif old_key in split_map:
            raw_out = split_map[old_key]
        else:
            return old_chao
        if raw_out in _GAP_TOKENS:
            return None
        return raw_out

    def _apply_prosodic_coupled(
        self,
        rule: ParsedForwardRule,
        segments: tuple[str, ...],
        prosody: ProsodicWordStructure,
        analysis: FormAnalysis | None,
        form_id: str,
        *,
        syllable_grammar: SyllableGrammar | None = None,
        tone_inventory: Sequence[str] | Mapping[str, str] | None = None,
        tone_constraint_config: ToneConstraintConfig | None = None,
        active_stress_policy: str | None = None,
    ) -> ForwardFormStep:
        """Execute ``TONOGENESIS_CODA`` or ``REGISTROGENESIS_ONSET`` syllable-by-syllable."""
        eff_grammar = (
            syllable_grammar
            if syllable_grammar is not None
            else DEFAULT_SYLLABLE_GRAMMAR
        )
        cfg = tone_constraint_config
        eff_affix_policy = rule.affix_tone_policy or (
            cfg.affix_tone_policy if cfg is not None else None
        )
        has_tone_split = bool(rule.tone_split_high or rule.tone_split_low)

        # Autosegmental Chao path for:
        # 1) REGISTROGENESIS_ONSET with explicit TONE_SPLIT_H / TONE_SPLIT_L maps, OR
        # 2) TONOGENESIS_CODA with Chao tone + (AFFIX_TONE:=toneless or tone_constraint_config).
        use_autoseg_reg = (
            rule.operation == ForwardRuleOperation.REGISTROGENESIS_ONSET
            and has_tone_split
        )
        use_autoseg_tono = (
            rule.operation == ForwardRuleOperation.TONOGENESIS_CODA
            and rule.coupled_tone_value is not None
            and is_chao_tone_token(rule.coupled_tone_value)
            and (eff_affix_policy is not None or cfg is not None)
        )

        orig_opaque_plus = self._opaque_plus_indices(
            segments,
            rule.respect_compound_boundary,
            syllable_grammar=eff_grammar,
        )

        if use_autoseg_reg or use_autoseg_tono:
            (
                bare_segs,
                orig_of_bare,
                docked_chao,
                was_checked,
                _had_tone_after,
                bare_prosody,
            ) = extract_nucleus_docked_tones(segments, prosody)
            bare_opaque_plus = frozenset(
                b_idx
                for b_idx, o_idx in enumerate(orig_of_bare)
                if o_idx in orig_opaque_plus
            )

            parent_tone_map = self._resolve_active_tone_map(
                tone_inventory=tone_inventory,
                fallback_streams=(
                    segments,
                    (rule.coupled_tone_value,) if rule.coupled_tone_value else None,
                    tuple(v for _, v in rule.tone_split_high if is_chao_tone_token(v)),
                    tuple(v for _, v in rule.tone_split_low if is_chao_tone_token(v)),
                ),
            )
            active_tone_map = parent_tone_map
            eff_cfg = cfg
            if use_autoseg_reg:
                active_tone_map = self._evolve_tone_inventory_for_register_split(
                    parent_tone_map,
                    rule,
                    checked_tone_categories=(
                        cfg.checked_tone_categories if cfg is not None else None
                    ),
                )
                eff_cfg = self._evolve_tone_constraint_config_for_register_split(
                    cfg,
                    parent_tone_map,
                    active_tone_map,
                    rule,
                )
            stress_is_pos = bool(
                active_stress_policy
                and active_stress_policy.strip().lower() in _DETERMINISTIC_STRESS_POLICIES
            )
            affix_roles = identify_affix_token_roles(
                bare_segs,
                docked_tone_by_idx=docked_chao,
                analysis=analysis,
                orig_idx_of_bare=orig_of_bare,
                respect_compound_boundary=rule.respect_compound_boundary,
                stress_is_positional=stress_is_pos,
                syllable_grammar=eff_grammar,
            )
            equipollent = (
                is_equipollent_syllable_tone_system(eff_cfg.tone_domain, active_tone_map)
                if eff_cfg is not None
                else False
            )
            minor_nuc_indices: set[int] = set()
            if eff_cfg is not None and eff_cfg.minor_presyllable_neutral and not equipollent:
                for dom_syls, dom_has_stress in _group_syllables_by_domain(
                    bare_segs, bare_prosody, eff_grammar
                ):
                    dlen = len(dom_syls)
                    for spos, dsyl in enumerate(dom_syls):
                        if dsyl.nucleus_indices and _is_reduced_minor_presyllable(
                            dsyl,
                            dlen,
                            spos,
                            bare_segs,
                            domain_has_explicit_stress=dom_has_stress,
                            minor_presyllable_neutral=True,
                        ):
                            minor_nuc_indices.add(dsyl.nucleus_indices[0])

            bare_spans: list[tuple[int, int, tuple[str, ...]]] = []
            new_chao_by_bare: dict[int, str] = dict(docked_chao)
            target_matcher = rule.targets[0]
            split_h = dict(rule.tone_split_high)
            split_l = dict(rule.tone_split_low)
            any_trigger_matched = False

            for syl in bare_prosody.syllables:
                nuc_idx = syl.nucleus_indices[0] if syl.nucleus_indices else None
                is_affix_syl = (
                    eff_affix_policy == "toneless"
                    and nuc_idx is not None
                    and nuc_idx in affix_roles
                )
                is_minor_syl = nuc_idx is not None and nuc_idx in minor_nuc_indices

                if use_autoseg_tono:
                    matched_indices: list[int] = []
                    for idx in reversed(syl.coda_indices):
                        if self._matches_token(
                            target_matcher,
                            bare_segs[idx],
                            bare_prosody,
                            idx,
                            respect_compound_boundary=rule.respect_compound_boundary,
                            opaque_plus=bare_opaque_plus,
                            syllable_grammar=eff_grammar,
                        ) and self._environment_matches(
                            rule,
                            bare_segs,
                            bare_prosody,
                            idx,
                            idx + 1,
                            opaque_plus=bare_opaque_plus,
                            syllable_grammar=eff_grammar,
                        ):
                            matched_indices.append(idx)
                            break
                    if not matched_indices:
                        continue
                    any_trigger_matched = True
                    for m_idx in matched_indices:
                        rep = self._materialize_replacement(rule, (bare_segs[m_idx],))
                        if rep != (bare_segs[m_idx],):
                            bare_spans.append((m_idx, m_idx + 1, rep))
                    if (
                        not is_affix_syl
                        and not is_minor_syl
                        and nuc_idx is not None
                        and rule.coupled_tone_value is not None
                    ):
                        new_chao_by_bare[nuc_idx] = rule.coupled_tone_value
                else:
                    # REGISTROGENESIS_ONSET with TONE_SPLIT_H / TONE_SPLIT_L
                    matched_voiced: list[int] = []
                    has_implosive = False
                    for idx in syl.onset_indices:
                        if is_implosive_token(bare_segs[idx]):
                            has_implosive = True
                            continue
                        if self._matches_token(
                            target_matcher,
                            bare_segs[idx],
                            bare_prosody,
                            idx,
                            respect_compound_boundary=rule.respect_compound_boundary,
                            opaque_plus=bare_opaque_plus,
                            syllable_grammar=eff_grammar,
                        ) and self._environment_matches(
                            rule,
                            bare_segs,
                            bare_prosody,
                            idx,
                            idx + 1,
                            opaque_plus=bare_opaque_plus,
                            syllable_grammar=eff_grammar,
                        ):
                            matched_voiced.append(idx)

                    is_low_register = False
                    if matched_voiced:
                        is_low_register = True
                    elif has_implosive:
                        is_low_register = False
                    elif syl.onset_indices:
                        fv0 = parse_bipa_segment(bare_segs[syl.onset_indices[0]]).features
                        if fv0["sonorant"] == "+" and fv0["voice"] == "+":
                            is_low_register = rule.sonorant_register == "low"

                    for m_idx in matched_voiced:
                        rep = self._materialize_replacement(rule, (bare_segs[m_idx],))
                        if rep != (bare_segs[m_idx],):
                            bare_spans.append((m_idx, m_idx + 1, rep))
                            any_trigger_matched = True

                    if is_affix_syl or is_minor_syl or nuc_idx is None:
                        if is_affix_syl and nuc_idx is not None:
                            new_chao_by_bare.pop(nuc_idx, None)
                        continue

                    old_chao = docked_chao.get(nuc_idx)
                    coda_toks = [bare_segs[i] for i in syl.coda_indices]
                    syl_chk = is_checked_syllable_tokens(coda_toks)
                    smap = split_l if is_low_register else split_h
                    mapped_chao = self._resolve_tone_split_target(
                        smap, old_chao, is_checked=syl_chk
                    )
                    if mapped_chao != old_chao:
                        any_trigger_matched = True
                    if mapped_chao is None:
                        new_chao_by_bare.pop(nuc_idx, None)
                    else:
                        new_chao_by_bare[nuc_idx] = mapped_chao

            if not any_trigger_matched and not bare_spans:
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

            bare_spans.sort(key=lambda sp: (sp[0], sp[1]))
            non_ov_bare: list[tuple[int, int, tuple[str, ...]]] = []
            chk_c = 0
            for sp in bare_spans:
                if sp[0] < chk_c:
                    continue
                non_ov_bare.append(sp)
                chk_c = sp[1]

            orphaned_dashes = self._find_orphaned_affix_boundary_indices(
                bare_segs, non_ov_bare
            )
            if orphaned_dashes:
                for d_idx in orphaned_dashes:
                    non_ov_bare.append((d_idx, d_idx + 1, ()))
                non_ov_bare.sort(key=lambda sp: (sp[0], sp[1]))

            bare_out_list: list[str] = []
            kept_bare_to_out: dict[int, int] = {}
            unchanged_orig_to_bare_out: list[tuple[int, int]] = []
            cursor = 0
            for bs, be, rep_toks in non_ov_bare:
                for k in range(cursor, bs):
                    out_k = len(bare_out_list)
                    bare_out_list.append(bare_segs[k])
                    kept_bare_to_out[k] = out_k
                    unchanged_orig_to_bare_out.append((orig_of_bare[k], out_k))
                out_start = len(bare_out_list)
                bare_out_list.extend(rep_toks)
                if be - bs == 1 and len(rep_toks) == 1:
                    kept_bare_to_out[bs] = out_start
                cursor = be
            for k in range(cursor, len(bare_segs)):
                out_k = len(bare_out_list)
                bare_out_list.append(bare_segs[k])
                kept_bare_to_out[k] = out_k
                unchanged_orig_to_bare_out.append((orig_of_bare[k], out_k))

            bare_out = tuple(bare_out_list)
            if not any(t not in MORPHOLOGICAL_BOUNDARY_TOKENS for t in bare_out):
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

            if (
                active_stress_policy in _DETERMINISTIC_STRESS_POLICIES
                and bare_out != bare_segs
                and not self._rule_explicitly_targets_stress(rule)
            ):
                bare_out = self._apply_stress_policy_to_segments(
                    bare_out,
                    active_stress_policy,
                    respect_compound_boundary=rule.respect_compound_boundary,
                    syllable_grammar=eff_grammar,
                )

            # Project tones onto bare_out indices.
            tones_out: dict[int, tuple[str | None, str]] = {}
            was_chk_out: dict[int, bool] = {}
            for old_b, chao_val in new_chao_by_bare.items():
                if old_b in kept_bare_to_out:
                    new_b = kept_bare_to_out[old_b]
                    was_chk_out[new_b] = was_checked.get(old_b, False)
                    tones_out[new_b] = (None, chao_val)

            if eff_cfg is not None:
                aff_roles_out = identify_affix_token_roles(
                    bare_out,
                    docked_tone_by_idx=tones_out,
                    respect_compound_boundary=rule.respect_compound_boundary,
                    stress_is_positional=stress_is_pos,
                    syllable_grammar=eff_grammar,
                )
                tones_out = reconcile_and_constrain_tones(
                    bare_out,
                    tones_out,
                    was_checked_by_nuc=was_chk_out,
                    tone_map=active_tone_map,
                    config=eff_cfg,
                    syllable_grammar=eff_grammar,
                    affix_roles=aff_roles_out,
                    stress_is_positional=stress_is_pos,
                )

            final_chao_map = {nid: ch for nid, (_, ch) in tones_out.items()}
            out_tuple = serialize_bare_with_docked_tones(
                bare_out, final_chao_map, syllable_grammar=eff_grammar
            )

            if out_tuple == segments:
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
                    explanation=f"{rule.operation.value}: form unchanged",
                )

            # Map bare_out indices to final out_tuple indices for anchored MatchLocations.
            out_idx_of_bare_out: list[int] = []
            for o_idx, tok in enumerate(out_tuple):
                if not is_chao_tone_token(tok):
                    out_idx_of_bare_out.append(o_idx)
            unchanged_anchors = [
                (orig_i, out_idx_of_bare_out[b_out_i])
                for orig_i, b_out_i in unchanged_orig_to_bare_out
                if b_out_i < len(out_idx_of_bare_out)
                and segments[orig_i] == out_tuple[out_idx_of_bare_out[b_out_i]]
            ]
            locs = build_anchored_match_locations(segments, out_tuple, unchanged_anchors)
            remapped = analysis
            if analysis is not None:
                fr = FormRuleResult(
                    form_id=form_id,
                    input_segments=segments,
                    output_segments=out_tuple,
                    status=ApplicationStatus.APPLIED,
                    locations=locs,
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
                locations=locs,
                applied=True,
                remapped_analysis=remapped,
                explanation=f"{rule.operation.value} applied on {len(locs)} edit site(s)",
            )

        edits: list[tuple[int, int, tuple[str, ...], str]] = []
        target_matcher = rule.targets[0]

        for syl in prosody.syllables:
            if rule.operation == ForwardRuleOperation.TONOGENESIS_CODA:
                candidate_indices = syl.coda_indices
                matched_indices: list[int] = []
                # Scan codas right-to-left matching SynthPhylo's apply_coda_tonogenesis_to_form.
                for idx in reversed(candidate_indices):
                    if self._matches_token(
                        target_matcher,
                        segments[idx],
                        prosody,
                        idx,
                        respect_compound_boundary=rule.respect_compound_boundary,
                        opaque_plus=orig_opaque_plus,
                        syllable_grammar=eff_grammar,
                    ) and self._environment_matches(
                        rule,
                        segments,
                        prosody,
                        idx,
                        idx + 1,
                        opaque_plus=orig_opaque_plus,
                        syllable_grammar=eff_grammar,
                    ):
                        matched_indices.append(idx)
                        break
            else:
                candidate_indices = syl.onset_indices
                matched_indices = [
                    idx
                    for idx in candidate_indices
                    if self._matches_token(
                        target_matcher,
                        segments[idx],
                        prosody,
                        idx,
                        respect_compound_boundary=rule.respect_compound_boundary,
                        opaque_plus=orig_opaque_plus,
                        syllable_grammar=eff_grammar,
                    )
                    and self._environment_matches(
                        rule,
                        segments,
                        prosody,
                        idx,
                        idx + 1,
                        opaque_plus=orig_opaque_plus,
                        syllable_grammar=eff_grammar,
                    )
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
        """Compute primary (``ˈ``) and compound secondary (``ˌ``) stress per prosodic domain.

        - ``"lexical"`` is a safe no-op returning ``segments`` untouched.
        - ``"none"`` safely strips stress marks without assigning new stress.
        - ``"*_polysyllabic"`` policies strip stress on monosyllabic words (< 2 total
          syllables across domains) and apply the base policy on polysyllables (>= 2
          syllables), matching real-world CLDF/fieldwork IPA conventions where
          monosyllables leave stress unmarked.
        - Splits domains matching SynthPhylo ``_domain_spans_from_parts``: on ``+`` when
          ``respect_compound_boundary and grammar.compound_boundary_opaque`` (default True)
          and on ``-`` when ``not grammar.affix_boundary_transparent`` (default True).
        - Across multiple domains (compounds), assigns primary ``ˈ`` to the head domain
          (rightmost for ``"final"`` / ``"final_polysyllabic"``, leftmost otherwise) and
          secondary ``ˌ`` to the rest.
        """
        policy_norm = policy.strip().lower()
        if policy_norm == "lexical":
            return tuple(segments)
        if policy_norm not in _ALL_STRESS_POLICIES:
            raise ValueError(
                f"Unsupported stress policy {policy!r}; expected one of {sorted(_ALL_STRESS_POLICIES)}"
            )
        polysyllabic_only = policy_norm.endswith("_polysyllabic")
        base_policy = (
            policy_norm[: -len("_polysyllabic")] if polysyllabic_only else policy_norm
        )

        gram = syllable_grammar if syllable_grammar is not None else DEFAULT_SYLLABLE_GRAMMAR
        opaque_plus = (
            opaque_compound_boundary_indices(
                segments,
                require_syllabic_members=gram.require_syllabic_compound_members,
            )
            if (respect_compound_boundary and gram.compound_boundary_opaque)
            else frozenset()
        )
        split_dash = not gram.affix_boundary_transparent

        domains: list[tuple[int, int]] = []
        start = 0
        for idx, tok in enumerate(segments):
            if (idx in opaque_plus) or (tok == "-" and split_dash):
                if idx > start:
                    domains.append((start, idx))
                start = idx + 1
        if start < len(segments):
            domains.append((start, len(segments)))

        out = list(segments)
        domain_syllables: list[list[Any]] = []
        for dom_lo, dom_hi in domains:
            # 1. Strip existing ˈ/ˌ from all tokens in this prosodic domain.
            for idx in range(dom_lo, dom_hi):
                if out[idx] not in MORPHOLOGICAL_BOUNDARY_TOKENS:
                    cleaned = strip_stress_marks(out[idx])
                    if cleaned:
                        out[idx] = cleaned

            if base_policy == "none":
                continue

            # 2. Syllabify transparently across any non-splitting boundaries inside the domain.
            dom_non_boundary = [
                idx
                for idx in range(dom_lo, dom_hi)
                if out[idx] not in MORPHOLOGICAL_BOUNDARY_TOKENS
            ]
            if not dom_non_boundary:
                domain_syllables.append([])
                continue
            syls = _syllabify_domain(
                dom_non_boundary,
                out,
                start_syl_index=0,
                domain_has_explicit_stress=True,
                syllable_grammar=gram,
            )
            domain_syllables.append(list(syls))

        if base_policy == "none":
            return tuple(out)

        if polysyllabic_only and sum(len(s) for s in domain_syllables) < 2:
            return tuple(out)

        stressed_nuclei_in_order: list[int] = []
        for syls in domain_syllables:
            num_syls = len(syls)
            if num_syls == 0:
                continue

            if base_policy == "initial":
                target_syl = syls[0]
            elif base_policy == "final":
                target_syl = syls[-1]
            elif base_policy == "penultimate":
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
                stressed_nuclei_in_order.append(target_syl.nucleus_indices[0])

        if stressed_nuclei_in_order:
            primary_nuc_idx = (
                stressed_nuclei_in_order[-1]
                if base_policy == "final"
                else stressed_nuclei_in_order[0]
            )
            for nuc_idx in stressed_nuclei_in_order:
                mark = (
                    PRIMARY_STRESS_MARK
                    if nuc_idx == primary_nuc_idx
                    else SECONDARY_STRESS_MARK
                )
                out[nuc_idx] = apply_stress_mark(out[nuc_idx], mark)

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

    def _apply_segmental_with_autosegmental_tones(
        self,
        rule: ParsedForwardRule,
        segments: tuple[str, ...],
        prosody: ProsodicWordStructure,
        analysis: FormAnalysis | None,
        form_id: str,
        *,
        syllable_grammar: SyllableGrammar,
        tone_inventory: Sequence[str] | Mapping[str, str] | None = None,
        tone_constraint_config: ToneConstraintConfig | None = None,
        active_stress_policy: str | None = None,
    ) -> ForwardFormStep:
        """Execute segmental rules on Chao-toned forms with nucleus-docked tone tracking.

        Guarantees:
        - Docked tones ride with their vowel nuclei across ``SUBSTITUTE``, ``DELETE``,
          ``EPENTHESIS``, ``COALESCE``, ``SPLIT``, ``METATHESIS``,
          ``COMPENSATORY_LENGTHENING``, and ``VOWEL_HARMONY``.
        - ``DELETE`` of a tone-bearing vowel redocks its floating tone within the same
          ``+``-domain (default ``"left"`` even when ``tone_constraint_config is None``).
        - When ``tone_constraint_config`` is provided, newly created vowels dock defaults
          in equipollent omnisyllabic systems and all 4 SynthPhylo intraword passes
          (checked reopening/licensing, minor ``Cə-`` presyllable neutrality, crowding
          simplification, and ``sandhi_regime`` / ``WORD_CULMINATIVE``) execute post-rule.
        - Serializes each tone cleanly post-coda (never crossing ``-``/``+``) and builds
          exact anchored ``MatchLocation``s for lossless ``FormAnalysis`` remapping.
        """
        (
            bare_segs,
            orig_of_bare,
            docked_chao,
            was_checked,
            had_tone_after_bare,
            bare_prosody,
        ) = extract_nucleus_docked_tones(segments, prosody)
        orig_opaque_plus = self._opaque_plus_indices(
            segments,
            rule.respect_compound_boundary,
            syllable_grammar=syllable_grammar,
        )
        bare_opaque_plus = frozenset(
            b_idx
            for b_idx, o_idx in enumerate(orig_of_bare)
            if o_idx in orig_opaque_plus
        )

        cfg = tone_constraint_config
        rule_tones = (rule.coupled_tone_value,) if rule.coupled_tone_value else None
        active_tone_map = self._resolve_active_tone_map(
            tone_inventory=tone_inventory,
            fallback_streams=(segments, rule_tones),
        )
        tones_before_by_bare: dict[int, tuple[str | None, str]] = {
            b_idx: (
                infer_tone_category(
                    chao,
                    is_checked=was_checked.get(b_idx, False),
                    tone_map=active_tone_map,
                    checked_tone_categories=(
                        cfg.checked_tone_categories if cfg is not None else None
                    ),
                    tone_regime=(cfg.tone_regime if cfg is not None else None),
                    checked_opening_map=(
                        cfg.checked_opening_map if cfg is not None else None
                    ),
                ),
                chao,
            )
            for b_idx, chao in docked_chao.items()
        }

        bare_spans: list[tuple[int, int, tuple[str, ...]]] = []
        status = ApplicationStatus.APPLIED
        explanation = f"{rule.operation.value} applied"

        # 1. Execute the segmental rule cleanly on bare_segs / bare_prosody.
        if (
            rule.operation == ForwardRuleOperation.VOWEL_HARMONY
            or rule.tier == ProsodicTier.VOWEL
        ) and self._context_has_no_consonant_matchers(rule):
            vh_step = self._apply_vowel_harmony(
                rule,
                bare_segs,
                bare_prosody,
                None,
                form_id,
                opaque_plus=bare_opaque_plus,
                syllable_grammar=syllable_grammar,
            )
            if not vh_step.applied:
                return ForwardFormStep(
                    rule_id=rule.rule_id,
                    operation=rule.operation,
                    dsl=rule.dsl,
                    input_segments=segments,
                    output_segments=segments,
                    status=vh_step.status,
                    locations=(),
                    applied=False,
                    remapped_analysis=analysis,
                    explanation=vh_step.explanation,
                )
            for loc in vh_step.locations:
                bare_spans.append(
                    (
                        loc.start_token,
                        loc.end_token,
                        (vh_step.output_segments[loc.start_token],),
                    )
                )
            explanation = vh_step.explanation
        elif rule.operation == ForwardRuleOperation.EPENTHESIS:
            inserted = self._materialize_replacement(rule, ())
            raw_sites: list[int] = []
            for pos in range(len(bare_segs) + 1):
                if self._environment_matches(
                    rule,
                    bare_segs,
                    bare_prosody,
                    pos,
                    pos,
                    opaque_plus=bare_opaque_plus,
                    syllable_grammar=syllable_grammar,
                ):
                    raw_sites.append(pos)
            insert_sites: list[int] = []
            for pos in raw_sites:
                if insert_sites and all(
                    self._is_transparent_boundary(bare_segs, k, bare_opaque_plus)
                    for k in range(insert_sites[-1], pos)
                ):
                    continue
                insert_sites.append(pos)
            if not insert_sites:
                return ForwardFormStep(
                    rule_id=rule.rule_id,
                    operation=rule.operation,
                    dsl=rule.dsl,
                    input_segments=segments,
                    output_segments=segments,
                    status=ApplicationStatus.CONTEXT_MISMATCH,
                    locations=(),
                    applied=False,
                    remapped_analysis=analysis,
                    explanation="epenthesis environment did not match",
                )
            for pos in insert_sites:
                bare_spans.append((pos, pos, inserted))
            explanation = (
                f"epenthesis inserted {list(inserted)} at {len(insert_sites)} position(s)"
            )
        else:
            is_coalesce_or_cl = rule.operation in {
                ForwardRuleOperation.COALESCE,
                ForwardRuleOperation.COMPENSATORY_LENGTHENING,
            }
            target_hits = 0
            idx = 0
            while idx < len(bare_segs):
                found = self._find_target_span(
                    rule,
                    bare_segs,
                    bare_prosody,
                    idx,
                    skip_intervening_tones=False,
                    opaque_plus=bare_opaque_plus,
                    syllable_grammar=syllable_grammar,
                )
                if found is None:
                    idx += 1
                    continue
                span_end, matched_tokens = found
                # Mirror SynthPhylo `coal_is_v`: never coalesce across an intervening
                # input tone boundary when the output is non-syllabic (e.g. C + C -> C).
                # Consonant-only METATHESIS swaps coda/onset slots across a syllable-final
                # tone without moving any vowel nucleus, so nucleus-docked tones stay intact.
                has_internal_tone = any(
                    k in had_tone_after_bare for k in range(idx, span_end - 1)
                )
                is_consonant_metathesis = (
                    rule.operation == ForwardRuleOperation.METATHESIS
                    and not any(is_vowel_segment(t) for t in matched_tokens)
                )
                rep: tuple[str, ...] | None = None
                output_is_syllabic = False
                if has_internal_tone and not is_consonant_metathesis:
                    if not (
                        is_coalesce_or_cl
                        and len(rule.targets) >= 2
                        and is_vowel_segment(bare_segs[idx])
                    ):
                        idx += 1
                        continue
                    rep = self._materialize_replacement(rule, matched_tokens)
                    output_is_syllabic = any(is_vowel_segment(tok) for tok in rep)
                    if not output_is_syllabic:
                        idx += 1
                        continue

                target_hits += 1
                if self._environment_matches(
                    rule,
                    bare_segs,
                    bare_prosody,
                    idx,
                    span_end,
                    opaque_plus=bare_opaque_plus,
                    syllable_grammar=syllable_grammar,
                ):
                    if rep is None:
                        rep = self._materialize_replacement(rule, matched_tokens)
                    if (
                        rule.operation == ForwardRuleOperation.COMPENSATORY_LENGTHENING
                        and len(rule.targets) == 2
                        and len(rep) == 1
                        and any(
                            self._is_transparent_boundary(bare_segs, k, bare_opaque_plus)
                            for k in range(idx, span_end)
                        )
                    ):
                        _, dom_end = self._compound_domain_bounds(
                            bare_segs,
                            idx,
                            rule.respect_compound_boundary,
                            opaque_plus=bare_opaque_plus,
                            syllable_grammar=syllable_grammar,
                        )
                        affix_continues = False
                        for k in range(span_end, dom_end):
                            if bare_segs[k] in MORPHOLOGICAL_BOUNDARY_TOKENS:
                                break
                            affix_continues = True
                            break
                        if affix_continues:
                            if rep != (bare_segs[idx],):
                                bare_spans.append((idx, idx + 1, rep))
                            bare_spans.append((span_end - 1, span_end, ()))
                        else:
                            bare_spans.append((idx, span_end, rep))
                    else:
                        if rep != bare_segs[idx:span_end]:
                            bare_spans.append((idx, span_end, rep))
                    idx = span_end
                else:
                    idx += 1

            if target_hits == 0:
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
                    explanation="target absent",
                )
            if not bare_spans:
                return ForwardFormStep(
                    rule_id=rule.rule_id,
                    operation=rule.operation,
                    dsl=rule.dsl,
                    input_segments=segments,
                    output_segments=segments,
                    status=ApplicationStatus.CONTEXT_MISMATCH,
                    locations=(),
                    applied=False,
                    remapped_analysis=analysis,
                    explanation="target present but environment mismatched or change was vacuous",
                )

            orphaned_dashes = self._find_orphaned_affix_boundary_indices(
                bare_segs, bare_spans
            )
            if orphaned_dashes:
                for d_idx in orphaned_dashes:
                    bare_spans.append((d_idx, d_idx + 1, ()))
                bare_spans.sort(key=lambda sp: (sp[0], sp[1]))

        # 2. Apply bare_spans to produce bare_out, stress re-docking, and tone projection.
        bare_spans.sort(key=lambda sp: (sp[0], sp[1]))
        explicit_stress_target = self._rule_explicitly_targets_stress(rule)
        deleted_stress_sites: list[tuple[int, int, str]] = []
        bare_out_list: list[str] = []
        kept_before_to_after: dict[int, int] = {}
        deleted_before_indices: set[int] = set()
        coalesced_out_tones: dict[int, tuple[str | None, str]] = {}
        was_checked_out: dict[int, bool] = {}
        new_vowel_out_indices: set[int] = set()
        unchanged_orig_to_bare_out: list[tuple[int, int]] = []
        non_zero_atoms = [a for a in rule.replacements if a.kind != "zero"]

        cursor = 0
        for bs, be, rep_toks in bare_spans:
            for k in range(cursor, bs):
                out_k = len(bare_out_list)
                bare_out_list.append(bare_segs[k])
                kept_before_to_after[k] = out_k
                was_checked_out[out_k] = was_checked.get(k, False)
                unchanged_orig_to_bare_out.append((orig_of_bare[k], out_k))

            out_start = len(bare_out_list)
            if not rep_toks and not explicit_stress_target:
                del_stress = self._extract_span_stress(bare_segs[bs:be])
                if del_stress:
                    dom_idx = sum(1 for k in bare_opaque_plus if k < bs)
                    deleted_stress_sites.append((dom_idx, out_start, del_stress))

            bare_out_list.extend(rep_toks)
            rep_len = len(rep_toks)
            span_len = be - bs

            if span_len == 0:
                # EPENTHESIS
                for j, tok in enumerate(rep_toks):
                    if is_vowel_segment(tok):
                        new_vowel_out_indices.add(out_start + j)
            elif rep_len == 0:
                # DELETE (or orphaned '-')
                for k in range(bs, be):
                    deleted_before_indices.add(k)
            elif span_len >= 2 and rep_len == 1:
                # COALESCE / COMPENSATORY_LENGTHENING
                span_toned_vowels = [
                    (k, tones_before_by_bare[k])
                    for k in range(bs, be)
                    if k in tones_before_by_bare
                ]
                if is_vowel_segment(rep_toks[0]):
                    if len(span_toned_vowels) == 1:
                        src_k, src_entry = span_toned_vowels[0]
                        kept_before_to_after[src_k] = out_start
                        was_checked_out[out_start] = was_checked.get(src_k, False)
                    elif len(span_toned_vowels) >= 2:
                        merged_chao = span_toned_vowels[0][1][1]
                        for _, (_, next_chao) in span_toned_vowels[1:]:
                            merged_chao = merge_coalesced_tones(
                                merged_chao,
                                next_chao,
                                tone_map=active_tone_map,
                                max_targets=(
                                    cfg.max_targets_per_tbu if cfg is not None else None
                                ),
                            )
                        coalesced_out_tones[out_start] = (None, merged_chao)
                        was_checked_out[out_start] = was_checked.get(
                            span_toned_vowels[-1][0], False
                        )
                    elif not any(is_vowel_segment(bare_segs[k]) for k in range(bs, be)):
                        new_vowel_out_indices.add(out_start)
                else:
                    for k, _ in span_toned_vowels:
                        deleted_before_indices.add(k)
            elif span_len == 1 and rep_len >= 2:
                # SPLIT
                old_is_v = is_vowel_segment(bare_segs[bs])
                v_positions = [j for j, tok in enumerate(rep_toks) if is_vowel_segment(tok)]
                if v_positions:
                    first_v_out = out_start + v_positions[0]
                    if bs in tones_before_by_bare:
                        kept_before_to_after[bs] = first_v_out
                        was_checked_out[first_v_out] = was_checked.get(bs, False)
                    if not old_is_v:
                        new_vowel_out_indices.add(first_v_out)
                    for extra_j in v_positions[1:]:
                        new_vowel_out_indices.add(out_start + extra_j)
                elif bs in tones_before_by_bare:
                    deleted_before_indices.add(bs)
            elif (
                rule.operation == ForwardRuleOperation.METATHESIS
                and len(non_zero_atoms) == rep_len
                and all(
                    a.kind in {"backref", "backref_delta"} and a.backref_index is not None
                    for a in non_zero_atoms
                )
            ):
                # Indexed METATHESIS (\2 \1)
                non_bnd_span = [
                    k
                    for k in range(bs, be)
                    if bare_segs[k] not in MORPHOLOGICAL_BOUNDARY_TOKENS
                ]
                mapped_src: set[int] = set()
                for j, atom in enumerate(non_zero_atoms):
                    ref_i = (atom.backref_index or 1) - 1
                    if 0 <= ref_i < len(non_bnd_span):
                        src_k = non_bnd_span[ref_i]
                        kept_before_to_after[src_k] = out_start + j
                        was_checked_out[out_start + j] = was_checked.get(src_k, False)
                        mapped_src.add(src_k)
                for k in range(bs, be):
                    if k not in mapped_src and k in tones_before_by_bare:
                        deleted_before_indices.add(k)
            else:
                # General SUBSTITUTE / literal metathesis / VOWEL_HARMONY
                in_v_idxs = [k for k in range(bs, be) if is_vowel_segment(bare_segs[k])]
                out_v_idxs = [
                    out_start + j for j, tok in enumerate(rep_toks) if is_vowel_segment(tok)
                ]
                for in_v, out_v in zip(in_v_idxs, out_v_idxs):
                    kept_before_to_after[in_v] = out_v
                    was_checked_out[out_v] = was_checked.get(in_v, False)
                for extra_in_v in in_v_idxs[len(out_v_idxs) :]:
                    deleted_before_indices.add(extra_in_v)
                for extra_out_v in out_v_idxs[len(in_v_idxs) :]:
                    new_vowel_out_indices.add(extra_out_v)

            cursor = be

        for k in range(cursor, len(bare_segs)):
            out_k = len(bare_out_list)
            bare_out_list.append(bare_segs[k])
            kept_before_to_after[k] = out_k
            was_checked_out[out_k] = was_checked.get(k, False)
            unchanged_orig_to_bare_out.append((orig_of_bare[k], out_k))

        # Re-dock primary/secondary stress when DELETE removes a stress-bearing token.
        # Map pre-deletion opaque `+` indices onto `bare_out_list` via `kept_before_to_after`
        # so deleting a compound stem's sole vowel never shifts `dom_idx` mid-rule.
        if deleted_stress_sites:
            out_opaque_plus = frozenset(
                kept_before_to_after[k]
                for k in bare_opaque_plus
                if k in kept_before_to_after
            )
            out_domains: list[tuple[int, int]] = []
            d_start = 0
            for pos_i in range(len(bare_out_list)):
                if pos_i in out_opaque_plus:
                    out_domains.append((d_start, pos_i))
                    d_start = pos_i + 1
            out_domains.append((d_start, len(bare_out_list)))
            for dom_idx, del_out_pos, del_stress in deleted_stress_sites:
                if dom_idx < 0 or dom_idx >= len(out_domains):
                    continue
                d_lo, d_hi = out_domains[dom_idx]
                if any(has_stress_mark(bare_out_list[k]) for k in range(d_lo, d_hi)):
                    continue
                left_vowels = [
                    k
                    for k in range(d_lo, min(del_out_pos, d_hi))
                    if is_vowel_segment(bare_out_list[k])
                ]
                right_vowels = [
                    k
                    for k in range(max(d_lo, del_out_pos), d_hi)
                    if is_vowel_segment(bare_out_list[k])
                ]
                dock_idx = (
                    left_vowels[-1]
                    if left_vowels
                    else (right_vowels[0] if right_vowels else None)
                )
                if dock_idx is not None:
                    bare_out_list[dock_idx] = apply_stress_mark(
                        bare_out_list[dock_idx], del_stress
                    )

        bare_out = tuple(bare_out_list)

        # WOULD_EMPTY_FORM guard.
        if not any(tok not in MORPHOLOGICAL_BOUNDARY_TOKENS for tok in bare_out):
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
                explanation=(
                    "rule matched, but applying it would empty the stem; "
                    "form carried through unchanged (WOULD_EMPTY_FORM)"
                ),
            )

        # Resync deterministic stress on bare_out BEFORE tone constraints (matching SynthPhylo).
        if (
            active_stress_policy in _DETERMINISTIC_STRESS_POLICIES
            and bare_out != bare_segs
            and not explicit_stress_target
        ):
            bare_out = self._apply_stress_policy_to_segments(
                bare_out,
                active_stress_policy,
                respect_compound_boundary=rule.respect_compound_boundary,
                syllable_grammar=syllable_grammar,
            )

        # 3. Resolve floating tones on vowel deletion + merge coalesced tones.
        tones_after = resolve_floating_tones_for_bare_deletion(
            bare_segs,
            bare_out,
            kept_before_to_after,
            frozenset(deleted_before_indices),
            tones_before_by_bare,
            tone_map=active_tone_map,
            config=cfg,
            syllable_grammar=syllable_grammar,
            respect_compound_boundary=rule.respect_compound_boundary,
        )
        tones_after.update(coalesced_out_tones)

        # 4. Dock defaults on new nuclei & run 4-pass intraword constraints when config supplied.
        if cfg is not None:
            stress_is_pos = bool(
                active_stress_policy
                and active_stress_policy.strip().lower() in _DETERMINISTIC_STRESS_POLICIES
            )
            aff_roles_out = identify_affix_token_roles(
                bare_out,
                docked_tone_by_idx=tones_after,
                respect_compound_boundary=rule.respect_compound_boundary,
                stress_is_positional=stress_is_pos,
                syllable_grammar=syllable_grammar,
            )
            if new_vowel_out_indices:
                tones_after = dock_tones_on_new_nuclei(
                    bare_out,
                    new_vowel_out_indices,
                    tones_after,
                    tone_map=active_tone_map,
                    config=cfg,
                    syllable_grammar=syllable_grammar,
                    affix_roles=aff_roles_out,
                )
            tones_after = reconcile_and_constrain_tones(
                bare_out,
                tones_after,
                was_checked_by_nuc=was_checked_out,
                tone_map=active_tone_map,
                config=cfg,
                syllable_grammar=syllable_grammar,
                affix_roles=aff_roles_out,
                stress_is_positional=stress_is_pos,
            )

        # Preserve fused-morph tone boundaries (e.g. `r w e ¹⁵ l` where a fused suffix
        # consonant `l` was already a coda of `e` in bare_segs yet input placed `¹⁵` before `l`).
        fused_breaks_bare: set[int] = set()
        if had_tone_after_bare and bare_segs:
            bare_unpinned = analyze_prosodic_word(
                bare_segs, syllable_grammar=syllable_grammar
            )
            for usyl in bare_unpinned.syllables:
                if usyl.nucleus_indices and usyl.coda_indices:
                    nuc_b = usyl.nucleus_indices[0]
                    max_coda_b = max(usyl.coda_indices)
                    for k in range(nuc_b, max_coda_b):
                        if k in had_tone_after_bare:
                            fused_breaks_bare.add(k)

        fused_breaks_out: frozenset[int] = frozenset(
            kept_before_to_after[k]
            for k in fused_breaks_bare
            if k in kept_before_to_after
            and (k + 1) in kept_before_to_after
            and kept_before_to_after[k + 1] == kept_before_to_after[k] + 1
        )

        final_chao_map = {nid: chao for nid, (_, chao) in tones_after.items()}
        out_tuple = serialize_bare_with_docked_tones(
            bare_out,
            final_chao_map,
            syllable_grammar=syllable_grammar,
            fused_morph_breaks_after=fused_breaks_out,
        )

        # 5. Build exact anchored MatchLocations & lossless FormAnalysis remap.
        out_idx_of_bare_out: list[int] = []
        for o_idx, tok in enumerate(out_tuple):
            if not is_chao_tone_token(tok):
                out_idx_of_bare_out.append(o_idx)
        unchanged_anchors = [
            (orig_i, out_idx_of_bare_out[b_out_i])
            for orig_i, b_out_i in unchanged_orig_to_bare_out
            if b_out_i < len(out_idx_of_bare_out)
            and segments[orig_i] == out_tuple[out_idx_of_bare_out[b_out_i]]
        ]
        locs_tuple = build_anchored_match_locations(segments, out_tuple, unchanged_anchors)

        remapped = analysis
        if analysis is not None:
            fr = FormRuleResult(
                form_id=form_id,
                input_segments=segments,
                output_segments=out_tuple,
                status=status,
                locations=locs_tuple,
                explanation=explanation,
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
            locations=locs_tuple,
            applied=True,
            remapped_analysis=remapped,
            explanation=f"{rule.operation.value} applied at {len(locs_tuple)} location(s)",
        )

    def apply_rule(
        self,
        rule: ParsedForwardRule,
        segments: Sequence[str],
        *,
        analysis: FormAnalysis | None = None,
        form_id: str = "form",
        syllable_grammar: SyllableGrammar | None = None,
        tone_inventory: Sequence[str] | Mapping[str, str] | None = None,
        tone_constraint_config: ToneConstraintConfig | Mapping[str, Any] | None = None,
        active_stress_policy: str | None = None,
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
        eff_tone_cfg = self._resolve_tone_constraint_config(tone_constraint_config)
        norm_stress_policy = (
            active_stress_policy.strip().lower()
            if isinstance(active_stress_policy, str) and active_stress_policy.strip()
            else None
        )

        if is_stress_shift_rule(rule):
            return self._apply_stress_shift(
                rule, segs, analysis, form_id, syllable_grammar=eff_grammar
            )

        prosody = analyze_prosodic_word(
            segs, form_id=form_id, syllable_grammar=eff_grammar
        )

        if rule.operation in {
            ForwardRuleOperation.TONOGENESIS_CODA,
            ForwardRuleOperation.REGISTROGENESIS_ONSET,
        }:
            return self._apply_prosodic_coupled(
                rule,
                segs,
                prosody,
                analysis,
                form_id,
                syllable_grammar=eff_grammar,
                tone_inventory=tone_inventory,
                tone_constraint_config=eff_tone_cfg,
                active_stress_policy=norm_stress_policy,
            )

        # Nucleus-docked autosegmental path ONLY when the input contains standalone Chao
        # tone tokens and the rule does not explicitly reference tone tokens in targets,
        # contexts, or replacements (zero overhead no-op on atonal forms and legacy tests).
        if any(
            is_chao_tone_token(tok) for tok in segs
        ) and not self._rule_references_explicit_tone(rule):
            return self._apply_segmental_with_autosegmental_tones(
                rule,
                segs,
                prosody,
                analysis,
                form_id,
                syllable_grammar=eff_grammar,
                tone_inventory=tone_inventory,
                tone_constraint_config=eff_tone_cfg,
                active_stress_policy=norm_stress_policy,
            )

        eff_opaque = self._opaque_plus_indices(
            segs,
            rule.respect_compound_boundary,
            syllable_grammar=eff_grammar,
        )

        if (
            rule.operation == ForwardRuleOperation.VOWEL_HARMONY
            or rule.tier == ProsodicTier.VOWEL
        ) and self._context_has_no_consonant_matchers(rule):
            return self._apply_vowel_harmony(
                rule,
                segs,
                prosody,
                analysis,
                form_id,
                opaque_plus=eff_opaque,
                syllable_grammar=eff_grammar,
            )

        # Zero-width EPENTHESIS.
        if rule.operation == ForwardRuleOperation.EPENTHESIS:
            inserted = self._materialize_replacement(rule, ())
            raw_sites: list[int] = []
            for pos in range(len(segs) + 1):
                if self._environment_matches(
                    rule,
                    segs,
                    prosody,
                    pos,
                    pos,
                    opaque_plus=eff_opaque,
                    syllable_grammar=eff_grammar,
                ):
                    raw_sites.append(pos)
            # Collapse consecutive zero-width sites straddling transparent `-`/sub-minimal `+`
            # boundary tokens or standalone tone tokens (which _environment_matches skips
            # unless the rule explicitly references tones).
            dedup_skip_tones = not self._rule_references_explicit_tone(rule)
            insert_sites: list[int] = []
            for pos in raw_sites:
                if insert_sites and all(
                    self._is_transparent_boundary(segs, k, eff_opaque)
                    or (dedup_skip_tones and is_tone_token(segs[k]))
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
            if (
                norm_stress_policy in _DETERMINISTIC_STRESS_POLICIES
                and out_tuple != segs
                and not self._rule_explicitly_targets_stress(rule)
            ):
                out_tuple = self._apply_stress_policy_to_segments(
                    out_tuple,
                    norm_stress_policy,
                    respect_compound_boundary=rule.respect_compound_boundary,
                    syllable_grammar=eff_grammar,
                )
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
        is_coalesce_or_cl = rule.operation in {
            ForwardRuleOperation.COALESCE,
            ForwardRuleOperation.COMPENSATORY_LENGTHENING,
        }
        explicit_tone_target = self._rule_targets_explicit_tone(rule)
        active_tone_map: dict[str, str] | None = None
        target_hits = 0
        applied_spans: list[tuple[int, int, tuple[str, ...]]] = []
        idx = 0
        while idx < len(segs):
            can_skip_tones = (
                is_coalesce_or_cl
                and not explicit_tone_target
                and len(rule.targets) >= 2
                and is_vowel_segment(segs[idx])
            )
            found = self._find_target_span(
                rule,
                segs,
                prosody,
                idx,
                skip_intervening_tones=can_skip_tones,
                opaque_plus=eff_opaque,
                syllable_grammar=eff_grammar,
            )
            if found is None:
                idx += 1
                continue
            span_end, matched_tokens = found
            internal_tone_indices = [
                k for k in range(idx, span_end) if is_tone_token(segs[k])
            ]
            rep: tuple[str, ...] | None = None
            output_is_syllabic = False
            if is_coalesce_or_cl and internal_tone_indices and not explicit_tone_target:
                # Mirror SynthPhylo `coal_is_v`: never skip/dock tone tokens when the
                # coalesced output is non-syllabic (e.g. V+C -> C or C+C -> C).
                rep = self._materialize_replacement(rule, matched_tokens)
                output_is_syllabic = any(is_vowel_segment(tok) for tok in rep)
                if not output_is_syllabic:
                    idx += 1
                    continue

            target_hits += 1
            if self._environment_matches(
                rule,
                segs,
                prosody,
                idx,
                span_end,
                opaque_plus=eff_opaque,
                syllable_grammar=eff_grammar,
            ):
                if rep is None:
                    rep = self._materialize_replacement(rule, matched_tokens)
                    output_is_syllabic = any(is_vowel_segment(tok) for tok in rep)

                all_targets_vowels = len(matched_tokens) >= 2 and all(
                    is_vowel_segment(tok) for tok in matched_tokens
                )
                if is_coalesce_or_cl and all_targets_vowels and output_is_syllabic:
                    # V + V -> V tonal coalescence / compensatory lengthening:
                    # merge docked syllable tones in temporal order and place the single
                    # resulting tone at the merged syllable's post-coda tone slot.
                    syl_right = prosody.syllable_for_index(span_end - 1)
                    right_tone_indices = tuple(
                        k
                        for k in (
                            syl_right.tone_indices if syl_right is not None else ()
                        )
                        if k >= span_end
                    )
                    t_right = (
                        "".join(segs[k] for k in right_tone_indices)
                        if right_tone_indices
                        else None
                    )
                    all_tones = [segs[k] for k in internal_tone_indices]
                    if t_right is not None:
                        all_tones.append(t_right)

                    if not all_tones:
                        if rep != segs[idx:span_end]:
                            applied_spans.append((idx, span_end, rep))
                        idx = span_end
                    else:
                        if len(all_tones) == 1:
                            merged_tone = all_tones[0]
                        else:
                            if active_tone_map is None:
                                rule_tones = (
                                    (rule.coupled_tone_value,)
                                    if rule.coupled_tone_value
                                    else None
                                )
                                active_tone_map = self._resolve_active_tone_map(
                                    tone_inventory=tone_inventory,
                                    fallback_streams=(segs, rule_tones),
                                )
                            merged_tone = all_tones[0]
                            for next_tone in all_tones[1:]:
                                merged_tone = merge_coalesced_tones(
                                    merged_tone,
                                    next_tone,
                                    tone_map=active_tone_map,
                                )

                        if right_tone_indices:
                            r_tone_start = right_tone_indices[0]
                            r_tone_end = right_tone_indices[-1] + 1
                            if r_tone_start == span_end:
                                rep_with_tone = (*rep, merged_tone)
                                if rep_with_tone != segs[idx:r_tone_end]:
                                    applied_spans.append(
                                        (idx, r_tone_end, rep_with_tone)
                                    )
                            else:
                                if rep != segs[idx:span_end]:
                                    applied_spans.append((idx, span_end, rep))
                                if segs[r_tone_start:r_tone_end] != (merged_tone,):
                                    applied_spans.append(
                                        (r_tone_start, r_tone_end, (merged_tone,))
                                    )
                            idx = r_tone_end
                        else:
                            # One-sided left tone only: place after any tautomorphemic coda
                            # of the second syllable (never crossing '-' or '+').
                            coda_insert_pos: int | None = None
                            if syl_right is not None and syl_right.coda_indices:
                                tauto_codas = [
                                    c_idx
                                    for c_idx in syl_right.coda_indices
                                    if c_idx >= span_end
                                    and all(
                                        segs[p] not in MORPHOLOGICAL_BOUNDARY_TOKENS
                                        for p in range(span_end, c_idx + 1)
                                    )
                                ]
                                if tauto_codas:
                                    coda_insert_pos = max(tauto_codas) + 1
                            if coda_insert_pos is not None:
                                applied_spans.append((idx, span_end, rep))
                                applied_spans.append(
                                    (coda_insert_pos, coda_insert_pos, (merged_tone,))
                                )
                                idx = coda_insert_pos
                            else:
                                rep_with_tone = (*rep, merged_tone)
                                if rep_with_tone != segs[idx:span_end]:
                                    applied_spans.append(
                                        (idx, span_end, rep_with_tone)
                                    )
                                idx = span_end
                # Preserve internal '-' on COMPENSATORY_LENGTHENING when the affix
                # after the deleted coda still retains segmental tokens (mirroring
                # SynthPhylo boundary retention), while allowing orphaned '-' cleanup
                # to drop it when the affix is emptied (e.g. `j e a - n -> j e aː`).
                elif (
                    rule.operation == ForwardRuleOperation.COMPENSATORY_LENGTHENING
                    and len(rule.targets) == 2
                    and len(rep) == 1
                    and any(
                        self._is_transparent_boundary(segs, k, eff_opaque)
                        for k in range(idx, span_end)
                    )
                ):
                    _, dom_end = self._compound_domain_bounds(
                        segs,
                        idx,
                        rule.respect_compound_boundary,
                        opaque_plus=eff_opaque,
                        syllable_grammar=eff_grammar,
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
                        rep_with_tones = (
                            (*rep, *(segs[k] for k in internal_tone_indices))
                            if (internal_tone_indices and not explicit_tone_target)
                            else rep
                        )
                        applied_spans.append((idx, span_end, rep_with_tones))
                    idx = span_end
                elif (
                    is_coalesce_or_cl
                    and output_is_syllabic
                    and internal_tone_indices
                    and not explicit_tone_target
                ):
                    rep_with_tones = (*rep, *(segs[k] for k in internal_tone_indices))
                    if rep_with_tones != segs[idx:span_end]:
                        applied_spans.append((idx, span_end, rep_with_tones))
                    idx = span_end
                else:
                    if rep != segs[idx:span_end]:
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

        # When a non-autosegmental vowel-deleting rule (e.g. tone-conditioned `a > Ø / C _ ²²`)
        # deletes the sole vowel of a '+'-delimited domain (or leaves a pre-vocalic stranded tone
        # with no preceding vowel in its domain), clean or re-dock the stranded tone safely.
        if (
            rule.operation == ForwardRuleOperation.DELETE
            and not explicit_tone_target
            and not self._rule_replaces_explicit_tone(rule)
            and any(
                is_vowel_segment(segs[k])
                for s_t, e_t, r_t in applied_spans
                if not r_t
                for k in range(s_t, e_t)
            )
            and any(is_tone_token(tok) for tok in segs)
        ):
            deleted_indices = {
                k for s_t, e_t, r_t in applied_spans if not r_t for k in range(s_t, e_t)
            }
            # Split indices into opaque `+`-delimited domains.
            dom_ranges: list[tuple[int, int]] = []
            d_lo = 0
            for k in range(len(segs)):
                if k in eff_opaque:
                    dom_ranges.append((d_lo, k))
                    d_lo = k + 1
            dom_ranges.append((d_lo, len(segs)))

            extra_tone_spans: list[tuple[int, int, tuple[str, ...]]] = []
            for d_lo, d_hi in dom_ranges:
                dom_deleted_v = any(
                    k in deleted_indices and is_vowel_segment(segs[k])
                    for k in range(d_lo, d_hi)
                )
                if not dom_deleted_v:
                    continue
                surviving_vowels = [
                    k
                    for k in range(d_lo, d_hi)
                    if k not in deleted_indices and is_vowel_segment(segs[k])
                ]
                surviving_tones = [
                    k
                    for k in range(d_lo, d_hi)
                    if k not in deleted_indices and is_tone_token(segs[k])
                ]
                if not surviving_tones:
                    continue
                if not surviving_vowels:
                    # Vowelless domain: strip stranded standalone tones cleanly.
                    for t_idx in surviving_tones:
                        extra_tone_spans.append((t_idx, t_idx + 1, ()))
                else:
                    # Any surviving tone left before the first surviving vowel is stranded.
                    first_v = surviving_vowels[0]
                    pre_tones = [t_idx for t_idx in surviving_tones if t_idx < first_v]
                    if pre_tones:
                        for t_idx in pre_tones:
                            extra_tone_spans.append((t_idx, t_idx + 1, ()))
                        # If the first surviving syllable has no tone of its own, re-dock the
                        # rightmost stranded tone after that syllable's nucleus/coda.
                        first_syl = prosody.syllable_for_index(first_v)
                        first_syl_has_tone = bool(
                            first_syl is not None
                            and any(
                                tk not in deleted_indices
                                for tk in first_syl.tone_indices
                            )
                        )
                        if not first_syl_has_tone:
                            if first_syl is not None:
                                dock_pos = (
                                    max(
                                        k
                                        for k in (
                                            *first_syl.nucleus_indices,
                                            *first_syl.coda_indices,
                                        )
                                        if k not in deleted_indices
                                    )
                                    + 1
                                )
                            else:
                                dock_pos = first_v + 1
                            extra_tone_spans.append(
                                (dock_pos, dock_pos, (segs[pre_tones[-1]],))
                            )
            if extra_tone_spans:
                applied_spans.extend(extra_tone_spans)
                applied_spans.sort(key=lambda sp: (sp[0], sp[1]))

        explicit_stress_target = self._rule_explicitly_targets_stress(rule)
        deleted_stress_sites: list[tuple[int, int, str]] = []
        out_list: list[str] = []
        locs_list: list[MatchLocation] = []
        kept_before_to_after: dict[int, int] = {}
        cursor = 0
        for s_tok, e_tok, rep_toks in applied_spans:
            for k in range(cursor, s_tok):
                kept_before_to_after[k] = len(out_list)
                out_list.append(segs[k])
            if not rep_toks and not explicit_stress_target:
                del_stress = self._extract_span_stress(segs[s_tok:e_tok])
                if del_stress:
                    dom_idx = sum(1 for k in eff_opaque if k < s_tok)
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
        for k in range(cursor, len(segs)):
            kept_before_to_after[k] = len(out_list)
            out_list.append(segs[k])

        # Re-dock primary/secondary stress ˈ/ˌ when DELETE removes a stress-bearing token
        # so the domain never silently reverts to fake syllable-0 default stress (prefer
        # preceding vowel, else following vowel, strictly within the same pre-deletion domain).
        if deleted_stress_sites:
            out_opaque_plus = frozenset(
                kept_before_to_after[k]
                for k in eff_opaque
                if k in kept_before_to_after
            )
            out_domains: list[tuple[int, int]] = []
            d_start = 0
            for pos_i in range(len(out_list)):
                if pos_i in out_opaque_plus:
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

        if (
            norm_stress_policy in _DETERMINISTIC_STRESS_POLICIES
            and out_tuple != segs
            and not explicit_stress_target
        ):
            out_tuple = self._apply_stress_policy_to_segments(
                out_tuple,
                norm_stress_policy,
                respect_compound_boundary=rule.respect_compound_boundary,
                syllable_grammar=eff_grammar,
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
        tone_inventory: Sequence[str] | Mapping[str, str] | None = None,
        tone_constraint_config: ToneConstraintConfig | Mapping[str, Any] | None = None,
        source_forms: Iterable[Sequence[str]] | None = None,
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
        eff_tone_cfg = self._resolve_tone_constraint_config(tone_constraint_config)
        explicit_tone_inv = tone_inventory is not None or self.tone_inventory is not None
        if explicit_tone_inv:
            cur_tone_inv: dict[str, str] = self._resolve_active_tone_map(
                tone_inventory=tone_inventory
            )
        else:
            rule_tones = [
                r.coupled_tone_value for r in rules if r.coupled_tone_value
            ]
            split_tones = [
                v
                for r in rules
                for _, v in (*r.tone_split_high, *r.tone_split_low)
                if is_chao_tone_token(v)
            ]
            source_tokens = (
                [tok for form in source_forms for tok in form]
                if source_forms is not None
                else None
            )
            cur_tone_inv = self._resolve_active_tone_map(
                fallback_streams=(source_tokens, orig_segs, rule_tones, split_tones)
            )
        cur_stress_policy: str | None = (
            active_stress_policy.strip().lower()
            if active_stress_policy
            else None
        )
        if (
            cur_stress_policy in _DETERMINISTIC_STRESS_POLICIES
            and resync_weight_sensitive_stress
            and cur_segs
            and not any(has_stress_mark(tok) for tok in cur_segs)
        ):
            cur_segs = self._apply_stress_policy_to_segments(
                cur_segs,
                cur_stress_policy,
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
                    tone_inventory=cur_tone_inv,
                    tone_constraint_config=eff_tone_cfg,
                )
                if (
                    cur_stress_policy in _DETERMINISTIC_STRESS_POLICIES
                    and resync_weight_sensitive_stress
                    and cur_segs
                    and any(has_stress_mark(tok) for tok in cur_segs)
                ):
                    resynced = self._apply_stress_policy_to_segments(
                        cur_segs,
                        cur_stress_policy,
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
                    tone_inventory=cur_tone_inv,
                    tone_constraint_config=eff_tone_cfg,
                )
                steps.append(step)
                cur_segs = step.output_segments
                cur_analysis = step.remapped_analysis
                continue

            eff_step_stress = (
                cur_stress_policy
                if (
                    cur_stress_policy in _DETERMINISTIC_STRESS_POLICIES
                    and resync_weight_sensitive_stress
                )
                else None
            )
            step = self.apply_rule(
                rule,
                cur_segs,
                analysis=cur_analysis,
                form_id=parent_form_id or concept_id,
                syllable_grammar=cur_grammar,
                tone_inventory=cur_tone_inv,
                tone_constraint_config=eff_tone_cfg,
                active_stress_policy=eff_step_stress,
            )
            cur_segs = step.output_segments
            cur_analysis = step.remapped_analysis
            if (
                rule.operation == ForwardRuleOperation.REGISTROGENESIS_ONSET
                and (rule.tone_split_high or rule.tone_split_low)
            ):
                prev_tone_inv = cur_tone_inv
                cur_tone_inv = self._evolve_tone_inventory_for_register_split(
                    prev_tone_inv,
                    rule,
                    checked_tone_categories=(
                        eff_tone_cfg.checked_tone_categories
                        if eff_tone_cfg is not None
                        else None
                    ),
                )
                eff_tone_cfg = self._evolve_tone_constraint_config_for_register_split(
                    eff_tone_cfg,
                    prev_tone_inv,
                    cur_tone_inv,
                    rule,
                )
            elif not explicit_tone_inv and step.applied:
                for tok in cur_segs:
                    if is_chao_tone_token(tok):
                        cur_tone_inv.setdefault(tok, tok)
            if (
                eff_step_stress is not None
                and step.applied
                and step.output_segments != step.input_segments
                and not self._rule_explicitly_targets_stress(rule)
            ):
                resynced = self._apply_stress_policy_to_segments(
                    cur_segs,
                    eff_step_stress,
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
    "ToneConstraintConfig",
    "chao_to_targets",
    "format_chao_tone",
    "is_chao_tone_token",
    "is_stress_shift_dsl",
    "is_stress_shift_rule",
    "is_syllable_grammar_dsl",
    "is_syllable_grammar_rule",
    "merge_coalesced_tones",
    "normalize_tone_targets",
    "parse_chao_tone",
    "parse_forward_rule",
    "realize_tone_autosegment",
    "resolve_redocked_tone_category",
]
