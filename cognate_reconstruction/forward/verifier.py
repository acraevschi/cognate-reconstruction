"""Downward branch and whole-family forward derivation verifier + feeding/bleeding swap detector."""

from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, NoReturn

from cognate_reconstruction.forward.synthesizer import (
    ResolvedNodeForm,
    is_internal_proto_concept_clade_loan,
    resolve_node_forms,
    segments_match_target,
    stress_aware_feature_ned,
    taxon_has_explicit_stress,
)
from cognate_reconstruction.phonology.conservatism import _fisher_exact_2x2
from cognate_reconstruction.phonology.features import (
    STRESS_MARKS,
    apply_stress_mark,
    is_tone_token,
    is_vowel_segment,
    parse_bipa_segment,
    strip_stress_from_segment,
    strip_stress_from_segments,
    strip_stress_marks,
)
from cognate_reconstruction.phonology.prosody import (
    DEFAULT_SYLLABLE_GRAMMAR,
    SyllableGrammar,
    analyze_prosodic_word,
    normalize_stress_to_nucleus,
)
from cognate_reconstruction.phonology.tonal import (
    extract_nucleus_docked_tones,
    is_implosive_token,
)
from cognate_reconstruction.rules.forward_engine import (
    ForwardRuleEngine,
    is_stress_shift_rule,
    is_syllable_grammar_rule,
)
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.forward import (
    BranchDerivationItem,
    FamilyBranchRollup,
    ForwardRuleOperation,
    InteractionKind,
    LeafResidualAttribution,
    OrderingSwapDiagnostic,
    ParsedForwardRule,
    ProsodicTier,
    ResidualCluster,
    RuleApplicationStats,
    VerifyBranchDerivationResult,
    VerifyFamilyDerivationResult,
)
from cognate_reconstruction.schemas.rules import ApplicationStatus
from cognate_reconstruction.schemas.workspace import (
    OrderedSoundRule,
    filter_derivation_entries_exception_first,
)

if TYPE_CHECKING:
    from cognate_reconstruction.workspace.state import FamilyWorkspace


def _raise_tool_error(
    message: str,
    *,
    code: str,
    remediation: str | None = None,
) -> NoReturn:
    from cognate_reconstruction.agent.error_codes import ToolInputError

    raise ToolInputError(message, code=code, remediation=remediation)


def _collect_leveling_masks(
    workspace: FamilyWorkspace,
    node_ids: Sequence[str],
    extra_form_ids: frozenset[str] = frozenset(),
    extra_concept_ids: frozenset[str] = frozenset(),
) -> tuple[set[str], set[str]]:
    """Collect active executable ``MORPHOLOGICAL_LEVELING`` masks from snapshot + workspace."""
    form_ids = set(extra_form_ids)
    concept_ids = set(extra_concept_ids)
    snap = workspace.current_snapshot
    stored = getattr(workspace, "_node_anomalies", {})
    for nid in node_ids:
        proto = snap.node_proto_lexicons.get(nid)
        anomalies = (
            proto.anomalies
            if proto is not None and proto.anomalies
            else stored.get(nid, ())
        )
        for anomaly in anomalies:
            if getattr(anomaly, "exclude_from_sound_law_fit", False):
                if anomaly.form_id is not None:
                    form_ids.add(anomaly.form_id)
                elif anomaly.concept_id is not None:
                    concept_ids.add(anomaly.concept_id)
    return form_ids, concept_ids


def _compile_branch_rules(
    engine: ForwardRuleEngine,
    rules: Sequence[OrderedSoundRule],
) -> tuple[ParsedForwardRule, ...]:
    compiled: list[ParsedForwardRule] = []
    for r in rules:
        compiled.append(
            engine.parse(
                r.dsl,
                operation=r.operation,
                rule_id=r.rule_id,
                tier=r.tier,
                notes=r.notes,
            )
        )
    return tuple(compiled)


def _best_target_match(
    predicted: tuple[str, ...],
    targets: Sequence[ResolvedNodeForm],
    *,
    target_stress_transcribed: bool | None = None,
) -> tuple[ResolvedNodeForm, bool, bool, float]:
    """Pick the closest observed target form for a concept (handling synonyms)."""
    best: tuple[float, int, ResolvedNodeForm, bool, bool, float] | None = None
    for idx, form in enumerate(targets):
        exact, used_ambig = segments_match_target(
            predicted,
            form.segments,
            ambiguous_slots=form.ambiguous_slots,
            target_stress_transcribed=target_stress_transcribed,
        )
        ned = (
            0.0
            if exact
            else stress_aware_feature_ned(
                predicted,
                form.segments,
                target_stress_transcribed=target_stress_transcribed,
                ambiguous_slots_b=form.ambiguous_slots,
            )
        )
        key = (0.0 if exact else 1.0 + ned, idx)
        if best is None or key < (best[0], best[1]):
            best = (key[0], key[1], form, exact, used_ambig, ned)
    assert best is not None
    _, _, form, exact, used_ambig, ned = best
    return form, exact, used_ambig, round(ned, 6)


def _best_segmental_target_match(
    predicted: tuple[str, ...],
    targets: Sequence[ResolvedNodeForm],
) -> tuple[bool, float]:
    """Compare predicted vs observed purely segmentally (stripping tone tokens and stress marks)."""
    pred_seg = tuple(
        strip_stress_marks(tok) for tok in predicted if not is_tone_token(tok)
    )
    best_ned: float | None = None
    for form in targets:
        tgt_seg_list: list[str] = []
        tgt_ambig: dict[int, tuple[str, ...]] = {}
        for idx, tok in enumerate(form.segments):
            if is_tone_token(tok):
                continue
            new_idx = len(tgt_seg_list)
            tgt_seg_list.append(strip_stress_marks(tok))
            if idx in form.ambiguous_slots:
                cleaned_opts = tuple(
                    strip_stress_marks(opt)
                    for opt in form.ambiguous_slots[idx]
                    if not is_tone_token(opt)
                )
                if cleaned_opts:
                    tgt_ambig[new_idx] = cleaned_opts
        tgt_seg = tuple(tgt_seg_list)
        seg_exact, _ = segments_match_target(
            pred_seg,
            tgt_seg,
            ambiguous_slots=tgt_ambig,
            target_stress_transcribed=False,
        )
        if seg_exact:
            return True, 0.0
        ned = stress_aware_feature_ned(
            pred_seg,
            tgt_seg,
            target_stress_transcribed=False,
            ambiguous_slots_b=tgt_ambig,
        )
        if best_ned is None or ned < best_ned:
            best_ned = ned
    return False, round(best_ned if best_ned is not None else 0.0, 6)


def _evaluate_rule_sequence(
    engine: ForwardRuleEngine,
    parsed_rules: Sequence[ParsedForwardRule],
    paired_concepts: Sequence[tuple[str, ResolvedNodeForm, list[ResolvedNodeForm]]],
    *,
    leveling_form_ids: set[str],
    leveling_concept_ids: set[str],
    suspect_loan_form_ids: set[str] = frozenset(),  # type: ignore[assignment]
    target_stress_transcribed: bool | None = None,
) -> tuple[
    list[BranchDerivationItem],
    dict[str, int],
    dict[str, int],
    dict[str, int],
    dict[str, int],
    int,
    int,
    int,
    list[float],
    list[bool],
    list[bool],
    list[float],
]:
    """Run ``parsed_rules`` in order across ``paired_concepts`` and collect full metrics."""
    app_counts: dict[str, int] = {r.rule_id: 0 for r in parsed_rules}
    elig_counts: dict[str, int] = {r.rule_id: 0 for r in parsed_rules}
    target_present_counts: dict[str, int] = {r.rule_id: 0 for r in parsed_rules}
    empty_counts: dict[str, int] = {r.rule_id: 0 for r in parsed_rules}
    items: list[BranchDerivationItem] = []
    masked_count = 0
    stress_only_residual_count = 0
    tone_only_residual_count = 0
    stress_adj_neds: list[float] = []
    stress_only_flags: list[bool] = []
    pure_seg_exacts: list[bool] = []
    pure_seg_neds: list[float] = []

    for cid, parent_form, child_forms in paired_concepts:
        trace = engine.apply_cascade(
            parsed_rules,
            parent_form.segments,
            concept_id=cid,
            parent_form_id=parent_form.form_id,
        )
        applied_ids: list[str] = []
        step_trace: list[str] = ["".join(parent_form.segments)]
        for step in trace.steps:
            if step.status != ApplicationStatus.TARGET_ABSENT:
                target_present_counts[step.rule_id] += 1
            if step.status not in (
                ApplicationStatus.TARGET_ABSENT,
                ApplicationStatus.CONTEXT_MISMATCH,
                ApplicationStatus.ANCHOR_MISMATCH,
            ):
                elig_counts[step.rule_id] += 1
            if step.status == ApplicationStatus.WOULD_EMPTY_FORM:
                empty_counts[step.rule_id] += 1
            if step.applied:
                app_counts[step.rule_id] += 1
                applied_ids.append(step.rule_id)
                step_trace.append(f"{step.rule_id}:{''.join(step.output_segments)}")

        target_form, exact, used_ambig, ned = _best_target_match(
            trace.predicted_segments,
            child_forms,
            target_stress_transcribed=target_stress_transcribed,
        )
        is_masked = (
            target_form.form_id in leveling_form_ids
            or cid in leveling_concept_ids
        )
        is_suspect = target_form.form_id in suspect_loan_form_ids
        item_flags: tuple[str, ...] = ("[suspect-loan]",) if is_suspect else ()
        is_stress_only = False
        if is_masked:
            masked_count += 1
            # Executable MORPHOLOGICAL_LEVELING mask: excluded from sound-law residual fit.
            exact = True
            ned = 0.0
            stress_adj_ned = 0.0
            pure_seg_exact = True
            pure_seg_ned = 0.0
        else:
            stress_adj_ned = ned
            pred_has_stress = any(
                ch in tok for tok in trace.predicted_segments for ch in STRESS_MARKS
            )
            if (
                target_stress_transcribed is True
                and not exact
                and not pred_has_stress
            ):
                _seg_tf, seg_exact, _seg_ambig, seg_ned_val = _best_target_match(
                    trace.predicted_segments,
                    child_forms,
                    target_stress_transcribed=False,
                )
                if seg_exact:
                    stress_only_residual_count += 1
                    is_stress_only = True
                    stress_adj_ned = 0.0
                else:
                    stress_adj_ned = seg_ned_val
            if not exact and not is_stress_only:
                pred_no_tone = tuple(
                    tok for tok in trace.predicted_segments if not is_tone_token(tok)
                )
                pred_has_tone = len(pred_no_tone) != len(trace.predicted_segments)
                tone_match_stress_flag = (
                    target_stress_transcribed if pred_has_stress else False
                )
                for cf in child_forms:
                    cf_no_tone = tuple(
                        tok for tok in cf.segments if not is_tone_token(tok)
                    )
                    if not (pred_has_tone or len(cf_no_tone) != len(cf.segments)):
                        continue
                    t_exact, _t_ambig = segments_match_target(
                        pred_no_tone,
                        cf_no_tone,
                        target_stress_transcribed=tone_match_stress_flag,
                    )
                    if t_exact:
                        tone_only_residual_count += 1
                        break
            if exact or is_stress_only:
                pure_seg_exact = True
                pure_seg_ned = 0.0
            else:
                pure_seg_exact, pure_seg_ned = _best_segmental_target_match(
                    trace.predicted_segments,
                    child_forms,
                )
        stress_adj_neds.append(stress_adj_ned)
        stress_only_flags.append(is_stress_only)
        pure_seg_exacts.append(pure_seg_exact)
        pure_seg_neds.append(pure_seg_ned)

        items.append(
            BranchDerivationItem(
                concept_id=cid,
                child_form_id=target_form.form_id,
                parent_segments=parent_form.segments,
                predicted_segments=trace.predicted_segments,
                observed_segments=target_form.segments,
                exact_match=exact,
                ambiguous_slot_compatible=used_ambig,
                feature_ned=ned,
                leveling_masked=is_masked,
                suspect_loan=is_suspect,
                flags=item_flags,
                applied_rule_ids=tuple(applied_ids),
                step_trace=tuple(step_trace),
            )
        )
    return (
        items,
        app_counts,
        elig_counts,
        target_present_counts,
        empty_counts,
        masked_count,
        stress_only_residual_count,
        tone_only_residual_count,
        stress_adj_neds,
        stress_only_flags,
        pure_seg_exacts,
        pure_seg_neds,
    )


def _coarse_seg_env_class(tok: str) -> str:
    if tok == "#":
        return "#"
    return "V" if is_vowel_segment(tok) else "C"


def _detect_hoenigswald_unconditioned_split_warnings(
    engine: ForwardRuleEngine,
    parsed_rules: Sequence[ParsedForwardRule],
    unmasked_items: Sequence[BranchDerivationItem],
    *,
    parent_id: str,
    child_id: str,
    edge_key: str,
) -> list[str]:
    """Lint authored ``SUBSTITUTE`` rules causing Hoenigswald unconditioned-split clashes.

    Flags rules shifting ``y > x`` where observed forms in ``child_id`` simultaneously
    retain unchanged ``y`` in overlapping contexts, producing ``>= 3`` over-application
    clashes (predicted ``x`` vs observed ``y``) while helping fewer or comparable items.
    """
    if not parsed_rules or not unmasked_items:
        return []

    # Precompute per-step (cur_segs, after_segs) for every unmasked item.
    step_io_by_rule: list[list[tuple[tuple[str, ...], tuple[str, ...], BranchDerivationItem]]] = [
        [] for _ in range(len(parsed_rules))
    ]
    for it in unmasked_items:
        cur = it.parent_segments
        for idx, pr in enumerate(parsed_rules):
            step = engine.apply_rule(pr, cur, form_id=it.concept_id)
            if step.applied:
                step_io_by_rule[idx].append((cur, step.output_segments, it))
            cur = step.output_segments

    warnings: list[str] = []
    for idx, pr in enumerate(parsed_rules):
        if (
            pr.operation != ForwardRuleOperation.SUBSTITUTE
            or is_stress_shift_rule(pr)
            or is_syllable_grammar_rule(pr)
            or len(pr.targets) != 1
            or len(pr.replacements) != 1
        ):
            continue
        applied_rows = step_io_by_rule[idx]
        if len(applied_rows) < 3:
            continue

        is_unconditioned = (
            not pr.left_context
            and not pr.right_context
            and not pr.word_initial
            and not pr.word_final
            and pr.environment_prosodic_anchor == "any"
            and all(m.prosodic_slot == "any" for m in pr.targets)
        )

        over_counts: Counter[tuple[str, str]] = Counter()
        helped_counts: Counter[tuple[str, str]] = Counter()
        over_ctxs: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
        helped_ctxs: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)

        for cur_segs, after_segs, it in applied_rows:
            c_seg = [
                strip_stress_marks(t)
                for t in cur_segs
                if t not in MORPHOLOGICAL_BOUNDARY_TOKENS and not is_tone_token(t)
            ]
            a_seg = [
                strip_stress_marks(t)
                for t in after_segs
                if t not in MORPHOLOGICAL_BOUNDARY_TOKENS and not is_tone_token(t)
            ]
            p_seg = [
                strip_stress_marks(t)
                for t in it.predicted_segments
                if t not in MORPHOLOGICAL_BOUNDARY_TOKENS and not is_tone_token(t)
            ]
            o_seg = [
                strip_stress_marks(t)
                for t in it.observed_segments
                if t not in MORPHOLOGICAL_BOUNDARY_TOKENS and not is_tone_token(t)
            ]
            if not (len(c_seg) == len(a_seg) == len(p_seg) == len(o_seg)):
                continue
            n_seg = len(c_seg)
            for k in range(n_seg):
                y = c_seg[k]
                x = a_seg[k]
                if not y or not x or y == x:
                    continue
                l_cls = _coarse_seg_env_class(c_seg[k - 1] if k > 0 else "#")
                r_cls = _coarse_seg_env_class(c_seg[k + 1] if k + 1 < n_seg else "#")
                ctx = (l_cls, r_cls)
                if p_seg[k] == x and o_seg[k] == y:
                    over_counts[(y, x)] += 1
                    over_ctxs[(y, x)].add(ctx)
                elif p_seg[k] == o_seg[k] and o_seg[k] != y:
                    helped_counts[(y, x)] += 1
                    helped_ctxs[(y, x)].add(ctx)

        flagged_pairs: list[tuple[str, str]] = []
        for (y, x), over_n in sorted(
            over_counts.items(), key=lambda kv: (-kv[1], kv[0])
        ):
            if over_n < 3:
                continue
            helped_n = helped_counts[(y, x)]
            if helped_n > int(math.ceil(over_n * 1.5)):
                continue
            has_overlap = bool(over_ctxs[(y, x)] & helped_ctxs[(y, x)])
            if is_unconditioned or helped_n == 0 or has_overlap:
                flagged_pairs.append((y, x))

        if flagged_pairs:
            pairs_txt = "; ".join(
                f"{y}>{x}: {over_counts[(y, x)]} clashes vs {helped_counts[(y, x)]} helped"
                for y, x in flagged_pairs[:4]
            )
            warnings.append(
                f"hoenigswald_unconditioned_split_warning: Rule {pr.rule_id} ({pr.dsl}) on "
                f"{edge_key} over-applies where {child_id} retains unchanged source reflexes "
                f"({pairs_txt}); {child_id} contrasts x and y in overlapping contexts, so "
                f"{parent_id} likely preserved *x != *y (or the split requires sharper "
                f"conditioning) rather than an unconditioned y > x split."
            )
            if len(warnings) >= 3:
                break
    return warnings


def _log_comb_verifier(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _fisher_exact_2xc(row_h: Sequence[int], row_l: Sequence[int]) -> float:
    """Exact two-sided Freeman-Halton / Fisher p-value for a ``2 x C`` contingency table."""
    cols = [
        (h, l)
        for h, l in zip(row_h, row_l, strict=True)
        if (h + l) > 0
    ]
    if len(cols) < 2:
        return 1.0
    if len(cols) == 2:
        return _fisher_exact_2x2(cols[0][0], cols[0][1], cols[1][0], cols[1][1])

    # Keep top-3 columns by total count and fold any remaining tail columns into column 4
    # so exact Freeman-Halton enumeration stays fast and bounded.
    if len(cols) > 4:
        cols.sort(key=lambda hl: -(hl[0] + hl[1]))
        tail_h = sum(h for h, _ in cols[3:])
        tail_l = sum(l for _, l in cols[3:])
        cols = cols[:3] + [(tail_h, tail_l)]

    r_h = sum(h for h, _ in cols)
    r_l = sum(l for _, l in cols)
    col_sums = [h + l for h, l in cols]
    n_tot = r_h + r_l
    if r_h <= 0 or r_l <= 0:
        return 1.0

    denom = _log_comb_verifier(n_tot, r_h)
    obs_log_p = (
        sum(_log_comb_verifier(c_s, h) for (h, _), c_s in zip(cols, col_sums, strict=True))
        - denom
    )
    obs_p = math.exp(obs_log_p)
    tol = obs_p * (1.0 + 1e-12)

    k_cols = len(cols)
    suffix_sums = [0] * (k_cols + 1)
    for i in range(k_cols - 1, -1, -1):
        suffix_sums[i] = suffix_sums[i + 1] + col_sums[i]

    p_total = 0.0
    visited = 0
    max_tables = 20000
    aborted = False

    def _dfs(col_idx: int, rem_h: int, acc_log: float) -> None:
        nonlocal p_total, visited, aborted
        if aborted:
            return
        if col_idx == k_cols - 1:
            if 0 <= rem_h <= col_sums[col_idx]:
                visited += 1
                if visited > max_tables:
                    aborted = True
                    return
                pk = math.exp(acc_log + _log_comb_verifier(col_sums[col_idx], rem_h) - denom)
                if pk <= tol:
                    p_total += pk
            return
        rem_cap = suffix_sums[col_idx + 1]
        lo = max(0, rem_h - rem_cap)
        hi = min(col_sums[col_idx], rem_h)
        c_s = col_sums[col_idx]
        for x in range(lo, hi + 1):
            _dfs(col_idx + 1, rem_h - x, acc_log + _log_comb_verifier(c_s, x))
            if aborted:
                return

    _dfs(0, r_h, 0.0)
    if aborted:
        # Fallback: exact 2x2 on the modal H outcome vs rest
        best_idx = max(range(len(cols)), key=lambda i: (cols[i][0], -cols[i][1]))
        h0, l0 = cols[best_idx]
        return _fisher_exact_2x2(h0, r_h - h0, l0, r_l - l0)
    return min(1.0, p_total)


def _classify_parent_onset_laryngeal(
    syl: Any,
    bare_segs: Sequence[str],
) -> tuple[Literal["vd_obs", "vd_son", "vl_or_zero"], str | None]:
    """Classify syllable onset into ``ForwardRuleEngine``'s exact 3 laryngeal register classes."""
    has_implosive = False
    vd_obs_tok: str | None = None
    for idx in syl.onset_indices:
        tok = strip_stress_marks(bare_segs[idx])
        if is_implosive_token(tok):
            has_implosive = True
            continue
        fv = parse_bipa_segment(tok).features
        if fv["syllabic"] == "-" and fv["sonorant"] == "-" and fv["voice"] == "+":
            if vd_obs_tok is None:
                vd_obs_tok = tok
    if vd_obs_tok is not None:
        return "vd_obs", vd_obs_tok
    if has_implosive:
        return "vl_or_zero", None
    if syl.onset_indices:
        tok0 = strip_stress_marks(bare_segs[syl.onset_indices[0]])
        fv0 = parse_bipa_segment(tok0).features
        if fv0["syllabic"] == "-" and fv0["sonorant"] == "+" and fv0["voice"] == "+":
            return "vd_son", tok0
    return "vl_or_zero", None


def _is_onset_devoicing_pair(src_tok: str, dst_tok: str) -> bool:
    """Return True if ``src_tok`` (voiced obstruent) devoiced to ``dst_tok`` (voiceless obstruent)."""
    if not src_tok or not dst_tok or src_tok == dst_tok:
        return False
    if is_implosive_token(src_tok):
        return False
    fp = parse_bipa_segment(src_tok).features
    fo = parse_bipa_segment(dst_tok).features
    if not (
        fp["syllabic"] == "-"
        and fo["syllabic"] == "-"
        and fp["sonorant"] == "-"
        and fo["sonorant"] == "-"
        and fp["voice"] == "+"
        and fo["voice"] == "-"
    ):
        return False
    diff_feats = {k for k, v in fp.items() if k != "voice" and v != fo.get(k)}
    return diff_feats <= {"spread_glottis", "constricted_glottis"}


def _syllable_bare_segments(syl: Any, bare_segs: Sequence[str]) -> tuple[str, ...]:
    idxs = sorted(
        set(syl.onset_indices) | set(syl.nucleus_indices) | set(syl.coda_indices)
    )
    return tuple(strip_stress_marks(bare_segs[i]) for i in idxs)


def _syllable_rhyme_segments(syl: Any, bare_segs: Sequence[str]) -> tuple[str, ...]:
    idxs = sorted(set(syl.nucleus_indices) | set(syl.coda_indices))
    return tuple(strip_stress_marks(bare_segs[i]) for i in idxs)


def _detect_onset_conditioned_tone_split_hint(
    workspace: FamilyWorkspace,
    parent_id: str,
    child_id: str,
    edge_key: str,
    parsed_rules: Sequence[ParsedForwardRule],
    unmasked_items: Sequence[BranchDerivationItem],
    *,
    tone_only_resid_n: int,
) -> str | None:
    """Detect onset-conditioned register tone splits and emit an actionable ``REGISTROGENESIS_ONSET`` hint."""
    if not unmasked_items:
        return None
    has_tonal_forms = any(
        is_tone_token(tok)
        for it in unmasked_items
        for tok in (*it.parent_segments, *it.observed_segments)
    )
    if not has_tonal_forms:
        return None

    # Extract syllable triples (parent_onset_class, parent_tone_or_Ø, child_obs_tone_or_Ø)
    # directly from parent_form.segments vs observed child_form.segments so irreversible
    # unconditional tone mergers already authored on the branch cannot mask the split.
    triples: list[tuple[Literal["vd_obs", "vd_son", "vl_or_zero"], str, str]] = []
    vd_obs_tokens: Counter[str] = Counter()
    devoiced_pairs: Counter[tuple[str, str]] = Counter()
    tone_mismatch_syls = 0
    matched_concepts: set[str] = set()

    for it in unmasked_items:
        p_bare, _, p_dock, _, _, p_pros = extract_nucleus_docked_tones(
            it.parent_segments, analyze_prosodic_word(it.parent_segments)
        )
        o_bare, _, o_dock, _, _, o_pros = extract_nucleus_docked_tones(
            it.observed_segments, analyze_prosodic_word(it.observed_segments)
        )
        if len(p_pros.syllables) != len(o_pros.syllables) or not p_pros.syllables:
            continue
        pr_bare, _, pr_dock, _, _, pr_pros = extract_nucleus_docked_tones(
            it.predicted_segments, analyze_prosodic_word(it.predicted_segments)
        )
        has_pr_aligned = len(pr_pros.syllables) == len(o_pros.syllables)

        for si, (ps, os_) in enumerate(zip(p_pros.syllables, o_pros.syllables, strict=True)):
            if not ps.nucleus_indices or not os_.nucleus_indices:
                continue
            p_segs_s = _syllable_bare_segments(ps, p_bare)
            o_segs_s = _syllable_bare_segments(os_, o_bare)
            pr_syl = pr_pros.syllables[si] if has_pr_aligned else None
            pr_segs_s = _syllable_bare_segments(pr_syl, pr_bare) if pr_syl is not None else None

            seg_ok = False
            dev_pair: tuple[str, str] | None = None
            if pr_segs_s is not None and pr_segs_s == o_segs_s:
                seg_ok = True
                if len(ps.onset_indices) == len(os_.onset_indices):
                    for pi, oi in zip(ps.onset_indices, os_.onset_indices, strict=True):
                        ptok = strip_stress_marks(p_bare[pi])
                        otok = strip_stress_marks(o_bare[oi])
                        if _is_onset_devoicing_pair(ptok, otok):
                            dev_pair = (ptok, otok)
                            break
            elif p_segs_s == o_segs_s:
                seg_ok = True
            else:
                # Allow onset [±voice] devoicing mismatch even before devoicing rules are authored!
                rhyme_ok = (
                    _syllable_rhyme_segments(ps, p_bare) == _syllable_rhyme_segments(os_, o_bare)
                    or (
                        pr_syl is not None
                        and _syllable_rhyme_segments(pr_syl, pr_bare)
                        == _syllable_rhyme_segments(os_, o_bare)
                    )
                )
                if rhyme_ok and len(ps.onset_indices) == len(os_.onset_indices) and ps.onset_indices:
                    onset_all_ok = True
                    for pi, oi in zip(ps.onset_indices, os_.onset_indices, strict=True):
                        ptok = strip_stress_marks(p_bare[pi])
                        otok = strip_stress_marks(o_bare[oi])
                        if ptok == otok:
                            continue
                        if _is_onset_devoicing_pair(ptok, otok):
                            dev_pair = (ptok, otok)
                            continue
                        onset_all_ok = False
                        break
                    if onset_all_ok:
                        seg_ok = True

            if not seg_ok:
                continue

            ocls, otok = _classify_parent_onset_laryngeal(ps, p_bare)
            if ocls == "vd_obs" and otok is not None:
                vd_obs_tokens[otok] += 1
            if dev_pair is not None:
                devoiced_pairs[dev_pair] += 1

            p_tone = p_dock.get(ps.nucleus_indices[0]) or "Ø"
            o_tone = o_dock.get(os_.nucleus_indices[0]) or "Ø"
            pr_tone = (
                (pr_dock.get(pr_syl.nucleus_indices[0]) or "Ø")
                if (pr_syl is not None and pr_syl.nucleus_indices)
                else p_tone
            )
            if pr_tone != o_tone:
                tone_mismatch_syls += 1
            triples.append((ocls, p_tone, o_tone))
            matched_concepts.add(it.concept_id)

    if tone_only_resid_n < 3 and tone_mismatch_syls < 3:
        return None
    if len(triples) < 6:
        return None

    # Test both ForwardRuleEngine binary register partitions across all parent_tones with >= 4 syls.
    partitions: tuple[tuple[Literal["low", "high"], frozenset[str], frozenset[str]], ...] = (
        ("low", frozenset({"vl_or_zero"}), frozenset({"vd_obs", "vd_son"})),
        ("high", frozenset({"vl_or_zero", "vd_son"}), frozenset({"vd_obs"})),
    )

    by_pt_by_cls: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    for ocls, pt, ot in triples:
        by_pt_by_cls[pt][ocls][ot] += 1

    raw_tests: list[dict[str, Any]] = []
    for son_reg, h_classes, l_classes in partitions:
        for pt in sorted(by_pt_by_cls):
            h_cnt: Counter[str] = Counter()
            l_cnt: Counter[str] = Counter()
            for ocls, c in by_pt_by_cls[pt].items():
                if ocls in h_classes:
                    h_cnt.update(c)
                elif ocls in l_classes:
                    l_cnt.update(c)
            n_h = sum(h_cnt.values())
            n_l = sum(l_cnt.values())
            if (n_h + n_l) < 4 or n_h < 1 or n_l < 1:
                continue
            all_cnt = h_cnt + l_cnt
            h_mode, h_mode_n = max(h_cnt.items(), key=lambda kv: (kv[1], kv[0]))
            l_mode, l_mode_n = max(l_cnt.items(), key=lambda kv: (kv[1], kv[0]))
            _u_mode, u_mode_n = max(all_cnt.items(), key=lambda kv: (kv[1], kv[0]))
            gain = (h_mode_n + l_mode_n) - u_mode_n
            cats = sorted(all_cnt.keys())
            p_raw = _fisher_exact_2xc(
                [h_cnt[c] for c in cats],
                [l_cnt[c] for c in cats],
            )
            raw_tests.append(
                {
                    "son_reg": son_reg,
                    "pt": pt,
                    "p_raw": p_raw,
                    "h_cnt": h_cnt,
                    "l_cnt": l_cnt,
                    "n_h": n_h,
                    "n_l": n_l,
                    "h_mode": h_mode,
                    "h_mode_n": h_mode_n,
                    "l_mode": l_mode,
                    "l_mode_n": l_mode_n,
                    "gain": gain,
                    "minor_witnesses": min(h_mode_n, l_mode_n),
                }
            )

    if not raw_tests:
        return None

    # Holm step-down correction across all tested (partition, parent_tone) hypotheses.
    raw_tests.sort(key=lambda t: (t["p_raw"], -t["gain"], t["pt"], t["son_reg"]))
    m_tests = len(raw_tests)
    running_max = 0.0
    for idx, t in enumerate(raw_tests):
        p_adj = min(1.0, t["p_raw"] * float(m_tests - idx))
        if p_adj < running_max:
            p_adj = running_max
        else:
            running_max = p_adj
        t["p_holm"] = p_adj

    qualifying_by_reg: dict[Literal["low", "high"], list[dict[str, Any]]] = {
        "low": [],
        "high": [],
    }
    for t in raw_tests:
        if (
            t["p_holm"] <= 0.05
            and t["h_mode"] != t["l_mode"]
            and t["minor_witnesses"] >= 3
            and t["gain"] > 0
        ):
            qualifying_by_reg[t["son_reg"]].append(t)

    best_son_reg: Literal["low", "high"] | None = None
    best_rank: tuple[int, int, float, int] | None = None
    for son_reg in ("low", "high"):
        qlist = qualifying_by_reg[son_reg]
        if not qlist:
            continue
        tot_gain = sum(t["gain"] for t in qlist)
        min_p = min(t["p_holm"] for t in qlist)
        rank = (tot_gain, len(qlist), -min_p, 1 if son_reg == "low" else 0)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_son_reg = son_reg

    if best_son_reg is None:
        return None

    win_h_classes = (
        frozenset({"vl_or_zero"})
        if best_son_reg == "low"
        else frozenset({"vl_or_zero", "vd_son"})
    )
    win_l_classes = (
        frozenset({"vd_obs", "vd_son"})
        if best_son_reg == "low"
        else frozenset({"vd_obs"})
    )
    qual_pts = {t["pt"] for t in qualifying_by_reg[best_son_reg]}

    # Build full TONE_SPLIT_H / TONE_SPLIT_L maps across all parent_tones (including Ø).
    h_entries: list[str] = []
    l_entries: list[str] = []
    evidence_parts: list[str] = []
    h_lbl = "H: voiceless/zero" if best_son_reg == "low" else "H: voiceless/sonorant/zero"
    l_lbl = "L: voiced/sonorant" if best_son_reg == "low" else "L: voiced obstruent"

    sorted_pts = sorted(by_pt_by_cls.keys(), key=lambda s: (s == "Ø", s))
    for pt in sorted_pts:
        h_cnt = Counter()
        l_cnt = Counter()
        for ocls, c in by_pt_by_cls[pt].items():
            if ocls in win_h_classes:
                h_cnt.update(c)
            elif ocls in win_l_classes:
                l_cnt.update(c)
        n_h = sum(h_cnt.values())
        n_l = sum(l_cnt.values())
        all_cnt = h_cnt + l_cnt
        n_tot = n_h + n_l
        if n_tot < 2:
            continue
        h_mode, h_mode_n = (
            max(h_cnt.items(), key=lambda kv: (kv[1], kv[0])) if n_h else (pt, 0)
        )
        l_mode, l_mode_n = (
            max(l_cnt.items(), key=lambda kv: (kv[1], kv[0])) if n_l else (pt, 0)
        )
        u_mode, u_mode_n = max(all_cnt.items(), key=lambda kv: (kv[1], kv[0]))

        if pt in qual_pts:
            h_entries.append(f"{pt}>{h_mode}")
            l_entries.append(f"{pt}>{l_mode}")
            evidence_parts.append(
                f"*{pt}->{h_mode}({h_mode_n}/{n_h} {h_lbl}) vs {l_mode}({l_mode_n}/{n_l} {l_lbl})"
            )
        elif (
            n_h >= 1
            and n_l >= 1
            and h_mode != l_mode
            and (h_mode_n + l_mode_n) > u_mode_n
            and (h_mode_n / float(n_h)) >= 0.50
            and (l_mode_n / float(n_l)) >= 0.50
        ):
            h_entries.append(f"{pt}>{h_mode}")
            l_entries.append(f"{pt}>{l_mode}")
            if pt == "Ø" or len(evidence_parts) < 3:
                evidence_parts.append(
                    f"*{pt}->{h_mode}({h_mode_n}/{n_h} H) vs {l_mode}({l_mode_n}/{n_l} L)"
                )
        elif u_mode != pt and (u_mode_n / float(n_tot)) >= 0.65:
            h_entries.append(f"{pt}>{u_mode}")
            l_entries.append(f"{pt}>{u_mode}")

    if not h_entries or not l_entries:
        return None

    # Build executable REGISTROGENESIS_ONSET LHS (actual devoicing pairs if attested, else no-op).
    is_noop_lhs = False
    if devoiced_pairs:
        top_pairs = [p for p, _cnt in devoiced_pairs.most_common(4)]
        if len(top_pairs) == 1:
            lhs_clause = f"{top_pairs[0][0]} > {top_pairs[0][1]} / _ @onset"
        else:
            srcs = ", ".join(p[0] for p in top_pairs)
            dsts = ", ".join(p[1] for p in top_pairs)
            lhs_clause = f"{{{srcs}}} > {{{dsts}}} / _ @onset"
    else:
        is_noop_lhs = True
        rep_vd = vd_obs_tokens.most_common(1)[0][0] if vd_obs_tokens else "d"
        lhs_clause = f"{rep_vd} > {rep_vd} / _ @onset"

    son_reg_clause = " & SONORANT_REGISTER:=high" if best_son_reg == "high" else ""
    template = (
        f"REGISTROGENESIS_ONSET: {lhs_clause} "
        f"& TONE_SPLIT_H:={{{', '.join(h_entries)}}} "
        f"& TONE_SPLIT_L:={{{', '.join(l_entries)}}}{son_reg_clause}"
    )

    # Identify existing unconditional tone-substitution and onset-devoicing rules to replace/fold.
    fold_rule_ids: list[str] = []
    for pr in parsed_rules:
        if pr.operation != ForwardRuleOperation.SUBSTITUTE:
            continue
        if pr.tier == ProsodicTier.TONE or (
            pr.targets
            and all(
                m.literals and all(is_tone_token(lit) for lit in m.literals)
                for m in pr.targets
            )
        ):
            fold_rule_ids.append(pr.rule_id)
            continue
        if pr.targets and pr.replacements:
            t_lits = [lit for m in pr.targets for lit in m.literals]
            r_lits = [
                rep.literal for rep in pr.replacements if rep.literal
            ] + [dst for rep in pr.replacements for _src, dst in rep.set_map]
            if t_lits and r_lits and any(
                _is_onset_devoicing_pair(tl, rl) for tl in t_lits for rl in r_lits
            ):
                fold_rule_ids.append(pr.rule_id)

    # Check whether ancestor of parent_id retained voiced obstruents when parent_id has 0.
    upstream_note = ""
    if sum(vd_obs_tokens.values()) == 0:
        snap = workspace.current_snapshot
        gp_id = snap.nodes[parent_id].parent_id if parent_id in snap.nodes else None
        if gp_id is not None and gp_id in snap.node_proto_lexicons:
            gp_lex = snap.node_proto_lexicons[gp_id].proto_forms_by_concept
            gp_vd_obs = 0
            for cid in matched_concepts:
                gp_segs = gp_lex.get(cid)
                if not gp_segs:
                    continue
                gp_bare, _, _, _, _, gp_pros = extract_nucleus_docked_tones(
                    gp_segs, analyze_prosodic_word(gp_segs)
                )
                for syl in gp_pros.syllables:
                    ocls, _ = _classify_parent_onset_laryngeal(syl, gp_bare)
                    if ocls == "vd_obs":
                        gp_vd_obs += 1
            if gp_vd_obs >= 2:
                upstream_note = (
                    f" Ancestor {gp_id} retains voiced obstruents ({gp_vd_obs} syls); "
                    f"consider moving the split above devoicing or restoring voiced obstruents on {parent_id}."
                )

    ev_str = "; ".join(evidence_parts[:3])
    noop_note = (
        " (A no-op voiced-obstruent LHS activates full TONE_SPLIT_H/TONE_SPLIT_L in ForwardRuleEngine.)"
        if is_noop_lhs
        else ""
    )
    fold_note = (
        f" Replace/fold existing rule(s) [{', '.join(fold_rule_ids[:6])}] rather than appending after an unconditional tone merger."
        if fold_rule_ids
        else " Replace/fold any unconditional tone-substitution or onset-devoicing rules on this branch."
    )
    msg = (
        f"onset_conditioned_tone_split_hint: On {edge_key}, parent tones split by onset register "
        f"({ev_str}). Template: `{template}`.{noop_note}{fold_note}{upstream_note}"
    )
    if len(msg) > 760:
        msg = msg[:757] + "..."
    return msg


def _build_residual_clusters(
    items: Sequence[BranchDerivationItem],
    *,
    target_stress_transcribed: bool = False,
    exclude_concept_ids: frozenset[str] = frozenset(),
) -> tuple[ResidualCluster, ...]:
    """Cluster systematic residuals by predicted-vs-observed diff signature."""
    residuals = [
        it
        for it in items
        if not it.exact_match and it.concept_id not in exclude_concept_ids
    ]
    if not residuals:
        return ()

    buckets: dict[str, list[BranchDerivationItem]] = defaultdict(list)
    for it in residuals:
        raw_pred = (
            normalize_stress_to_nucleus(it.predicted_segments)
            if target_stress_transcribed
            else strip_stress_from_segments(it.predicted_segments)
        )
        raw_obs = (
            normalize_stress_to_nucleus(it.observed_segments)
            if target_stress_transcribed
            else strip_stress_from_segments(it.observed_segments)
        )
        pred = [t for t in raw_pred if t not in {"+", "-"}]
        obs = [t for t in raw_obs if t not in {"+", "-"}]
        if len(pred) == len(obs):
            diffs = [
                f"{p}->{o}@{('final' if k == len(pred) - 1 else 'initial' if k == 0 else 'medial')}"
                for k, (p, o) in enumerate(zip(pred, obs, strict=True))
                if p != o
            ]
            sig = "sub:" + ",".join(diffs[:2]) if diffs else "sub:other"
        elif len(obs) > len(pred) and obs[: len(pred)] == pred:
            extra = "".join(obs[len(pred) :])
            sig = f"extra_suffix:-{extra}"
        elif len(pred) > len(obs) and pred[: len(obs)] == obs:
            missing = "".join(pred[len(obs) :])
            sig = f"missing_deletion:-{missing}"
        elif len(obs) > len(pred) and obs[len(obs) - len(pred) :] == pred:
            extra = "".join(obs[: len(obs) - len(pred)])
            sig = f"extra_prefix:{extra}-"
        else:
            min_len = min(len(pred), len(obs))
            lcp = 0
            while lcp < min_len and pred[lcp] == obs[lcp]:
                lcp += 1
            lcs = 0
            while (
                lcs < (min_len - lcp)
                and pred[len(pred) - 1 - lcs] == obs[len(obs) - 1 - lcs]
            ):
                lcs += 1
            p_mid = "".join(pred[lcp : len(pred) - lcs]) or "Ø"
            o_mid = "".join(obs[lcp : len(obs) - lcs]) or "Ø"
            if lcs == 0 and lcp > 0:
                sig = f"suffix:{p_mid}->{o_mid}"
            elif lcp == 0 and lcs > 0:
                sig = f"prefix:{p_mid}->{o_mid}"
            elif lcp > 0 and lcs > 0:
                sig = f"medial:{p_mid}->{o_mid}"
            else:
                sig = f"diff:{p_mid}->{o_mid}"
        buckets[sig].append(it)

    clusters: list[ResidualCluster] = []
    for sig, group in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:10]:
        samples = tuple(it.concept_id for it in group[:5])
        ex = group[0]
        expl = (
            f"{len(group)} residual(s) share mismatch pattern '{sig}' "
            f"(e.g. {ex.concept_id}: predicted '{''.join(ex.predicted_segments)}' vs "
            f"observed '{''.join(ex.observed_segments)}')."
        )
        clusters.append(
            ResidualCluster(
                cluster_key=sig,
                count=len(group),
                mismatch_pattern=sig,
                sample_concepts=samples,
                explanation=expl,
            )
        )
    return tuple(clusters)


def _classify_pair_interaction(
    *,
    curr_apps_i: int,
    curr_apps_j: int,
    swap_apps_i: int,
    swap_apps_j: int,
    exact_delta: int,
) -> InteractionKind:
    """Empirically classify feeding / bleeding / counterfeeding / counterbleeding / chain."""
    # In current order, rule i precedes rule j (`r_i >> r_j`).
    # In swapped order, rule j precedes rule i (`r_j >> r_i`).
    if swap_apps_j > curr_apps_j:
        # Moving r_j BEFORE r_i increased r_j's applications -> r_i was bleeding r_j!
        return "counterbleeding" if exact_delta > 0 else "bleeding"
    if swap_apps_i > curr_apps_i:
        # Moving r_j BEFORE r_i increased r_i's applications -> r_j feeds r_i!
        return "feeding" if exact_delta > 0 else "counterfeeding"
    if curr_apps_j > swap_apps_j:
        # Keeping r_i BEFORE r_j gave r_j more applications -> r_i feeds r_j!
        return "feeding" if exact_delta <= 0 else "counterfeeding"
    if curr_apps_i > swap_apps_i:
        # Keeping r_i BEFORE r_j gave r_i more applications -> r_j would bleed r_i!
        return "counterbleeding" if exact_delta <= 0 else "bleeding"
    return "drag_chain" if exact_delta > 0 else ("push_chain" if exact_delta < 0 else "neutral")


_INTERACTION_VERB: dict[InteractionKind, str] = {
    "feeding": "feeds",
    "bleeding": "bleeds",
    "counterfeeding": "counterfeeds",
    "counterbleeding": "counterbleeds",
    "drag_chain": "forms a drag chain with",
    "push_chain": "forms a push chain with",
    "neutral": "interacts neutrally with",
}


def _rule_references_stress(rule: ParsedForwardRule) -> bool:
    """Return True if ``rule`` shifts, targets, produces, or conditions on stress."""
    if is_stress_shift_rule(rule) or rule.tier == ProsodicTier.SYLLABLE:
        return True
    if rule.environment_prosodic_anchor in ("stressed", "unstressed"):
        return True
    for matcher in (*rule.targets, *rule.left_context, *rule.right_context):
        if matcher.prosodic_slot in ("stressed", "unstressed"):
            return True
        if any(ch in lit for lit in matcher.literals for ch in STRESS_MARKS):
            return True
        if any("stress" in pred.lower() for pred in matcher.feature_predicates):
            return True
    for rep in rule.replacements:
        if rep.literal and any(ch in rep.literal for ch in STRESS_MARKS):
            return True
        if any(
            ch in k or ch in v
            for k, v in rep.set_map
            for ch in STRESS_MARKS
        ):
            return True
        if any("stress" in d.lower() for d in rep.feature_deltas):
            return True
    return False


def _rules_directly_interact_on_forms(
    engine: ForwardRuleEngine,
    rule_i: ParsedForwardRule,
    rule_j: ParsedForwardRule,
    input_forms: Sequence[tuple[str, tuple[str, ...]]],
) -> tuple[bool, int, int, int, int, set[str]]:
    """Test whether isolated ``[rule_i, rule_j]`` vs ``[rule_j, rule_i]`` genuinely non-commute.

    Returns ``(interacts, apps_i_ij, apps_j_ij, apps_i_ji, apps_j_ji, direct_diff_cids)``.
    Eliminates false non-adjacent blame on vacuous or phonologically disjoint rules
    (e.g. ``V1`` with 0 applications or ``S1`` on disjoint segments) when intervening
    rules actually caused a cascade delta.
    """
    apps_i_ij = 0
    apps_j_ij = 0
    apps_i_ji = 0
    apps_j_ji = 0
    direct_diff_cids: set[str] = set()

    for cid, segs in input_forms:
        t_ij = engine.apply_cascade((rule_i, rule_j), segs, concept_id=cid)
        t_ji = engine.apply_cascade((rule_j, rule_i), segs, concept_id=cid)
        if t_ij.steps[0].applied:
            apps_i_ij += 1
        if t_ij.steps[1].applied:
            apps_j_ij += 1
        if t_ji.steps[0].applied:
            apps_j_ji += 1
        if t_ji.steps[1].applied:
            apps_i_ji += 1
        if t_ij.predicted_segments != t_ji.predicted_segments:
            direct_diff_cids.add(cid)

    # Both rules must actually fire in at least one order of the isolated pair,
    # AND flipping them must alter either an output form or an application count.
    if max(apps_i_ij, apps_i_ji) == 0 or max(apps_j_ij, apps_j_ji) == 0:
        return False, apps_i_ij, apps_j_ij, apps_i_ji, apps_j_ji, direct_diff_cids
    interacts = bool(direct_diff_cids) or apps_i_ij != apps_i_ji or apps_j_ij != apps_j_ji
    return interacts, apps_i_ij, apps_j_ij, apps_i_ji, apps_j_ji, direct_diff_cids


def _detect_ordering_swaps(
    engine: ForwardRuleEngine,
    parsed_rules: Sequence[ParsedForwardRule],
    paired_concepts: Sequence[tuple[str, ResolvedNodeForm, list[ResolvedNodeForm]]],
    base_items: Sequence[BranchDerivationItem],
    base_apps: Mapping[str, int],
    *,
    leveling_form_ids: set[str],
    leveling_concept_ids: set[str],
    target_stress_transcribed: bool | None = None,
    parent_has_stress: bool = False,
) -> tuple[OrderingSwapDiagnostic, ...]:
    """Probe rule-pair order swaps and classify feeding/bleeding/counterbleeding interactions."""
    k = len(parsed_rules)
    unmasked_base = [it for it in base_items if not it.leveling_masked]
    if k < 2 or not unmasked_base:
        return ()

    base_exact = sum(1 for it in unmasked_base if it.exact_match)
    base_ned = sum(it.feature_ned for it in unmasked_base) / float(len(unmasked_base))
    base_by_cid = {it.concept_id: it for it in unmasked_base}
    unmasked_cids = set(base_by_cid.keys())

    has_branch_stress_rule = any(is_stress_shift_rule(r) for r in parsed_rules)
    can_use_seg_stress_adj = (
        not parent_has_stress
        and target_stress_transcribed is True
        and not has_branch_stress_rule
    )
    seg_base_exact_by_cid: dict[str, bool] = {}
    seg_base_exact_total = base_exact
    seg_base_ned_mean = base_ned
    if can_use_seg_stress_adj:
        child_forms_by_cid = {cid: cfs for cid, _pf, cfs in paired_concepts}
        seg_neds: list[float] = []
        for it in unmasked_base:
            _tf, seg_ok, _amb, seg_ned_val = _best_target_match(
                it.predicted_segments,
                child_forms_by_cid[it.concept_id],
                target_stress_transcribed=False,
            )
            seg_base_exact_by_cid[it.concept_id] = seg_ok
            seg_neds.append(seg_ned_val)
        seg_base_exact_total = sum(1 for ok in seg_base_exact_by_cid.values() if ok)
        seg_base_ned_mean = sum(seg_neds) / float(len(unmasked_base))

    # Precompute intermediate segments entering each step t (0..k-1) on unmasked forms
    # so we can verify direct non-commutativity of (r_i, r_j) before full-cascade attribution.
    inputs_at_step: list[list[tuple[str, tuple[str, ...]]]] = [[] for _ in range(k)]
    for cid, parent_form, _child_forms in paired_concepts:
        if cid not in unmasked_cids:
            continue
        cur = parent_form.segments
        for step_idx, pr in enumerate(parsed_rules):
            inputs_at_step[step_idx].append((cid, cur))
            step_res = engine.apply_rule(pr, cur, form_id=cid)
            cur = step_res.output_segments

    diagnostics: list[tuple[tuple[int, float, int, int], OrderingSwapDiagnostic]] = []
    # Probe all pairs for k <= 12, or adjacent + distance <= 3 pairs for huge cascades.
    max_gap = k if k <= 12 else 3
    for i in range(k):
        r_i = parsed_rules[i]
        for j in range(i + 1, min(k, i + 1 + max_gap)):
            r_j = parsed_rules[j]
            (
                interacts,
                iso_i_ij,
                iso_j_ij,
                iso_i_ji,
                iso_j_ji,
                direct_diff_cids,
            ) = _rules_directly_interact_on_forms(engine, r_i, r_j, inputs_at_step[i])
            if not interacts:
                continue

            use_seg_scoring = (
                can_use_seg_stress_adj
                and not _rule_references_stress(r_i)
                and not _rule_references_stress(r_j)
            )

            # Flip (r_i, r_j) by moving r_j immediately before r_i while preserving
            # relative order among unrelated intermediate rules.
            swapped = (
                list(parsed_rules[:i])
                + [r_j]
                + list(parsed_rules[i:j])
                + list(parsed_rules[j + 1 :])
            )
            swap_all_items, swap_apps, _, _, _, _, _, _, _, _, _, _ = _evaluate_rule_sequence(
                engine,
                swapped,
                paired_concepts,
                leveling_form_ids=leveling_form_ids,
                leveling_concept_ids=leveling_concept_ids,
                target_stress_transcribed=(
                    False if use_seg_scoring else target_stress_transcribed
                ),
            )
            swap_items = [it for it in swap_all_items if not it.leveling_masked]

            # Check if swap actually changed any predicted output or rule count.
            changed_outputs = [
                (base_by_cid[sit.concept_id], sit)
                for sit in swap_items
                if sit.predicted_segments != base_by_cid[sit.concept_id].predicted_segments
            ]
            if (
                not changed_outputs
                and swap_apps[r_i.rule_id] == base_apps[r_i.rule_id]
                and swap_apps[r_j.rule_id] == base_apps[r_j.rule_id]
            ):
                continue

            eff_base_exact = seg_base_exact_total if use_seg_scoring else base_exact
            eff_base_ned = seg_base_ned_mean if use_seg_scoring else base_ned
            swap_exact = sum(1 for it in swap_items if it.exact_match)
            swap_ned = sum(it.feature_ned for it in swap_items) / float(len(swap_items))
            exact_delta = swap_exact - eff_base_exact
            ned_delta = round(swap_ned - eff_base_ned, 6)

            def _base_ok_for(cid_key: str) -> bool:
                if use_seg_scoring:
                    return seg_base_exact_by_cid[cid_key]
                return base_by_cid[cid_key].exact_match

            improved = tuple(
                sit.concept_id
                for sit in swap_items
                if sit.exact_match and not _base_ok_for(sit.concept_id)
            )
            regressed = tuple(
                sit.concept_id
                for sit in swap_items
                if not sit.exact_match and _base_ok_for(sit.concept_id)
            )

            # For non-adjacent pairs (j > i + 1), classify interaction from isolated
            # [r_i, r_j] vs [r_j, r_i] counts on inputs_at_step[i] so intervening rules
            # cannot pollute interaction_kind or example_traces.
            if j > i + 1:
                interaction = _classify_pair_interaction(
                    curr_apps_i=iso_i_ij,
                    curr_apps_j=iso_j_ij,
                    swap_apps_i=iso_i_ji,
                    swap_apps_j=iso_j_ji,
                    exact_delta=exact_delta,
                )
                trace_pairs = [
                    (bit, sit)
                    for bit, sit in changed_outputs
                    if sit.concept_id in direct_diff_cids
                ]
            else:
                interaction = _classify_pair_interaction(
                    curr_apps_i=base_apps[r_i.rule_id],
                    curr_apps_j=base_apps[r_j.rule_id],
                    swap_apps_i=swap_apps[r_i.rule_id],
                    swap_apps_j=swap_apps[r_j.rule_id],
                    exact_delta=exact_delta,
                )
                trace_pairs = changed_outputs

            causes_vacuous: tuple[str, ...] = ()
            causes_net_noop: tuple[str, ...] = ()
            if exact_delta > 0:
                causes_vacuous = tuple(
                    r.rule_id
                    for r in (r_i, r_j)
                    if not is_syllable_grammar_rule(r) and swap_apps[r.rule_id] == 0
                )
                vac_set = set(causes_vacuous)
                swap_preds = [sit.predicted_segments for sit in swap_items]
                noop_ids: list[str] = []
                for r_cand in (r_i, r_j):
                    if is_syllable_grammar_rule(r_cand) or r_cand.rule_id in vac_set:
                        continue
                    swapped_without_r = [
                        pr for pr in swapped if pr.rule_id != r_cand.rule_id
                    ]
                    abl_all_items, _, _, _, _, _, _, _, _, _, _, _ = _evaluate_rule_sequence(
                        engine,
                        swapped_without_r,
                        paired_concepts,
                        leveling_form_ids=leveling_form_ids,
                        leveling_concept_ids=leveling_concept_ids,
                        target_stress_transcribed=(
                            False if use_seg_scoring else target_stress_transcribed
                        ),
                    )
                    abl_preds = [
                        ait.predicted_segments
                        for ait in abl_all_items
                        if not ait.leveling_masked
                    ]
                    if abl_preds == swap_preds:
                        noop_ids.append(r_cand.rule_id)
                causes_net_noop = tuple(noop_ids)

            examples: list[str] = []
            for bit, sit in trace_pairs[:4]:
                examples.append(
                    f"{sit.concept_id}: *{''.join(bit.parent_segments)} -> "
                    f"[{r_i.rule_id}>>{r_j.rule_id}] {''.join(bit.predicted_segments)} vs "
                    f"[{r_j.rule_id}>>{r_i.rule_id}] {''.join(sit.predicted_segments)} "
                    f"(observed {''.join(sit.observed_segments)})"
                )

            base_rate = eff_base_exact / float(len(unmasked_base))
            swap_rate = swap_exact / float(len(unmasked_base))
            verb = _INTERACTION_VERB[interaction]
            if exact_delta > 0 and causes_vacuous:
                summary = (
                    f"OVER-APPLYING RULE ({interaction}): Moving {r_j.rule_id} before {r_i.rule_id} "
                    f"improves fit by +{exact_delta} exact match(es) ({base_rate:.2f} -> {swap_rate:.2f}) "
                    f"only by bleeding {list(causes_vacuous)} to 0 applications (vacuous); "
                    f"remove or refine {list(causes_vacuous)} instead of reordering."
                )
            elif exact_delta > 0 and causes_net_noop:
                summary = (
                    f"OVER-APPLYING RULE ({interaction}): Moving {r_j.rule_id} before {r_i.rule_id} "
                    f"improves fit by +{exact_delta} exact match(es) ({base_rate:.2f} -> {swap_rate:.2f}) "
                    f"only because {list(causes_net_noop)} becomes a net no-op (its outputs are completely "
                    f"undone downstream); remove or refine {list(causes_net_noop)} instead of reordering."
                )
            elif exact_delta > 0:
                summary = (
                    f"{interaction.upper()} SWAP: Reordering [{r_i.rule_id}, {r_j.rule_id}] -> "
                    f"[{r_j.rule_id}, {r_i.rule_id}] fixes {len(improved)}/{len(changed_outputs)} "
                    f"interacting forms (+{exact_delta} exact matches, exact_match_rate "
                    f"{base_rate:.2f} -> {swap_rate:.2f}): {r_j.rule_id} {verb} {r_i.rule_id}."
                )
            elif exact_delta < 0:
                summary = (
                    f"CURRENT ORDER CONFIRMED ({interaction}): Keeping [{r_i.rule_id}, {r_j.rule_id}] "
                    f"beats swapped order by {-exact_delta} exact match(es) "
                    f"({base_rate:.2f} vs {swap_rate:.2f})."
                )
            else:
                summary = (
                    f"Interacting pair ({interaction}) [{r_i.rule_id}, {r_j.rule_id}] changes "
                    f"{len(changed_outputs)} form(s) with net 0 exact-match delta (NED delta {ned_delta:+.4f})."
                )

            diag = OrderingSwapDiagnostic(
                rule_a_id=r_i.rule_id,
                rule_b_id=r_j.rule_id,
                current_order=(r_i.rule_id, r_j.rule_id),
                swapped_order=(r_j.rule_id, r_i.rule_id),
                interaction_kind=interaction,
                current_exact_matches=eff_base_exact,
                swapped_exact_matches=swap_exact,
                exact_match_delta=exact_delta,
                mean_feature_ned_delta=ned_delta,
                improved_concept_ids=improved,
                regressed_concept_ids=regressed,
                causes_vacuous_rule_ids=causes_vacuous,
                causes_net_noop_rule_ids=causes_net_noop,
                example_traces=tuple(examples),
                summary=summary,
            )
            diagnostics.append(((-exact_delta, ned_delta, i, j), diag))

    diagnostics.sort(key=lambda item: item[0])
    return tuple(diag for _key, diag in diagnostics[:10])


LEXICAL_REPLACEMENT_MIN_NON_COGNATE_NED: float = 0.35
LEXICAL_REPLACEMENT_EXPLICIT_MIN_SEG_NED: float = 0.50
LEXICAL_REPLACEMENT_EXPLICIT_MIN_FEAT_NED: float = 0.09
LEXICAL_REPLACEMENT_HIGH_FEAT_NED: float = 0.30
LEXICAL_REPLACEMENT_CLADE_MIN_SEG_NED: float = 0.65
LEXICAL_REPLACEMENT_CLADE_MIN_FEAT_NED: float = 0.16
LEXICAL_REPLACEMENT_SINGLETON_LEAF_MIN_SEG_NED: float = 0.50
LEXICAL_REPLACEMENT_SINGLETON_LEAF_MIN_FEAT_NED: float = 0.14


def _stress_aware_segmental_ned(
    pred_segs: Sequence[str],
    obs_segs: Sequence[str],
    *,
    target_stress_transcribed: bool | None = None,
    ambiguous_slots_b: Mapping[int, Sequence[str]] | None = None,
) -> float:
    """Compute stress-, boundary-, and ambiguous-slot-aware segmental token NED in ``[0.0, 1.0]``."""
    if target_stress_transcribed is True:
        pred_norm = normalize_stress_to_nucleus(pred_segs)
        obs_norm = normalize_stress_to_nucleus(obs_segs)
        a = [
            unicodedata.normalize("NFC", t)
            for t in pred_norm
            if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
        ]
        b_indexed = [
            (idx, unicodedata.normalize("NFC", t))
            for idx, t in enumerate(obs_norm)
            if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
        ]
        ambig_norm: dict[int, tuple[str, ...]] | None = None
        if ambiguous_slots_b and len(obs_norm) == len(obs_segs):
            ambig_norm = {}
            for idx, opts in ambiguous_slots_b.items():
                _, o_stress = (
                    strip_stress_from_segment(obs_norm[idx])
                    if 0 <= idx < len(obs_norm)
                    else ("", "")
                )
                expanded: list[str] = []
                for x in opts:
                    xn = unicodedata.normalize("NFC", x)
                    expanded.append(xn)
                    if o_stress:
                        expanded.append(apply_stress_mark(xn, o_stress))
                ambig_norm[idx] = tuple(dict.fromkeys(expanded))
        elif ambiguous_slots_b:
            ambig_norm = {
                idx: tuple(unicodedata.normalize("NFC", x) for x in opts)
                for idx, opts in ambiguous_slots_b.items()
            }
    else:
        a = [
            cleaned
            for t in pred_segs
            if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
            and (cleaned := strip_stress_marks(unicodedata.normalize("NFC", t)))
        ]
        b_indexed = [
            (idx, cleaned)
            for idx, t in enumerate(obs_segs)
            if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
            and (cleaned := strip_stress_marks(unicodedata.normalize("NFC", t)))
        ]
        ambig_norm = (
            {
                idx: tuple(
                    cleaned
                    for x in opts
                    if (cleaned := strip_stress_marks(unicodedata.normalize("NFC", x)))
                )
                for idx, opts in ambiguous_slots_b.items()
            }
            if ambiguous_slots_b
            else None
        )

    m = len(a)
    n = len(b_indexed)
    if m == 0 and n == 0:
        return 0.0
    if m == 0 or n == 0:
        return 1.0

    # Unit-cost Levenshtein DP honoring ambiguous_slots_b (cost 0 when a[i] matches any option).
    # Implemented inline to avoid importing cognate_reconstruction.evaluation (which cycles back
    # through evaluation/__init__.py -> agent -> forward.verifier on standalone module imports).
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        tok_a = a[i - 1]
        for j in range(1, n + 1):
            orig_j, tok_b = b_indexed[j - 1]
            opts = ambig_norm.get(orig_j) if ambig_norm else None
            sub_cost = 0 if (tok_a == tok_b or (opts and tok_a in opts)) else 1
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + sub_cost,
            )
        prev = curr
    return prev[n] / float(max(m, n))


def _lexical_replacement_distances(
    parent_segments: tuple[str, ...],
    predicted_segments: tuple[str, ...],
    child_forms: Sequence[ResolvedNodeForm],
    *,
    target_stress_transcribed: bool | None = None,
) -> tuple[float, float]:
    """Compute ``(min_feat_ned, min_seg_ned)`` across projected and raw parent->child forms."""
    proj_feat_ned = min(
        stress_aware_feature_ned(
            predicted_segments,
            cf.segments,
            target_stress_transcribed=target_stress_transcribed,
            ambiguous_slots_b=cf.ambiguous_slots,
        )
        for cf in child_forms
    )
    raw_feat_ned = min(
        stress_aware_feature_ned(
            parent_segments,
            cf.segments,
            target_stress_transcribed=target_stress_transcribed,
            ambiguous_slots_b=cf.ambiguous_slots,
        )
        for cf in child_forms
    )
    proj_seg_ned = min(
        _stress_aware_segmental_ned(
            predicted_segments,
            cf.segments,
            target_stress_transcribed=target_stress_transcribed,
            ambiguous_slots_b=cf.ambiguous_slots,
        )
        for cf in child_forms
    )
    raw_seg_ned = min(
        _stress_aware_segmental_ned(
            parent_segments,
            cf.segments,
            target_stress_transcribed=target_stress_transcribed,
            ambiguous_slots_b=cf.ambiguous_slots,
        )
        for cf in child_forms
    )
    return min(proj_feat_ned, raw_feat_ned), min(proj_seg_ned, raw_seg_ned)


def _passes_explicit_child_replacement_threshold(
    min_feat_ned: float,
    min_seg_ned: float,
) -> bool:
    """Path A threshold for child clusters with explicit non-bootstrap provenance."""
    return min_feat_ned > LEXICAL_REPLACEMENT_HIGH_FEAT_NED or (
        min_seg_ned >= LEXICAL_REPLACEMENT_EXPLICIT_MIN_SEG_NED
        and min_feat_ned >= LEXICAL_REPLACEMENT_EXPLICIT_MIN_FEAT_NED
    )


def _passes_clade_replacement_threshold(
    min_feat_ned: float,
    min_seg_ned: float,
) -> bool:
    """Path B threshold for internal-clade bootstrap retention replacements."""
    return min_feat_ned > LEXICAL_REPLACEMENT_HIGH_FEAT_NED or (
        min_seg_ned >= LEXICAL_REPLACEMENT_CLADE_MIN_SEG_NED
        and min_feat_ned >= LEXICAL_REPLACEMENT_CLADE_MIN_FEAT_NED
    )


def _passes_singleton_leaf_replacement_threshold(
    min_feat_ned: float,
    min_seg_ned: float,
) -> bool:
    """Path C threshold for 1-taxon family-wide singleton leaf replacements."""
    return (
        min_seg_ned >= LEXICAL_REPLACEMENT_SINGLETON_LEAF_MIN_SEG_NED
        and min_feat_ned >= LEXICAL_REPLACEMENT_SINGLETON_LEAF_MIN_FEAT_NED
    )


def _passes_confirmed_clade_leaf_replacement_threshold(
    workspace: FamilyWorkspace,
    leaf_cgs: set[str],
    min_feat_ned: float,
    min_seg_ned: float,
) -> bool:
    """Shared threshold check for leaves inheriting a confirmed clade replacement."""
    snap = workspace.current_snapshot
    if any(
        snap.cognate_clusters[cg_id].origin != "bootstrap"
        for cg_id in leaf_cgs
        if cg_id in snap.cognate_clusters
    ):
        return _passes_explicit_child_replacement_threshold(min_feat_ned, min_seg_ned)
    return _passes_clade_replacement_threshold(min_feat_ned, min_seg_ned)


def _is_confirmed_lexical_replacement(
    workspace: FamilyWorkspace,
    child_id: str,
    parent_form: ResolvedNodeForm,
    child_forms: Sequence[ResolvedNodeForm],
    *,
    predicted_segments: tuple[str, ...],
    target_stress_transcribed: bool | None = None,
) -> bool:
    """Return True ONLY when ``(parent_form, child_forms)`` passes Gate 1 + a calibrated Path A/B/C.

    Gate 1 — Disjoint active ``cognate_set_id``s:
        ``parent_cg`` and all non-None ``child_cgs`` are non-empty, present in
        ``snap.cognate_clusters``, and disjoint (``parent_cg not in child_cgs``).
    Calibrated Two-Tier Paths (evaluating both ``min_feat_ned`` and ``min_seg_ned``):
    - **Path A (Explicit non-bootstrap provenance):**
        When ``any(snap.cognate_clusters[c].origin != "bootstrap" for c in child_cgs)``:
        ``(min_seg_ned >= 0.50 and min_feat_ned >= 0.09) or min_feat_ned > 0.30``.
        When ONLY ``parent_cg.origin != "bootstrap"`` while all ``child_cgs`` remain
        ``"bootstrap"`` (e.g. a ``semantic_shift`` parent), require ``min_feat_ned > 0.35``
        and otherwise fall through to Path B / Path C.
    - **Path B (Internal clade ``not child_node.is_leaf``):**
        ``parent_cg`` attested in ``>= 1`` leaf outside ``child_id``, every ``child_cg``
        attested across ``>= 2`` distinct descendant leaves inside ``child_id``, AND
        ``min_feat_ned > 0.30 or (min_seg_ned >= 0.65 and min_feat_ned >= 0.16)``.
    - **Path C (1-taxon family-wide singleton leaf replacement):**
        ``child_node.is_leaf``, ``parent_cg`` attested across ``>= 3`` distinct taxa outside
        ``child_id`` (requiring genuine pan-family/multi-taxon retention rather than a 3-taxon
        2-vs-1 split), every ``child_cg`` attested ONLY in ``{child_id}`` across the entire
        workspace, AND ``min_seg_ned >= 0.50 and min_feat_ned >= 0.14``.
    """
    snap = workspace.current_snapshot
    parent_cg = parent_form.cognate_set_id
    if parent_cg is None or parent_cg not in snap.cognate_clusters:
        return False
    child_cgs = {cf.cognate_set_id for cf in child_forms if cf.cognate_set_id is not None}
    if not child_cgs or parent_cg in child_cgs:
        return False
    if any(cg_id not in snap.cognate_clusters for cg_id in child_cgs):
        return False

    min_feat_ned, min_seg_ned = _lexical_replacement_distances(
        parent_form.segments,
        predicted_segments,
        child_forms,
        target_stress_transcribed=target_stress_transcribed,
    )

    # Path A: Explicit non-bootstrap provenance on child clusters (or strict > 0.35 parent-only).
    if any(snap.cognate_clusters[cg_id].origin != "bootstrap" for cg_id in child_cgs):
        return _passes_explicit_child_replacement_threshold(min_feat_ned, min_seg_ned)
    if (
        snap.cognate_clusters[parent_cg].origin != "bootstrap"
        and min_feat_ned > LEXICAL_REPLACEMENT_MIN_NON_COGNATE_NED
    ):
        return True

    child_node = snap.nodes.get(child_id)
    if child_node is None:
        return False

    # Path B: Internal clade cross-subtree retention replacement.
    if not child_node.is_leaf:
        if not _passes_clade_replacement_threshold(min_feat_ned, min_seg_ned):
            return False
        child_leaves = workspace.descendant_leaves(child_id)
        parent_attested_outside = any(
            (form := workspace.forms_by_id.get(fid)) is not None
            and form.taxon_id not in child_leaves
            for fid in snap.cognate_clusters[parent_cg].form_ids
        )
        if not parent_attested_outside:
            return False
        for cg_id in child_cgs:
            desc_taxa = {
                form.taxon_id
                for fid in snap.cognate_clusters[cg_id].form_ids
                if (form := workspace.forms_by_id.get(fid)) is not None
                and form.taxon_id in child_leaves
            }
            if len(desc_taxa) < 2:
                return False
        return True

    # Path C: 1-taxon family-wide singleton leaf replacement (e.g. isolate leaf Root -> L05).
    # Require >= 3 distinct outside taxa attesting parent_cg so 3-taxon star families (where
    # 2 outside taxa is trivial) cannot auto-exclude unmodeled high-NED leaf residuals without
    # explicit non-bootstrap provenance (Path A via edit_cognate_clusters).
    if not _passes_singleton_leaf_replacement_threshold(min_feat_ned, min_seg_ned):
        return False
    parent_outside_taxa = {
        form.taxon_id
        for fid in snap.cognate_clusters[parent_cg].form_ids
        if (form := workspace.forms_by_id.get(fid)) is not None
        and form.taxon_id != child_id
    }
    if len(parent_outside_taxa) < 3:
        return False
    for cg_id in child_cgs:
        cg_taxa = {
            form.taxon_id
            for fid in snap.cognate_clusters[cg_id].form_ids
            if (form := workspace.forms_by_id.get(fid)) is not None
        }
        if cg_taxa != {child_id}:
            return False
    return True


def resolve_branch_inherited_concepts(
    workspace: FamilyWorkspace,
    parent_id: str,
    child_id: str,
    *,
    engine: ForwardRuleEngine,
    parsed_rules: Sequence[ParsedForwardRule],
    concept_ids: Sequence[str] = (),
    child_stress_transcribed: bool | None = None,
) -> tuple[
    list[tuple[str, ResolvedNodeForm, list[ResolvedNodeForm]]],
    set[str],
    set[str],
]:
    """Resolve the exact filtered inherited concept pairs & leveling masks used by ``verify_branch_derivation``."""
    snap = workspace.current_snapshot
    parent_forms, _ = resolve_node_forms(
        workspace,
        parent_id,
        concept_ids=concept_ids,
        observer_node_id=parent_id,
    )
    child_forms, _ = resolve_node_forms(
        workspace,
        child_id,
        concept_ids=concept_ids,
        exclude_borrowed=True,
        apply_morpheme_patterns=True,
        apply_semantic_shifts=True,
        observer_node_id=parent_id,
    )
    shared_cids = sorted(set(parent_forms) & set(child_forms))
    all_paired = [
        (cid, parent_forms[cid][0], child_forms[cid])
        for cid in shared_cids
        if parent_forms[cid] and child_forms[cid]
    ]
    eff_child_stress = (
        taxon_has_explicit_stress(workspace, child_id)
        if child_stress_transcribed is None
        else child_stress_transcribed
    )
    cognate_paired: list[tuple[str, ResolvedNodeForm, list[ResolvedNodeForm]]] = []
    for cid, pf, cfs in all_paired:
        child_cgs_pre = {cf.cognate_set_id for cf in cfs if cf.cognate_set_id is not None}
        if (
            pf.cognate_set_id is not None
            and pf.cognate_set_id in snap.cognate_clusters
            and child_cgs_pre
            and pf.cognate_set_id not in child_cgs_pre
        ):
            pred_segs = engine.apply_cascade(
                parsed_rules,
                pf.segments,
                concept_id=cid,
                parent_form_id=pf.form_id,
            ).predicted_segments
            if _is_confirmed_lexical_replacement(
                workspace,
                child_id,
                pf,
                cfs,
                predicted_segments=pred_segs,
                target_stress_transcribed=eff_child_stress,
            ):
                continue
        cognate_paired.append((cid, pf, cfs))
    paired = cognate_paired if len(cognate_paired) >= 3 else all_paired
    lvl_forms, lvl_concepts = _collect_leveling_masks(workspace, (parent_id, child_id))
    return paired, lvl_forms, lvl_concepts


def verify_branch_derivation(
    workspace: FamilyWorkspace,
    parent_id: str,
    child_id: str,
    *,
    concept_ids: Sequence[str] = (),
    test_pairwise_order_swaps: bool = True,
    failures_only: bool = True,
    include_passing: bool = False,
    max_residuals: int = 15,
    residual_offset: int = 0,
    leveling_form_ids: frozenset[str] = frozenset(),
    leveling_concept_ids: frozenset[str] = frozenset(),
) -> VerifyBranchDerivationResult:
    """Deterministically execute ordered ``ForwardRuleEngine`` along ``parent_id -> child_id``."""
    snap = workspace.current_snapshot
    if parent_id not in snap.nodes:
        _raise_tool_error(
            f"Unknown parent_id {parent_id!r} in verify_branch_derivation.",
            code="unknown-node",
            remediation=f"Choose a valid node from {sorted(snap.nodes)}.",
        )
    if child_id not in snap.nodes:
        _raise_tool_error(
            f"Unknown child_id {child_id!r} in verify_branch_derivation.",
            code="unknown-node",
            remediation=f"Choose a valid node from {sorted(snap.nodes)}.",
        )
    if child_id not in snap.nodes[parent_id].children:
        _raise_tool_error(
            f"Branch '{parent_id}->{child_id}' does not exist in current tree "
            f"(children of {parent_id}: {list(snap.nodes[parent_id].children)}).",
            code="invalid-topology-operation",
            remediation="Pass an active directed (parent_id, child_id) edge from the WorkingBoard.",
        )

    parent_forms, _ = resolve_node_forms(
        workspace,
        parent_id,
        concept_ids=concept_ids,
        observer_node_id=parent_id,
    )
    if not parent_forms:
        _raise_tool_error(
            f"Parent node {parent_id!r} has no committed/drafted proto-lexicon yet.",
            code="empty-scope",
            remediation=f"Commit or draft proto-forms for {parent_id!r} via commit_node_proto_lexicon first.",
        )
    child_forms, excluded_borrowed = resolve_node_forms(
        workspace,
        child_id,
        concept_ids=concept_ids,
        exclude_borrowed=True,
        apply_morpheme_patterns=True,
        apply_semantic_shifts=True,
        observer_node_id=parent_id,
    )

    shared_cids = sorted(set(parent_forms) & set(child_forms))
    all_paired = [
        (cid, parent_forms[cid][0], child_forms[cid])
        for cid in shared_cids
        if parent_forms[cid] and child_forms[cid]
    ]
    if not all_paired:
        _raise_tool_error(
            f"No shared inherited concepts between {parent_id!r} and {child_id!r}.",
            code="empty-scope",
            remediation="Check concept_ids or ensure both nodes carry active non-borrowed forms.",
        )

    edge_key = f"{parent_id}->{child_id}"
    branch_rules = snap.branch_rules.get(edge_key, ())

    # Build candidate inventory from active forms so feature-delta synthesis prefers attested glyphs.
    inv_tokens = sorted(
        {
            tok
            for _, pf, cfs in all_paired
            for tok in (*pf.segments, *(t for cf in cfs for t in cf.segments))
        }
    )
    phoneme_classes = (
        {
            cls_spec.class_id: cls_spec.members
            for cls_spec in workspace.wordlist_input.leaf_phoneme_classes.resolved_classes()
        }
        if workspace.wordlist_input.leaf_phoneme_classes is not None
        else None
    )
    engine = ForwardRuleEngine(
        phoneme_classes=phoneme_classes,
        candidate_inventory=inv_tokens,
    )
    try:
        parsed_rules = _compile_branch_rules(engine, branch_rules)
    except ValueError as err:
        _raise_tool_error(
            f"Invalid rule DSL on branch {edge_key}: {err}",
            code="dsl-parse-error",
            remediation="Fix the rule syntax via edit_branch_rules.",
        )

    child_stress_transcribed = taxon_has_explicit_stress(workspace, child_id)

    # Exclude confirmed branch lexical replacements only when all 3 gates hold
    # (disjoint clusters, min(proj_ned, raw_ned) > 0.35, and provenance guard),
    # guarded by >= 3 surviving shared-cognate concepts to prevent gaming.
    cognate_paired: list[tuple[str, ResolvedNodeForm, list[ResolvedNodeForm]]] = []
    excluded_lex_repl = 0
    for cid, pf, cfs in all_paired:
        # Fast Gate-1 precheck avoids running forward cascade on same-cluster cognates.
        child_cgs_pre = {cf.cognate_set_id for cf in cfs if cf.cognate_set_id is not None}
        if (
            pf.cognate_set_id is not None
            and pf.cognate_set_id in snap.cognate_clusters
            and child_cgs_pre
            and pf.cognate_set_id not in child_cgs_pre
        ):
            pred_segs = engine.apply_cascade(
                parsed_rules,
                pf.segments,
                concept_id=cid,
                parent_form_id=pf.form_id,
            ).predicted_segments
            if _is_confirmed_lexical_replacement(
                workspace,
                child_id,
                pf,
                cfs,
                predicted_segments=pred_segs,
                target_stress_transcribed=child_stress_transcribed,
            ):
                excluded_lex_repl += 1
                continue
        cognate_paired.append((cid, pf, cfs))
    if len(cognate_paired) >= 3:
        paired = cognate_paired
    else:
        paired = all_paired
        excluded_lex_repl = 0

    lvl_forms, lvl_concepts = _collect_leveling_masks(
        workspace,
        (parent_id, child_id),
        extra_form_ids=leveling_form_ids,
        extra_concept_ids=leveling_concept_ids,
    )
    suspect_fids = {
        fid
        for fid, b_ann in snap.borrowings.items()
        if b_ann.status == "suspect" and b_ann.taxon_id == child_id
    }
    (
        all_items,
        app_counts,
        elig_counts,
        target_present_counts,
        empty_counts,
        masked_count,
        stress_only_resid_n,
        tone_only_resid_n,
        all_stress_adj_neds,
        all_stress_only_flags,
        all_pure_seg_exacts,
        all_pure_seg_neds,
    ) = _evaluate_rule_sequence(
        engine,
        parsed_rules,
        paired,
        leveling_form_ids=lvl_forms,
        leveling_concept_ids=lvl_concepts,
        suspect_loan_form_ids=suspect_fids,
        target_stress_transcribed=child_stress_transcribed,
    )

    # Exclude MORPHOLOGICAL_LEVELING masked items from the sound-law fit denominator.
    unmasked_rows = [
        (it, s_ned, is_so, p_ex, p_ned)
        for it, s_ned, is_so, p_ex, p_ned in zip(
            all_items,
            all_stress_adj_neds,
            all_stress_only_flags,
            all_pure_seg_exacts,
            all_pure_seg_neds,
            strict=True,
        )
        if not it.leveling_masked
    ]
    unmasked_items = [row[0] for row in unmasked_rows]
    unmasked_stress_adj_neds = [row[1] for row in unmasked_rows]
    unmasked_stress_only_flags = [row[2] for row in unmasked_rows]
    unmasked_pure_seg_exacts = [row[3] for row in unmasked_rows]
    unmasked_pure_seg_neds = [row[4] for row in unmasked_rows]
    total_n = len(unmasked_items)
    exact_n = sum(1 for it in unmasked_items if it.exact_match)
    resid_n = total_n - exact_n
    suspect_n = sum(1 for it in unmasked_items if it.suspect_loan)
    exact_rate = round(exact_n / float(total_n), 6) if total_n else 1.0
    stress_adj_exact_rate = (
        round((exact_n + stress_only_resid_n) / float(total_n), 6) if total_n else 1.0
    )
    seg_exact_n = sum(1 for ok in unmasked_pure_seg_exacts if ok)
    seg_exact_rate = round(seg_exact_n / float(total_n), 6) if total_n else 1.0
    mean_ned = round(
        sum(it.feature_ned for it in unmasked_items) / float(total_n), 6
    ) if total_n else 0.0
    stress_adj_mean_ned = (
        round(sum(unmasked_stress_adj_neds) / float(total_n), 6) if total_n else 0.0
    )
    seg_mean_ned = (
        round(sum(unmasked_pure_seg_neds) / float(total_n), 6) if total_n else 0.0
    )

    parent_has_stress = taxon_has_explicit_stress(workspace, parent_id)
    deprioritize_stress_only = (
        not parent_has_stress
        and child_stress_transcribed
        and not any(is_stress_shift_rule(r) for r in parsed_rules)
    )

    rule_stats: list[RuleApplicationStats] = []
    advisories: list[str] = []
    if not parent_has_stress and stress_only_resid_n > 0:
        if snap.nodes[child_id].is_leaf:
            advisories.append(
                f"unassigned_leaf_stress: {stress_only_resid_n}/{total_n} forms on {edge_key} "
                "match segmentally and differ only by leaf stress transcription"
            )
        else:
            advisories.append(
                f"unassigned_child_stress: {stress_only_resid_n}/{total_n} forms on {edge_key} "
                "match segmentally and differ only by child proto-node stress transcription"
            )
    if tone_only_resid_n > 0:
        advisories.append(
            f"tone_only_residuals: {tone_only_resid_n}/{total_n} forms on {edge_key} "
            "match segmentally and differ only on tone tokens; inspect tone rules on this branch."
        )
    tone_split_hint = _detect_onset_conditioned_tone_split_hint(
        workspace,
        parent_id,
        child_id,
        edge_key,
        parsed_rules,
        unmasked_items,
        tone_only_resid_n=tone_only_resid_n,
    )
    if tone_split_hint is not None:
        advisories.append(tone_split_hint)
    advisories.extend(
        _detect_hoenigswald_unconditioned_split_warnings(
            engine,
            parsed_rules,
            unmasked_items,
            parent_id=parent_id,
            child_id=child_id,
            edge_key=edge_key,
        )
    )
    for it in unmasked_items:
        if it.suspect_loan and it.child_form_id is not None:
            b_ann = snap.borrowings.get(it.child_form_id)
            donor_txt = b_ann.donor if b_ann is not None else "?"
            advisories.append(
                f"suspect_loan: {it.child_form_id} ({it.concept_id}) is flagged [suspect-loan] "
                f"(donor={donor_txt}); inspect via check_loan_stratum or quarantine via mark_borrowing."
            )
    for pr in parsed_rules:
        ac = app_counts[pr.rule_id]
        if is_syllable_grammar_rule(pr):
            flag = "ok"
        elif ac == 0:
            flag = "vacuous_zero_applications"
            advisories.append(
                f"vacuous_rule: Rule {pr.rule_id} ({pr.dsl}) applied 0 times on {edge_key}; "
                "check ordering (may be completely bled) or remove redundant rule."
            )
        elif ac == 1 and total_n >= 4:
            flag = "single_etymon_only"
            advisories.append(
                f"single_etymon_rule: Rule {pr.rule_id} ({pr.dsl}) applied to only 1/{total_n} "
                f"concepts on {edge_key}; verify whether this is a regular law or lexical exception."
            )
        else:
            flag = "ok"
        rule_stats.append(
            RuleApplicationStats(
                rule_id=pr.rule_id,
                operation=pr.operation,
                dsl=pr.dsl,
                application_count=ac,
                eligible_form_count=elig_counts[pr.rule_id],
                target_present_form_count=target_present_counts[pr.rule_id],
                would_empty_count=empty_counts[pr.rule_id],
                flag=flag,  # type: ignore[arg-type]
            )
        )

    stress_only_cids = (
        frozenset(
            it.concept_id
            for it, is_so in zip(
                unmasked_items, unmasked_stress_only_flags, strict=True
            )
            if is_so
        )
        if deprioritize_stress_only
        else frozenset()
    )
    clusters = _build_residual_clusters(
        unmasked_items,
        target_stress_transcribed=(
            False if deprioritize_stress_only else child_stress_transcribed
        ),
        exclude_concept_ids=stress_only_cids,
    )
    ordering_diags: tuple[OrderingSwapDiagnostic, ...] = ()
    if test_pairwise_order_swaps and len(parsed_rules) >= 2:
        ordering_diags = _detect_ordering_swaps(
            engine,
            parsed_rules,
            paired,
            all_items,
            app_counts,
            leveling_form_ids=lvl_forms,
            leveling_concept_ids=lvl_concepts,
            target_stress_transcribed=child_stress_transcribed,
            parent_has_stress=parent_has_stress,
        )
        for diag in ordering_diags:
            if diag.exact_match_delta > 0:
                if diag.causes_vacuous_rule_ids:
                    advisories.append(f"over_applying_bled_rule: {diag.summary}")
                elif diag.causes_net_noop_rule_ids:
                    advisories.append(f"over_applying_rule: {diag.summary}")
                else:
                    advisories.append(f"chronology_ordering_inconsistency: {diag.summary}")

    use_seg_stress_adj = not parent_has_stress and stress_only_resid_n > 0
    eff_exact_rate = stress_adj_exact_rate if use_seg_stress_adj else exact_rate
    eff_resid_n = (
        max(0, total_n - (exact_n + stress_only_resid_n))
        if use_seg_stress_adj
        else resid_n
    )
    if eff_resid_n > 0 and eff_exact_rate < 0.85:
        advisories.append(
            f"forward_cascade_residual_mismatch: Branch {edge_key} exact_match_rate={eff_exact_rate:.2%} "
            f"({eff_resid_n}/{total_n} residuals)."
        )

    effective_failures_only = failures_only and not include_passing
    if deprioritize_stress_only:
        ordered_indices = sorted(
            range(len(unmasked_items)),
            key=lambda idx: (
                0
                if (
                    not unmasked_items[idx].exact_match
                    and not unmasked_stress_only_flags[idx]
                )
                else (
                    1
                    if not unmasked_items[idx].exact_match
                    else 2
                ),
                idx,
            ),
        )
    else:
        ordered_indices = list(range(len(unmasked_items)))
    all_residual_indices = [
        idx for idx in ordered_indices if not unmasked_items[idx].exact_match
    ]
    all_passing_indices = [
        idx for idx in ordered_indices if unmasked_items[idx].exact_match
    ]
    eff_res_offset = max(0, int(residual_offset))
    if eff_res_offset == 0:
        filtered_summary = filter_derivation_entries_exception_first(
            [
                {"exact_match": unmasked_items[idx].exact_match, "idx": idx}
                for idx in ordered_indices
            ],
            failures_only=failures_only,
            include_passing=include_passing,
            max_residuals=max_residuals,
        )
        selected_residual_indices = [row["idx"] for row in filtered_summary["residuals"]]
        selected_passing_indices = (
            [row["idx"] for row in filtered_summary.get("passing", ())]
            if not effective_failures_only
            else []
        )
        omitted_passing = int(filtered_summary["omitted_passing_count"])
    else:
        selected_residual_indices = all_residual_indices[
            eff_res_offset : eff_res_offset + max_residuals
        ]
        selected_passing_indices = [] if effective_failures_only else all_passing_indices
        omitted_passing = len(all_passing_indices) if effective_failures_only else 0
    selected_indices = [*selected_residual_indices, *selected_passing_indices]
    filtered_entries = tuple(unmasked_items[idx] for idx in selected_indices)
    truncated_residuals = max(
        0, len(all_residual_indices) - (eff_res_offset + len(selected_residual_indices))
    )
    next_residual_offset = (
        (eff_res_offset + len(selected_residual_indices))
        if (eff_res_offset + len(selected_residual_indices) < len(all_residual_indices))
        else None
    )

    if total_n > 0 and not concept_ids and hasattr(workspace, "record_live_branch_fit"):
        workspace.record_live_branch_fit(workspace.rev, edge_key, eff_exact_rate)

    return VerifyBranchDerivationResult(
        rev=workspace.rev,
        parent_id=parent_id,
        child_id=child_id,
        rule_order=tuple(r.rule_id for r in parsed_rules),
        evaluated_concept_count=total_n,
        excluded_borrowed_count=excluded_borrowed,
        excluded_lexical_replacement_count=excluded_lex_repl,
        suspect_loan_count=suspect_n,
        masked_leveling_count=masked_count,
        exact_match_count=exact_n,
        residual_count=resid_n,
        stress_only_residual_count=stress_only_resid_n,
        tone_only_residual_count=tone_only_resid_n,
        exact_match_rate=exact_rate,
        stress_adjusted_exact_match_rate=stress_adj_exact_rate,
        segmental_exact_match_rate=seg_exact_rate,
        mean_feature_ned=mean_ned,
        stress_adjusted_mean_feature_ned=stress_adj_mean_ned,
        segmental_mean_feature_ned=seg_mean_ned,
        failures_only=effective_failures_only,
        omitted_passing_count=omitted_passing,
        truncated_residual_count=truncated_residuals,
        residual_offset=eff_res_offset,
        next_residual_offset=next_residual_offset,
        rule_stats=tuple(rule_stats),
        recurring_residual_clusters=clusters,
        ordering_diagnostics=ordering_diags,
        entries=filtered_entries,
        advisories=tuple(dict.fromkeys(advisories)),
    )


def verify_family_derivation(
    workspace: FamilyWorkspace,
    *,
    concept_ids: Sequence[str] = (),
    failures_only: bool = True,
    include_passing: bool = False,
    max_residuals: int = 15,
) -> VerifyFamilyDerivationResult:
    """Cascade ``Root`` proto-forms down every branch to all leaves and pinpoint diverging branches."""
    snap = workspace.current_snapshot
    root_forms, _ = resolve_node_forms(
        workspace, "Root", concept_ids=concept_ids, observer_node_id="Root"
    )
    if not root_forms:
        _raise_tool_error(
            "Root has no committed/drafted proto-lexicon yet.",
            code="empty-scope",
            remediation="Commit Root proto-forms via commit_node_proto_lexicon(node_id='Root', ...) first.",
        )

    # Pre-compile rules per directed branch & compute per-branch rollups where parent proto exists.
    all_tokens = sorted(
        {tok for f in workspace.wordlist_input.forms for tok in f.segments}
        | {
            tok
            for lp in snap.node_proto_lexicons.values()
            for segs in lp.proto_forms_by_concept.values()
            for tok in segs
        }
    )
    phoneme_classes = (
        {
            cls_spec.class_id: cls_spec.members
            for cls_spec in workspace.wordlist_input.leaf_phoneme_classes.resolved_classes()
        }
        if workspace.wordlist_input.leaf_phoneme_classes is not None
        else None
    )
    engine = ForwardRuleEngine(
        phoneme_classes=phoneme_classes,
        candidate_inventory=all_tokens,
    )
    compiled_by_edge: dict[str, tuple[ParsedForwardRule, ...]] = {}
    branch_rollups: list[FamilyBranchRollup] = []
    branch_results_by_edge: dict[str, VerifyBranchDerivationResult] = {}
    advisories: list[str] = []

    # BFS from Root to ensure topological parent -> child traversal.
    edges_bfs: list[tuple[str, str]] = []
    queue = ["Root"]
    while queue:
        parent = queue.pop(0)
        for child in snap.nodes[parent].children:
            edges_bfs.append((parent, child))
            if not snap.nodes[child].is_leaf:
                queue.append(child)

    for parent, child in edges_bfs:
        edge_key = f"{parent}->{child}"
        raw_rules = snap.branch_rules.get(edge_key, ())
        try:
            compiled_by_edge[edge_key] = _compile_branch_rules(engine, raw_rules)
        except ValueError as err:
            _raise_tool_error(
                f"Invalid rule DSL on branch {edge_key}: {err}",
                code="dsl-parse-error",
                remediation="Fix the rule syntax via edit_branch_rules.",
            )

        # Run branch verification rollup if both parent and child have active forms.
        if parent in snap.node_proto_lexicons and (
            snap.nodes[child].is_leaf or child in snap.node_proto_lexicons
        ):
            from cognate_reconstruction.agent.error_codes import ToolInputError

            try:
                br_res = verify_branch_derivation(
                    workspace,
                    parent,
                    child,
                    concept_ids=concept_ids,
                    test_pairwise_order_swaps=True,
                    failures_only=True,
                    max_residuals=max_residuals,
                )
                vacuous = tuple(
                    st.rule_id
                    for st in br_res.rule_stats
                    if st.flag == "vacuous_zero_applications"
                )
                beneficial = sum(
                    1
                    for d in br_res.ordering_diagnostics
                    if d.exact_match_delta > 0
                    and not d.causes_vacuous_rule_ids
                    and not d.causes_net_noop_rule_ids
                )
                branch_rollups.append(
                    FamilyBranchRollup(
                        edge_key=edge_key,
                        parent_id=parent,
                        child_id=child,
                        rule_count=len(raw_rules),
                        evaluated_concept_count=br_res.evaluated_concept_count,
                        exact_match_rate=br_res.exact_match_rate,
                        stress_adjusted_exact_match_rate=br_res.stress_adjusted_exact_match_rate,
                        segmental_exact_match_rate=br_res.segmental_exact_match_rate,
                        mean_feature_ned=br_res.mean_feature_ned,
                        stress_adjusted_mean_feature_ned=br_res.stress_adjusted_mean_feature_ned,
                        segmental_mean_feature_ned=br_res.segmental_mean_feature_ned,
                        residual_count=br_res.residual_count,
                        stress_only_residual_count=br_res.stress_only_residual_count,
                        tone_only_residual_count=br_res.tone_only_residual_count,
                        vacuous_rule_ids=vacuous,
                        beneficial_swap_count=beneficial,
                    )
                )
                branch_results_by_edge[edge_key] = br_res
                advisories.extend(br_res.advisories)
            except ToolInputError:
                pass

    # Pre-resolve every leaf's active forms and compute path from Root to each leaf.
    leaf_ids = sorted(nid for nid, node in snap.nodes.items() if node.is_leaf)
    total_excluded_borrowed = 0
    leaf_forms_map: dict[str, dict[str, list[ResolvedNodeForm]]] = {}
    for lid in leaf_ids:
        l_forms, exc = resolve_node_forms(
            workspace,
            lid,
            concept_ids=concept_ids,
            apply_semantic_shifts=True,
            observer_node_id="Root",
        )
        leaf_forms_map[lid] = l_forms
        total_excluded_borrowed += exc

    lvl_forms, lvl_concepts = _collect_leveling_masks(
        workspace, tuple(snap.nodes.keys())
    )

    def _root_to_leaf_path(leaf_id: str) -> list[tuple[str, str]]:
        path: list[tuple[str, str]] = []
        cur = leaf_id
        while cur != "Root":
            parent = snap.nodes[cur].parent_id
            assert parent is not None
            path.append((parent, cur))
            cur = parent
        path.reverse()
        return path

    all_attributions: list[LeafResidualAttribution] = []
    all_attr_stress_only: list[bool] = []
    all_attr_pure_seg_exact: list[bool] = []
    residual_concept_counts: Counter[str] = Counter()
    e2e_applied_cids: dict[tuple[str, str], set[str]] = defaultdict(set)
    e2e_traversed_edges: set[str] = set()

    node_stress_cache: dict[str, bool] = {
        nid: taxon_has_explicit_stress(workspace, nid) for nid in snap.nodes
    }

    from cognate_reconstruction.agent.tools.node_assembly_tools import (
        _cluster_has_descendant_member,
        _dominant_cluster_for_internal_child,
    )

    for lid in leaf_ids:
        path = _root_to_leaf_path(lid)
        l_forms = leaf_forms_map[lid]
        leaf_stress = node_stress_cache.get(lid, False)
        shared_leaf_cids = sorted(set(root_forms) & set(l_forms))
        leaf_candidates: list[
            tuple[
                bool,
                bool,
                str,
                bool,
                bool,
                bool,
                LeafResidualAttribution,
                list[tuple[str, str]],
                list[str],
            ]
        ] = []
        for cid in shared_leaf_cids:
            root_form = root_forms[cid][0]
            root_segs = root_form.segments
            root_cg = root_form.cognate_set_id
            cur_segs = root_segs
            trace_parts: list[str] = [f"Root:{''.join(root_segs)}"]
            first_diverging: str | None = None
            confirmed_clade_repl_cgs: set[str] = set()
            applied_edge_rules_for_pair: list[tuple[str, str]] = []
            traversed_edges_for_pair: list[str] = []

            cur_path_grammar: SyllableGrammar = DEFAULT_SYLLABLE_GRAMMAR
            cur_path_stress: str | None = None
            for p_id, c_id in path:
                edge_key = f"{p_id}->{c_id}"
                traversed_edges_for_pair.append(edge_key)
                edge_rules = compiled_by_edge.get(edge_key, ())
                step_trace = engine.apply_cascade(
                    edge_rules,
                    cur_segs,
                    concept_id=cid,
                    syllable_grammar=cur_path_grammar,
                    active_stress_policy=cur_path_stress,
                )
                for step in step_trace.steps:
                    if step.applied:
                        applied_edge_rules_for_pair.append((edge_key, step.rule_id))
                for er in edge_rules:
                    if is_syllable_grammar_rule(er):
                        cur_path_grammar = cur_path_grammar.with_overrides(
                            er.syllable_grammar_overrides
                        )
                    elif is_stress_shift_rule(er):
                        cur_path_stress = er.replacements[0].literal
                cur_segs = step_trace.predicted_segments
                trace_parts.append(f"{c_id}:{''.join(cur_segs)}")

                # Check divergence against intermediate committed proto-lexicon if present
                # (skipping clade-level lexical replacements passing all 3 gates or clade loans).
                if first_diverging is None and not snap.nodes[c_id].is_leaf:
                    inter_proto = snap.node_proto_lexicons.get(c_id)
                    if (
                        inter_proto is not None
                        and cid in inter_proto.proto_forms_by_concept
                        and not is_internal_proto_concept_clade_loan(
                            workspace, c_id, cid, observer_node_id="Root"
                        )
                    ):
                        expected_inter = inter_proto.proto_forms_by_concept[cid]
                        inter_cg = inter_proto.source_cluster_by_concept.get(cid)
                        if inter_cg is None or not _cluster_has_descendant_member(
                            workspace, c_id, inter_cg
                        ):
                            inter_cg = _dominant_cluster_for_internal_child(
                                workspace, c_id, cid
                            )
                        inter_stress = node_stress_cache.get(c_id, False)
                        inter_rf = ResolvedNodeForm(
                            form_id=f"{c_id}:{cid}:p1",
                            taxon_id=c_id,
                            concept_id=cid,
                            segments=expected_inter,
                            origin="llm_reconstructed",
                            ambiguous_slots={},
                            is_node_proto=True,
                            cognate_set_id=inter_cg,
                        )
                        if _is_confirmed_lexical_replacement(
                            workspace,
                            c_id,
                            root_form,
                            (inter_rf,),
                            predicted_segments=cur_segs,
                            target_stress_transcribed=inter_stress,
                        ):
                            if inter_cg is not None:
                                confirmed_clade_repl_cgs.add(inter_cg)
                            continue
                        cur_has_stress = any(
                            ch in tok for tok in cur_segs for ch in STRESS_MARKS
                        )
                        eff_inter_stress = (
                            False
                            if (
                                inter_stress
                                and not cur_has_stress
                                and cur_path_stress is None
                            )
                            else inter_stress
                        )
                        ok_inter, _ = segments_match_target(
                            cur_segs,
                            expected_inter,
                            target_stress_transcribed=eff_inter_stress,
                        )
                        if not ok_inter:
                            first_diverging = edge_key

            # Evaluate the same 3-gate guard on the leaf (after full Root->...->leaf projection).
            is_lex_repl = _is_confirmed_lexical_replacement(
                workspace,
                lid,
                root_form,
                l_forms[cid],
                predicted_segments=cur_segs,
                target_stress_transcribed=leaf_stress,
            )
            if not is_lex_repl and confirmed_clade_repl_cgs and root_cg is not None:
                leaf_cgs = {
                    cf.cognate_set_id
                    for cf in l_forms[cid]
                    if cf.cognate_set_id is not None
                }
                if (
                    leaf_cgs
                    and root_cg not in leaf_cgs
                    and leaf_cgs <= confirmed_clade_repl_cgs
                ):
                    leaf_min_feat_ned, leaf_min_seg_ned = _lexical_replacement_distances(
                        root_segs,
                        cur_segs,
                        l_forms[cid],
                        target_stress_transcribed=leaf_stress,
                    )
                    if _passes_confirmed_clade_leaf_replacement_threshold(
                        workspace,
                        leaf_cgs,
                        leaf_min_feat_ned,
                        leaf_min_seg_ned,
                    ):
                        is_lex_repl = True

            target_form, exact, _used_ambig, ned = _best_target_match(
                cur_segs,
                l_forms[cid],
                target_stress_transcribed=leaf_stress,
            )
            is_lvl_masked = (
                target_form.form_id in lvl_forms or cid in lvl_concepts
            )
            is_stress_only = False
            if (
                not is_lvl_masked
                and not exact
                and leaf_stress
                and not node_stress_cache.get("Root", False)
                and not any(ch in tok for tok in cur_segs for ch in STRESS_MARKS)
            ):
                _seg_tf, seg_exact, _seg_amb, _seg_ned = _best_target_match(
                    cur_segs,
                    l_forms[cid],
                    target_stress_transcribed=False,
                )
                if seg_exact:
                    is_stress_only = True

            if exact or is_stress_only or is_lvl_masked:
                is_pure_seg_exact = True
            else:
                is_pure_seg_exact, _ = _best_segmental_target_match(
                    cur_segs,
                    l_forms[cid],
                )

            eff_first_diverging = first_diverging
            if not exact and eff_first_diverging is None and path:
                eff_first_diverging = f"{path[-1][0]}->{path[-1][1]}"

            attr = LeafResidualAttribution(
                leaf_id=lid,
                concept_id=cid,
                root_segments=root_segs,
                predicted_leaf_segments=cur_segs,
                observed_leaf_segments=target_form.segments,
                exact_match=exact,
                feature_ned=ned,
                first_diverging_branch=eff_first_diverging,
                path_trace=tuple(trace_parts),
            )
            leaf_candidates.append(
                (
                    is_lex_repl,
                    is_lvl_masked,
                    cid,
                    exact,
                    is_stress_only,
                    is_pure_seg_exact,
                    attr,
                    applied_edge_rules_for_pair,
                    traversed_edges_for_pair,
                )
            )

        non_repl_candidates = [rec for rec in leaf_candidates if not rec[0]]
        kept_candidates = (
            non_repl_candidates if len(non_repl_candidates) >= 3 else leaf_candidates
        )
        for (
            _is_lex_repl,
            is_lvl_masked,
            cid,
            exact,
            is_stress_only,
            is_pure_seg_exact,
            attr,
            applied_edge_rules_for_pair,
            traversed_edges_for_pair,
        ) in kept_candidates:
            if is_lvl_masked:
                # Exclude executable MORPHOLOGICAL_LEVELING masks from sound-law fit denominator.
                continue
            for ek in traversed_edges_for_pair:
                e2e_traversed_edges.add(ek)
            for ek, rid in applied_edge_rules_for_pair:
                e2e_applied_cids[(ek, rid)].add(cid)
            if not exact:
                residual_concept_counts[cid] += 1
            all_attributions.append(attr)
            all_attr_stress_only.append(is_stress_only)
            all_attr_pure_seg_exact.append(is_pure_seg_exact)

    # Populate e2e_vacuous_rule_ids on each FamilyBranchRollup and emit advisories.
    updated_rollups: list[FamilyBranchRollup] = []
    for rollup in branch_rollups:
        ek = rollup.edge_key
        e2e_vac: tuple[str, ...] = ()
        if ek in e2e_traversed_edges:
            e2e_vac = tuple(
                pr.rule_id
                for pr in compiled_by_edge.get(ek, ())
                if not is_syllable_grammar_rule(pr)
                and len(e2e_applied_cids.get((ek, pr.rule_id), ())) == 0
            )
        if e2e_vac:
            advisories.append(
                f"e2e_vacuous_rule: Branch {ek} rule(s) {list(e2e_vac)} apply 0 times "
                "end-to-end from Root (bled by upstream clade rules or stale intermediate proto-lexicon)."
            )
            updated_rollups.append(
                rollup.model_copy(update={"e2e_vacuous_rule_ids": e2e_vac})
            )
        else:
            updated_rollups.append(rollup)
    branch_rollups = updated_rollups

    total_pairs = len(all_attributions)
    exact_pairs = sum(1 for a in all_attributions if a.exact_match)
    resid_pairs = total_pairs - exact_pairs
    e2e_stress_only_count = sum(1 for is_so in all_attr_stress_only if is_so)
    e2e_pure_seg_exact_count = sum(1 for ok in all_attr_pure_seg_exact if ok)
    e2e_rate = round(exact_pairs / float(total_pairs), 6) if total_pairs else 1.0
    seg_e2e_rate = (
        round(e2e_pure_seg_exact_count / float(total_pairs), 6)
        if total_pairs
        else 1.0
    )
    e2e_ned = round(
        sum(a.feature_ned for a in all_attributions) / float(total_pairs), 6
    ) if total_pairs else 0.0

    branch_div_counts: Counter[str] = Counter(
        a.first_diverging_branch
        for a in all_attributions
        if not a.exact_match and a.first_diverging_branch is not None
    )
    residuals_by_branch = dict(
        sorted(branch_div_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    )

    # Round-robin / stratified sampling across all leaves with residuals
    # (prioritizing segmental worst feature_ned per leaf per round) before max_residuals slicing.
    residuals_by_leaf: dict[str, list[tuple[int, LeafResidualAttribution, bool]]] = defaultdict(list)
    passing_indices: list[int] = []
    for idx, (attr, is_so) in enumerate(
        zip(all_attributions, all_attr_stress_only, strict=True)
    ):
        if not attr.exact_match:
            residuals_by_leaf[attr.leaf_id].append((idx, attr, is_so))
        else:
            passing_indices.append(idx)
    for lid_key in residuals_by_leaf:
        residuals_by_leaf[lid_key].sort(
            key=lambda rec: (1 if rec[2] else 0, -rec[1].feature_ned, rec[1].concept_id)
        )
    ordered_leaves = sorted(
        residuals_by_leaf.keys(),
        key=lambda lid_key: (
            all(rec[2] for rec in residuals_by_leaf[lid_key]),
            -len(residuals_by_leaf[lid_key]),
            lid_key,
        ),
    )
    round_robin_resid_indices: list[int] = []
    round_idx = 0
    while len(round_robin_resid_indices) < resid_pairs:
        added_any = False
        for lid_key in ordered_leaves:
            bucket = residuals_by_leaf[lid_key]
            if round_idx < len(bucket):
                round_robin_resid_indices.append(bucket[round_idx][0])
                added_any = True
        if not added_any:
            break
        round_idx += 1

    ordered_filter_indices = round_robin_resid_indices + passing_indices
    effective_failures_only = failures_only and not include_passing
    filtered_summary = filter_derivation_entries_exception_first(
        [
            {"exact_match": all_attributions[idx].exact_match, "idx": idx}
            for idx in ordered_filter_indices
        ],
        failures_only=failures_only,
        include_passing=include_passing,
        max_residuals=max_residuals,
    )
    selected_indices = [row["idx"] for row in filtered_summary["residuals"]]
    if not effective_failures_only:
        selected_indices.extend(row["idx"] for row in filtered_summary.get("passing", ()))
    filtered_attrs = tuple(all_attributions[idx] for idx in selected_indices)
    omitted_passing = int(filtered_summary["omitted_passing_count"])
    truncated_residuals = max(0, resid_pairs - len(filtered_summary["residuals"]))
    open_resid_concepts = tuple(
        cid for cid, _cnt in residual_concept_counts.most_common(30)
    )

    # Lightweight non-blocking R07 real_run_substance_v2 advisories (reusing branch results!)
    from cognate_reconstruction.evaluation.substance_critic import (
        evaluate_real_run_substance_v2,
    )

    substance_report = evaluate_real_run_substance_v2(
        workspace,
        precomputed_branch_verifications=branch_results_by_edge,
    )
    advisories.extend(substance_report.concise_advisories(max_items=8))

    return VerifyFamilyDerivationResult(
        rev=workspace.rev,
        evaluated_leaf_pairs=total_pairs,
        excluded_borrowed_count=total_excluded_borrowed,
        end_to_end_exact_match_count=exact_pairs,
        end_to_end_residual_count=resid_pairs,
        stress_only_residual_count=e2e_stress_only_count,
        end_to_end_exact_match_rate=e2e_rate,
        segmental_end_to_end_exact_match_rate=seg_e2e_rate,
        end_to_end_mean_feature_ned=e2e_ned,
        failures_only=effective_failures_only,
        omitted_passing_count=omitted_passing,
        truncated_residual_count=truncated_residuals,
        branch_rollups=tuple(branch_rollups),
        leaf_attributions=filtered_attrs,
        residuals_by_first_diverging_branch=residuals_by_branch,
        open_residual_concept_ids=open_resid_concepts,
        advisories=tuple(dict.fromkeys(advisories)),
    )


__all__ = [
    "resolve_branch_inherited_concepts",
    "verify_branch_derivation",
    "verify_family_derivation",
]
