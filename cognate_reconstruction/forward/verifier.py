"""Downward branch and whole-family forward derivation verifier + feeding/bleeding swap detector."""

from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, NoReturn

from cognate_reconstruction.forward.synthesizer import (
    ResolvedNodeForm,
    is_internal_proto_concept_clade_loan,
    resolve_node_forms,
    segments_match_target,
    stress_aware_feature_ned,
    taxon_has_explicit_stress,
)
from cognate_reconstruction.phonology.features import (
    STRESS_MARKS,
    apply_stress_mark,
    is_tone_token,
    strip_stress_from_segment,
    strip_stress_from_segments,
    strip_stress_marks,
)
from cognate_reconstruction.phonology.prosody import (
    DEFAULT_SYLLABLE_GRAMMAR,
    SyllableGrammar,
    normalize_stress_to_nucleus,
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
    filtered_summary = filter_derivation_entries_exception_first(
        [
            {"exact_match": unmasked_items[idx].exact_match, "idx": idx}
            for idx in ordered_indices
        ],
        failures_only=failures_only,
        include_passing=include_passing,
        max_residuals=max_residuals,
    )
    selected_indices = [row["idx"] for row in filtered_summary["residuals"]]
    if not effective_failures_only:
        selected_indices.extend(row["idx"] for row in filtered_summary.get("passing", ()))
    filtered_entries = tuple(unmasked_items[idx] for idx in selected_indices)
    omitted_passing = int(filtered_summary["omitted_passing_count"])
    truncated_residuals = max(0, resid_n - len(filtered_summary["residuals"]))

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
                        if inter_cg is None or inter_cg not in snap.cognate_clusters:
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
