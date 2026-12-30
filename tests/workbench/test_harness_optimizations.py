"""Unit tests for the 5 blind-workspace harness, tool-contract, and prompt optimizations."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cognate_reconstruction.agent.compaction import (
    CompactionNotebook,
    build_compaction_request_prompt,
    compute_compaction_thresholds,
)
from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.family_orchestrator import (
    FamilySessionContext,
    FamilySessionOrchestrator,
    build_initial_family_user_message,
)
from cognate_reconstruction.agent.instructions import (
    load_agent_instructions,
    load_family_workspace_instructions,
)
from cognate_reconstruction.agent.provider_config import (
    load_provider_options_and_harness,
)
from cognate_reconstruction.agent.providers.litellm_provider import LiteLLMProvider
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    LLMToolDefinition,
    MessageRole,
    ProviderResponse,
    ProviderResponseMetadata,
    ProviderUsage,
)
from cognate_reconstruction.agent.tools.chronology_tools import (
    EditBranchRulesArgs,
    edit_branch_rules,
)
from cognate_reconstruction.agent.tools.cognacy_tools import (
    EditCognateClustersArgs,
    edit_cognate_clusters_tool,
)
from cognate_reconstruction.agent.tools.contact_tools import (
    MarkBorrowingArgs,
    mark_borrowing_tool,
)
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    CommitNodeProtoLexiconArgs,
    WorkspaceGetAlignmentsArgs,
    WorkspaceTestProtoAssemblyArgs,
    commit_node_proto_lexicon,
    workspace_get_alignments,
    workspace_test_proto_assembly,
)
from cognate_reconstruction.agent.tools.topology_tools import (
    ProposeCladeArgs,
    propose_clade_tool,
)
from cognate_reconstruction.agent.tools.workspace_tools import (
    FinalizeReconstructionArgs,
    ReadLexiconSliceArgs,
    finalize_reconstruction,
    read_lexicon_slice,
)
from cognate_reconstruction.evaluation.substance_critic import (
    evaluate_real_run_substance_v2,
)
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
from cognate_reconstruction.schemas.phoneme_classes import (
    PhonemeClassDefinition,
    PhonemeClassFileSpec,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InitialPromptPriors,
    InputForm,
    LexemeParadigm,
    ParadigmCellForm,
    PartialStructuredPriors,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.workspace.cognacy import inspect_cognate_candidates
from cognate_reconstruction.workspace.state import FamilyWorkspace


def _mk_response(
    *,
    content: str = "",
    tool_calls: tuple[LLMToolCall, ...] = (),
    input_tokens: int = 8_000,
    output_tokens: int = 200,
) -> ProviderResponse:
    return ProviderResponse(
        message=LLMMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            tool_calls=tool_calls,
        ),
        metadata=ProviderResponseMetadata(
            provider_id="scripted",
            model_id="scripted/harness-opt",
            finish_reason="tool_calls" if tool_calls else "stop",
            usage=ProviderUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                cost_usd=0.001,
            ),
        ),
    )


def _build_3lang_65concept_wordlist() -> WordlistInput:
    """Build a realistic 3-taxon x 65-concept wordlist with phoneme classes (Run #1 scale)."""
    taxa = (
        TaxonSpec(taxon_id="West"),
        TaxonSpec(taxon_id="EastA"),
        TaxonSpec(taxon_id="EastB"),
    )
    concepts = tuple(f"C{i:03d}" for i in range(1, 66))
    stems = (
        ("p", "a", "t", "a"),
        ("t", "a", "k", "a"),
        ("k", "i", "n", "a"),
        ("m", "o", "l", "u"),
        ("s", "e", "r", "i"),
        ("n", "u", "p", "o"),
        ("l", "a", "m", "i"),
        ("r", "o", "t", "u"),
    )
    forms: list[InputForm] = []
    for idx, cid in enumerate(concepts):
        base = stems[idx % len(stems)]
        forms.append(InputForm(form_id=f"West:{cid}:1", taxon_id="West", concept_id=cid, segments=base))
        forms.append(
            InputForm(
                form_id=f"EastA:{cid}:1",
                taxon_id="EastA",
                concept_id=cid,
                segments=tuple("ts" if s == "t" else s for s in base),
            )
        )
        forms.append(
            InputForm(
                form_id=f"EastB:{cid}:1",
                taxon_id="EastB",
                concept_id=cid,
                segments=tuple("ʃ" if s == "s" else s for s in base),
            )
        )

    leaf_classes = PhonemeClassFileSpec(
        family_id="run1_scale",
        classes=(
            PhonemeClassDefinition(class_id="VOWEL", members=("a", "e", "i", "o", "u")),
            PhonemeClassDefinition(class_id="FRONT_VOWEL", members=("e", "i")),
            PhonemeClassDefinition(class_id="BACK_VOWEL", members=("o", "u")),
            PhonemeClassDefinition(class_id="STOP", members=("k", "p", "t")),
            PhonemeClassDefinition(class_id="FRICATIVE", members=("s", "ʃ")),
            PhonemeClassDefinition(class_id="AFFRICATE", members=("ts",)),
            PhonemeClassDefinition(class_id="NASAL", members=("m", "n")),
            PhonemeClassDefinition(class_id="LIQUID", members=("l", "r")),
            PhonemeClassDefinition(
                class_id="CONSONANT",
                members=("k", "l", "m", "n", "p", "r", "s", "t", "ts", "ʃ"),
            ),
        ),
    )
    return WordlistInput(
        dataset_id="run1_scale_3x65",
        taxa=taxa,
        concept_ids=concepts,
        forms=tuple(forms),
        leaf_phoneme_classes=leaf_classes,
    )


# ---------------------------------------------------------------------------
# Fix 1: Compact zero-loss build_initial_family_user_message
# ---------------------------------------------------------------------------


def test_compact_initial_family_user_message_size_and_zero_loss() -> None:
    # 1A. Realistic 3x65 attested dataset achieves massive byte reduction with zero loss.
    wl = _build_3lang_65concept_wordlist()
    ws = FamilyWorkspace(wl)
    raw_json_bytes = len(wl.model_dump_json().encode("utf-8"))
    compact_msg = build_initial_family_user_message(ws)
    compact_bytes = len(compact_msg.encode("utf-8"))

    assert compact_bytes < raw_json_bytes * 0.25, (
        f"Expected >75% reduction: compact={compact_bytes}B vs raw_json={raw_json_bytes}B"
    )
    assert "Reconstruct the language family `run1_scale_3x65`" in compact_msg
    assert "Taxa (3):" in compact_msg
    assert "- West [origin=attested]" in compact_msg
    assert "Concepts (65): C001, C002" in compact_msg
    assert "include_paradigms: False" in compact_msg
    assert "[LEAF_PHONEME_CLASSES]" in compact_msg
    assert "$FRONT_VOWEL: e i" in compact_msg
    assert "$STOP: k p t" in compact_msg
    assert "[LEXICON_PROFILE]" in compact_msg
    assert "[FORMS_GRID]" in compact_msg
    assert compact_msg.index("[LEXICON_PROFILE]") < compact_msg.index("[FORMS_GRID]")
    assert "[FORMS_TSV]" not in compact_msg
    assert "[FORM_META]" not in compact_msg
    assert "[FORMS_GRID_OVERFLOW:" not in compact_msg
    # Non-canonical IDs (West:C001:1) carry explicit ID tag before ' = ' preserving phoneme spacing
    for cid in wl.concept_ids:
        assert f"\n{cid}: West[West:{cid}:1] = " in compact_msg
    for form in wl.forms:
        expected_cell = f"{form.taxon_id}[{form.form_id}] = {' '.join(form.segments)}"
        assert expected_cell in compact_msg

    # 1B. Non-default promoted taxa, form metadata, paradigms, partial_priors, prompt_priors
    # are all preserved losslessly via [FORMS_GRID] + sparse [FORM_META].
    concepts10 = tuple(f"C{i:03d}" for i in range(1, 11))
    rich_forms: list[InputForm] = []
    for idx, cid in enumerate(concepts10):
        rich_forms.append(
            InputForm(
                form_id=f"Proto_Sub:{cid}:1",
                taxon_id="Proto_Sub",
                concept_id=cid,
                segments=("p", "a", "t", "a"),
                pos="N" if idx == 0 else None,
                origin="llm_reconstructed",
                candidate_rank=1,
                confidence=0.875,
                ambiguous_slots={1: ("a", "o")} if idx == 0 else {},
                witness_role="primary_proto",
                witness_support_count=2,
            )
        )
        rich_forms.append(
            InputForm(
                form_id=f"ISO:{cid}:1",
                taxon_id="ISO",
                concept_id=cid,
                segments=("p", "o", "t", "o"),
                pos="V" if idx == 1 else None,
                origin="attested",
            )
        )
    rich_forms.append(
        InputForm(
            form_id="Proto_Sub:C001:relic",
            taxon_id="Proto_Sub",
            concept_id="C001",
            segments=("p", "a", "t", "o"),
            origin="llm_reconstructed",
            candidate_rank=2,
            confidence=0.25,
            witness_role="relic_archaism",
            witness_support_count=1,
        )
    )
    wl_rich = WordlistInput(
        dataset_id="rich_promoted_demo",
        taxa=(
            TaxonSpec(
                taxon_id="Proto_Sub",
                origin="llm_reconstructed",
                subsession_id="sub_s1",
                member_leaf_ids=("L1", "L2"),
                subsession_checkpoint_ref="sub_s1/checkpoint.json",
                promoted_inventory=("a", "o", "p", "t"),
            ),
            TaxonSpec(taxon_id="ISO", origin="attested"),
        ),
        concept_ids=concepts10,
        forms=tuple(rich_forms),
        leaf_phoneme_classes=PhonemeClassFileSpec(
            classes=(
                PhonemeClassDefinition(
                    class_id="VOWEL",
                    members=("a", "o"),
                    scope_node_ids=("ISO",),
                ),
            )
        ),
        include_paradigms=True,
        paradigms=(
            LexemeParadigm(
                variety_id="ISO",
                concept_id="C001",
                cells=(
                    ParadigmCellForm(
                        cell_form_id="ISO:C001:SG",
                        cell_id="NOM.SG",
                        is_citation=True,
                        segments=("p", "o", "t", "o"),
                    ),
                ),
            ),
        ),
        partial_priors=PartialStructuredPriors(
            initial_tree_newick="(Proto_Sub,ISO)Root;",
            known_loan_form_ids=frozenset({"ISO:C010:1"}),
        ),
        prompt_priors=InitialPromptPriors(
            free_text="ISO shows archaic final vowel retention.",
            source_label="field_notes",
        ),
    )
    msg_rich = build_initial_family_user_message(FamilyWorkspace(wl_rich))

    assert "subsession_id=sub_s1" in msg_rich
    assert "member_leaf_ids=[L1, L2]" in msg_rich
    assert "promoted_inventory=[a o p t]" in msg_rich
    assert "subsession_checkpoint_ref=sub_s1/checkpoint.json" in msg_rich
    assert "$VOWEL [scope=ISO]: a o" in msg_rich
    assert "[FORMS_GRID]" in msg_rich
    assert "[FORM_META]" in msg_rich
    assert msg_rich.index("[FORMS_GRID]") < msg_rich.index("[FORM_META]")
    assert (
        "C001: Proto_Sub[Proto_Sub:C001:1] = p a t a | "
        "Proto_Sub[Proto_Sub:C001:relic] = p a t o | ISO[ISO:C001:1] = p o t o"
        in msg_rich
    )

    # Parse back sparse [FORM_META] section: ONLY non-default forms appear!
    meta_by_fid: dict[str, dict[str, Any]] = {}
    in_meta = False
    for line in msg_rich.splitlines():
        if line == "[FORM_META]":
            in_meta = True
            continue
        if in_meta:
            if not line or line.startswith("["):
                in_meta = False
                continue
            fid, meta_json = line.split("\t", 1)
            meta_by_fid[fid] = json.loads(meta_json)

    assert meta_by_fid["Proto_Sub:C001:1"] == {
        "origin": "llm_reconstructed",
        "pos": "N",
        "candidate_rank": 1,
        "confidence": 0.875,
        "ambiguous_slots": {"1": ["a", "o"]},
        "witness_role": "primary_proto",
        "witness_support_count": 2,
    }
    # Attested form with default fields is OMITTED from sparse [FORM_META]
    assert "ISO:C001:1" not in meta_by_fid
    # Attested form with non-default pos DOES appear in [FORM_META]
    assert meta_by_fid["ISO:C002:1"] == {"pos": "V"}
    # Relic archaism preserved losslessly
    assert meta_by_fid["Proto_Sub:C001:relic"]["witness_role"] == "relic_archaism"

    assert "[PARADIGMS]" in msg_rich
    assert "inspect_paradigms" in msg_rich
    assert "[PARTIAL_STRUCTURED_PRIORS]" in msg_rich
    assert '"initial_tree_newick":"(Proto_Sub,ISO)Root;"' in msg_rich
    assert '"known_loan_form_ids":["ISO:C010:1"]' in msg_rich
    assert "cognate_clusters" not in msg_rich.split("[PARTIAL_STRUCTURED_PRIORS]", 1)[1].split("\n\n", 1)[0]
    assert "[INITIAL_LINGUIST_PRIORS source=field_notes]" in msg_rich
    assert "ISO shows archaic final vowel retention." in msg_rich


def test_forms_grid_canonical_spacing_doublets_and_non_canonical_tags() -> None:
    """Verify mandatory ' = ' spacing, ' / ' doublets, omitted missing cells, and mixed IDs."""
    concepts = tuple(f"CONCEPT_{i:03d}" for i in range(1, 11))
    taxa = (
        TaxonSpec(taxon_id="L01"),
        TaxonSpec(taxon_id="L02"),
        TaxonSpec(taxon_id="L03"),
    )
    forms: list[InputForm] = [
        InputForm(form_id="F_L01_CONCEPT_001_01", taxon_id="L01", concept_id="CONCEPT_001", segments=("k", "aː", "n", "aː", "n")),
        InputForm(form_id="F_L02_CONCEPT_001_01", taxon_id="L02", concept_id="CONCEPT_001", segments=("k", "a", "n", "a", "n")),
        InputForm(form_id="F_L03_CONCEPT_001_01", taxon_id="L03", concept_id="CONCEPT_001", segments=("k", "e", "n", "e", "n")),
        # Doublet cell in L02
        InputForm(form_id="F_L01_CONCEPT_002_01", taxon_id="L01", concept_id="CONCEPT_002", segments=("ts", "aː", "ts", "ɒ")),
        InputForm(form_id="F_L02_CONCEPT_002_01", taxon_id="L02", concept_id="CONCEPT_002", segments=("ts", "a", "ts", "a")),
        InputForm(form_id="F_L02_CONCEPT_002_02", taxon_id="L02", concept_id="CONCEPT_002", segments=("ts", "e", "ts", "e")),
        InputForm(form_id="F_L03_CONCEPT_002_01", taxon_id="L03", concept_id="CONCEPT_002", segments=("ts", "e", "ts", "e")),
        # Missing L02 cell -> omitted completely with no placeholder
        InputForm(form_id="F_L01_CONCEPT_003_01", taxon_id="L01", concept_id="CONCEPT_003", segments=("p", "a", "t", "a")),
        InputForm(form_id="F_L03_CONCEPT_003_01", taxon_id="L03", concept_id="CONCEPT_003", segments=("p", "e", "t", "e")),
    ]
    for cid in concepts[3:]:
        for tid in ("L01", "L02", "L03"):
            forms.append(
                InputForm(
                    form_id=f"F_{tid}_{cid}_01",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=("m", "a", "l", "a"),
                )
            )
    ws = FamilyWorkspace(
        WordlistInput(dataset_id="canonical_grid", taxa=taxa, concept_ids=concepts, forms=tuple(forms))
    )
    msg = build_initial_family_user_message(ws)
    assert "[FORM_META]" not in msg
    assert "CONCEPT_001: L01 = k aː n aː n | L02 = k a n a n | L03 = k e n e n" in msg
    assert "CONCEPT_002: L01 = ts aː ts ɒ | L02 = ts a ts a / ts e ts e | L03 = ts e ts e" in msg
    assert "CONCEPT_003: L01 = p a t a | L03 = p e t e" in msg
    assert "—" not in msg

    # Extract grid data lines and assert zero per-form '[...]' tags and mandatory ' = ' spacing
    grid_block = msg.split("[FORMS_GRID]\n", 1)[1]
    data_lines = [ln for ln in grid_block.splitlines() if ln and not ln.startswith("#")]
    assert len(data_lines) == 10
    for ln in data_lines:
        assert "[" not in ln and "]" not in ln
        _, _, body = ln.partition(": ")
        for cell in body.split(" | "):
            assert " = " in cell
            lhs, rhs = cell.split(" = ", 1)
            assert lhs in {"L01", "L02", "L03"}
            assert rhs == rhs.strip() and not rhs.startswith("=")

    # Mixed canonical + non-canonical forms (including non-canonical doublet + custom boundary tokens)
    mixed_forms = list(forms)
    mixed_forms[1] = InputForm(
        form_id="f_custom_L02",
        taxon_id="L02",
        concept_id="CONCEPT_001",
        segments=("k", "a", "n", "a", "n"),
        morphological_boundary_tokens=frozenset({"+"}),
    )
    mixed_forms[4] = InputForm(
        form_id="id1", taxon_id="L02", concept_id="CONCEPT_002", segments=("ts", "a", "ts", "a")
    )
    mixed_forms[5] = InputForm(
        form_id="id2", taxon_id="L02", concept_id="CONCEPT_002", segments=("ts", "e", "ts", "e")
    )
    ws_mixed = FamilyWorkspace(
        WordlistInput(dataset_id="mixed_grid", taxa=taxa, concept_ids=concepts, forms=tuple(mixed_forms))
    )
    msg_mixed = build_initial_family_user_message(ws_mixed)
    assert (
        "CONCEPT_001: L01 = k aː n aː n | L02[f_custom_L02] = k a n a n | L03 = k e n e n"
        in msg_mixed
    )
    assert (
        "CONCEPT_002: L01 = ts aː ts ɒ | L02[id1] = ts a ts a | L02[id2] = ts e ts e | L03 = ts e ts e"
        in msg_mixed
    )
    assert "[FORM_META]" in msg_mixed
    assert 'f_custom_L02\t{"morphological_boundary_tokens":["+"]}' in msg_mixed


def test_workspace_resolve_form_ref_and_tool_wiring() -> None:
    """Verify resolve_form_ref across canonical, shorthand, doublet #k, ambiguity, and all wired tools."""
    import pytest

    from cognate_reconstruction.workspace.cognacy import edit_cognate_clusters
    from cognate_reconstruction.workspace.contact import (
        check_loan_stratum,
        link_semantic_shift,
        mark_borrowing,
    )
    from cognate_reconstruction.workspace.lexical_repairs import (
        apply_morpheme_pattern,
        emend_form_orthography,
    )

    concepts = tuple(f"CONCEPT_{i:03d}" for i in range(1, 13))
    taxa = (TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L02"), TaxonSpec(taxon_id="L03"))
    forms: list[InputForm] = [
        # CONCEPT_001: custom non-canonical form_id on L01, canonical on L02/L03
        InputForm(form_id="custom_l01_c1", taxon_id="L01", concept_id="CONCEPT_001", segments=("p", "a", "t", "a")),
        InputForm(form_id="F_L02_CONCEPT_001_01", taxon_id="L02", concept_id="CONCEPT_001", segments=("p", "a", "t", "a")),
        InputForm(form_id="F_L03_CONCEPT_001_01", taxon_id="L03", concept_id="CONCEPT_001", segments=("p", "a", "t", "a")),
        # CONCEPT_002: doublet in L02
        InputForm(form_id="F_L01_CONCEPT_002_01", taxon_id="L01", concept_id="CONCEPT_002", segments=("k", "a", "n", "a")),
        InputForm(form_id="F_L02_CONCEPT_002_01", taxon_id="L02", concept_id="CONCEPT_002", segments=("k", "a", "n", "a")),
        InputForm(form_id="F_L02_CONCEPT_002_02", taxon_id="L02", concept_id="CONCEPT_002", segments=("q", "u", "r", "u")),
        InputForm(form_id="F_L03_CONCEPT_002_01", taxon_id="L03", concept_id="CONCEPT_002", segments=("k", "a", "n", "a")),
    ]
    # CONCEPT_003..CONCEPT_012: include recurring -t a suffix on L01 for morpheme pattern testing
    stems = (
        ("m", "a", "l", "u"),
        ("n", "o", "r", "i"),
        ("s", "e", "p", "a"),
        ("l", "i", "m", "o"),
        ("r", "u", "k", "e"),
        ("b", "a", "n", "o"),
        ("d", "o", "s", "i"),
        ("g", "e", "l", "u"),
        ("v", "i", "r", "a"),
        ("z", "o", "p", "e"),
    )
    for idx, cid in enumerate(concepts[2:]):
        st = stems[idx]
        l01_segs = (*st, "t", "a") if idx < 5 else st
        forms.append(InputForm(form_id=f"F_L01_{cid}_01", taxon_id="L01", concept_id=cid, segments=l01_segs))
        forms.append(InputForm(form_id=f"F_L02_{cid}_01", taxon_id="L02", concept_id=cid, segments=st))
        forms.append(InputForm(form_id=f"F_L03_{cid}_01", taxon_id="L03", concept_id=cid, segments=st))

    ws = FamilyWorkspace(
        WordlistInput(dataset_id="resolve_ref_demo", taxa=taxa, concept_ids=concepts, forms=tuple(forms))
    )

    # 1. Exact ID, canonical ID over non-canonical underlying ID, shorthand, doublet #k
    assert ws.resolve_form_ref("custom_l01_c1") == "custom_l01_c1"
    assert ws.resolve_form_ref("F_L01_CONCEPT_001_01") == "custom_l01_c1"
    assert ws.resolve_form_ref("L01:CONCEPT_001") == "custom_l01_c1"
    assert ws.resolve_form_ref("L01:CONCEPT_001#1") == "custom_l01_c1"
    assert ws.resolve_form_ref("F_L02_CONCEPT_002_02") == "F_L02_CONCEPT_002_02"
    assert ws.resolve_form_ref("L02:CONCEPT_002#1") == "F_L02_CONCEPT_002_01"
    assert ws.resolve_form_ref("L02:CONCEPT_002#2") == "F_L02_CONCEPT_002_02"

    # 2. Ambiguous doublet without #k raises ambiguous-form-reference
    with pytest.raises(ToolInputError) as exc_amb:
        ws.resolve_form_ref("L02:CONCEPT_002")
    assert exc_amb.value.code == "ambiguous-form-reference"
    assert "F_L02_CONCEPT_002_01" in (exc_amb.value.remediation or "")
    assert "L02:CONCEPT_002#1..#2" in (exc_amb.value.remediation or "")

    # 3. Unknown / out-of-range raises unknown-form
    with pytest.raises(ToolInputError) as exc_oob:
        ws.resolve_form_ref("L02:CONCEPT_002#3")
    assert exc_oob.value.code == "unknown-form"
    with pytest.raises(ToolInputError) as exc_unk:
        ws.resolve_form_ref("L99:CONCEPT_999")
    assert exc_unk.value.code == "unknown-form"

    # 4. End-to-end tool wiring with shorthand refs
    stratum = check_loan_stratum(ws, form_id="L02:CONCEPT_002#2")
    assert stratum.form_id == "F_L02_CONCEPT_002_02"

    b_res = mark_borrowing(
        ws,
        rationale="Quarantine divergent L02 doublet #2 containing marginal uvular q.",
        form_id="L02:CONCEPT_002#2",
        status="borrowed",
        donor="?",
    )
    assert b_res.form_id == "F_L02_CONCEPT_002_02"

    s_res = link_semantic_shift(
        ws,
        rationale="Link cross-concept reflex between CONCEPT_008 and CONCEPT_009.",
        source_concept_id="CONCEPT_008",
        target_concept_id="CONCEPT_009",
        linked_form_ids=("L01:CONCEPT_008", "L02:CONCEPT_009"),
        root_concept_candidates=("CONCEPT_008", "CONCEPT_009"),
        preferred_root_concept_id="CONCEPT_008",
    )
    assert s_res.linked_form_ids == ("F_L01_CONCEPT_008_01", "F_L02_CONCEPT_009_01")

    cg_res = edit_cognate_clusters(
        ws,
        rationale="Merge L01 and L02 reflexes on CONCEPT_001 via shorthand refs.",
        concept_id="CONCEPT_001",
        action="merge_forms",
        form_ids=("L01:CONCEPT_001", "L02:CONCEPT_001"),
    )
    assert any(
        {"custom_l01_c1", "F_L02_CONCEPT_001_01"} <= set(cg.form_ids)
        for cg in cg_res.updated_clusters
    )

    em_res = emend_form_orthography(
        ws,
        rationale="Correct verified fieldwork typo on L01 CONCEPT_010 stem vowel.",
        ruling_out_untouched_retention="All sister languages attest /e/ in this position with zero regular shift.",
        ruling_out_unrecognized_conditioning="No adjacent palatal or nasal trigger exists in this environment.",
        ruling_out_borrowing_or_analogy="No donor language or paradigm neighbor has this vowel quality.",
        form_id="L01:CONCEPT_010",
        error_kind="ocr_glitch",
        original_segments=("g", "e", "l", "u"),
        emended_segments=("g", "a", "l", "u"),
    )
    assert em_res.form_id == "F_L01_CONCEPT_010_01"

    mp_res = apply_morpheme_pattern(
        ws,
        rationale="Commit recurring -t a suffix across L01 while excluding root-internal CONCEPT_001 via shorthand ref.",
        language_id="L01",
        pattern_kind="suffix",
        affix_segments=("t", "a"),
        exclude_form_ids=("L01:CONCEPT_001",),
        exclude_rationales={"L01:CONCEPT_001": "Root-internal -ta across all sister languages."},
        dry_run=False,
    )
    assert mp_res.excluded_count == 1
    assert "custom_l01_c1" not in mp_res.affected_form_ids
    assert mp_res.matched_count == 5
    assert mp_res.pattern_rule is not None
    assert mp_res.pattern_rule.exclude_form_ids == ("custom_l01_c1",)
    assert "custom_l01_c1" in mp_res.pattern_rule.exclude_rationales


def test_lexicon_profile_frequent_edges_rare_segments_and_doublets() -> None:
    """Verify [LEXICON_PROFILE] detects taxon-specific prefix/suffix edges, rare segs, and doublets."""
    concepts = tuple(f"C{i:03d}" for i in range(1, 26))
    taxa = (TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L02"), TaxonSpec(taxon_id="L03"))
    base_stems = (
        ("p", "o", "k", "u"),
        ("k", "i", "n", "e"),
        ("s", "u", "l", "o"),
        ("n", "e", "r", "i"),
        ("l", "o", "p", "u"),
        ("r", "i", "s", "e"),
        ("b", "u", "n", "o"),
        ("d", "e", "l", "i"),
    )
    forms: list[InputForm] = []
    for idx, cid in enumerate(concepts):
        st = base_stems[idx % len(base_stems)]
        # Make half of all stems end in shared inherited -a across ALL taxa (must NOT trigger frequent_edges!)
        shared = (*st[:3], "a") if idx % 2 == 0 else st
        # L01 attaches 2-seg suffix -t a on 8/25 forms (>= max(5, ceil(0.2*26))=6 and >= 2x median 0)
        l01_segs = (*shared, "t", "a") if idx < 8 else (
            ("q", *shared[1:]) if idx == 24 else shared
        )
        # L02 attaches 1-seg prefix m- on 7/25 forms (>= max(5, ceil(0.2*25))=5 and >= 2x median 0)
        l02_segs = ("m", *shared) if idx < 7 else shared
        l03_segs = shared
        forms.append(InputForm(form_id=f"F_L01_{cid}_01", taxon_id="L01", concept_id=cid, segments=l01_segs))
        forms.append(InputForm(form_id=f"F_L02_{cid}_01", taxon_id="L02", concept_id=cid, segments=l02_segs))
        forms.append(InputForm(form_id=f"F_L03_{cid}_01", taxon_id="L03", concept_id=cid, segments=l03_segs))
    # Add 1 doublet cell on L01 C020
    forms.append(
        InputForm(form_id="F_L01_C020_02", taxon_id="L01", concept_id="C020", segments=("v", "u", "r", "i"))
    )

    ws = FamilyWorkspace(
        WordlistInput(dataset_id="profile_demo", taxa=taxa, concept_ids=concepts, forms=tuple(forms))
    )
    msg = build_initial_family_user_message(ws)
    profile_block = msg.split("[LEXICON_PROFILE]\n", 1)[1].split("\n\n", 1)[0]
    lines_by_taxon = {ln.split(": ", 1)[0]: ln for ln in profile_block.splitlines()}

    assert "forms=26/25; doublets=1" in lines_by_taxon["L01"]
    assert "rare_segs=[" in lines_by_taxon["L01"] and "q (1)" in lines_by_taxon["L01"]
    assert "frequent_edges=[-t a (8/26)]" in lines_by_taxon["L01"]
    assert "-a (" not in lines_by_taxon["L01"]

    assert "forms=25/25" in lines_by_taxon["L02"]
    assert "doublets=" not in lines_by_taxon["L02"]
    assert "frequent_edges=[m- (7/25)]" in lines_by_taxon["L02"]

    assert "forms=25/25" in lines_by_taxon["L03"]
    assert "frequent_edges=" not in lines_by_taxon["L03"]


def test_forms_grid_overflow_and_read_lexicon_slice_filtering_pagination() -> None:
    """Verify max_inline_lexicon_tokens coverage-priority overflow + read_lexicon_slice filtering & status tags."""
    from cognate_reconstruction.agent.compaction import (
        InterruptibilityClass,
        classify_tool_interruptibility,
        is_mutating_tool,
    )
    from cognate_reconstruction.workspace.contact import mark_borrowing
    from cognate_reconstruction.workspace.lexical_repairs import (
        apply_morpheme_pattern,
        emend_form_orthography,
    )

    concepts = tuple(f"C{i:03d}" for i in range(1, 21))
    taxa = (TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L02"), TaxonSpec(taxon_id="L03"))
    forms: list[InputForm] = []
    for idx, cid in enumerate(concepts):
        if idx < 5:
            # Low-coverage concepts (1/3 taxa only)
            forms.append(
                InputForm(form_id=f"F_L01_{cid}_01", taxon_id="L01", concept_id=cid, segments=("z", "a", "m", "a"))
            )
        else:
            # High-coverage concepts (3/3 taxa); first 5 carry -t a suffix in L01
            l01_segs = ("p", "a", "k", "u", "t", "a") if idx < 10 else ("k", "i", "n", "o")
            l02_segs = ("q", "a", "k", "u") if idx == 10 else ("p", "a", "k", "u")
            l03_segs = ("p", "a", "k", "u")
            forms.append(InputForm(form_id=f"F_L01_{cid}_01", taxon_id="L01", concept_id=cid, segments=l01_segs))
            forms.append(InputForm(form_id=f"F_L02_{cid}_01", taxon_id="L02", concept_id=cid, segments=l02_segs))
            forms.append(InputForm(form_id=f"F_L03_{cid}_01", taxon_id="L03", concept_id=cid, segments=l03_segs))

    ws = FamilyWorkspace(
        WordlistInput(dataset_id="overflow_slice_demo", taxa=taxa, concept_ids=concepts, forms=tuple(forms))
    )

    # 1. Overflow prioritizes highest-taxon-coverage concepts (C006..C020) over 1-taxon concepts (C001..C005)
    msg_capped = build_initial_family_user_message(ws, max_inline_lexicon_tokens=320)
    assert "[FORMS_GRID_OVERFLOW: showed " in msg_capped
    assert "-> inspect via read_lexicon_slice]" in msg_capped
    overflow_line = next(
        ln for ln in msg_capped.splitlines() if ln.startswith("[FORMS_GRID_OVERFLOW:")
    )
    for low_cov_cid in ("C001", "C002", "C003", "C004", "C005"):
        assert low_cov_cid in overflow_line
        assert f"\n{low_cov_cid}: " not in msg_capped
    assert "\nC006: L01 = p a k u t a | L02 = p a k u | L03 = p a k u" in msg_capped

    # 2. Classification & prompt documentation check
    assert classify_tool_interruptibility("read_lexicon_slice") is InterruptibilityClass.C
    assert is_mutating_tool("read_lexicon_slice") is False
    prompt = load_family_workspace_instructions()
    assert "[FORMS_GRID]" in prompt
    assert "[LEXICON_PROFILE]" in prompt
    assert "read_lexicon_slice" in prompt

    # 3. Mutate workspace with borrowing, orthography emendation, and morpheme suffix stripping
    mark_borrowing(
        ws,
        rationale="Quarantine L02 C011 carrying exotic uvular q as borrowed.",
        form_id="L02:C011",
        status="borrowed",
        donor="?",
    )
    emend_form_orthography(
        ws,
        rationale="Correct verified transcription typo on L03 C012.",
        ruling_out_untouched_retention="No regular correspondence yields initial p here in other roots.",
        ruling_out_unrecognized_conditioning="Environment is identical to all non-mutated stems.",
        ruling_out_borrowing_or_analogy="No external donor or paradigm neighbor carries this variant.",
        form_id="L03:C012",
        error_kind="ocr_glitch",
        original_segments=("p", "a", "k", "u"),
        emended_segments=("b", "a", "k", "u"),
    )
    apply_morpheme_pattern(
        ws,
        rationale="Strip recurring -t a suffix across L01.",
        language_id="L01",
        pattern_kind="suffix",
        affix_segments=("t", "a"),
        dry_run=False,
    )

    # 4. read_lexicon_slice: inspect overflow concepts, active status tags, segment filters & pagination
    res_overflow = read_lexicon_slice(
        ReadLexiconSliceArgs(concept_ids=("C001", "C002")), ws, "slice-1"
    )
    assert res_overflow.total_matching_concepts == 2
    assert res_overflow.returned_concept_count == 2
    assert res_overflow.next_offset is None
    assert "C001: L01 = z a m a" in res_overflow.rendered_grid
    assert "C002: L01 = z a m a" in res_overflow.rendered_grid

    res_status = read_lexicon_slice(
        ReadLexiconSliceArgs(concept_ids=("C006", "C011", "C012")), ws, "slice-2"
    )
    assert "C006: L01 = p a k u [emended/stripped] | L02 = p a k u | L03 = p a k u" in res_status.rendered_grid
    assert "C011: L01 = k i n o | L02 = q a k u [borrowed] | L03 = p a k u" in res_status.rendered_grid
    assert "C012: L01 = k i n o | L02 = p a k u | L03 = b a k u [emended/stripped]" in res_status.rendered_grid

    res_contains = read_lexicon_slice(
        ReadLexiconSliceArgs(contains_segment="q"), ws, "slice-3"
    )
    assert res_contains.total_matching_concepts == 1
    assert res_contains.rendered_grid.startswith("C011: ")

    res_starts = read_lexicon_slice(
        ReadLexiconSliceArgs(taxon_ids=("L01",), starts_with=("z", "a")), ws, "slice-4"
    )
    assert res_starts.total_matching_concepts == 5
    assert "L02" not in res_starts.rendered_grid

    res_ends = read_lexicon_slice(
        ReadLexiconSliceArgs(taxon_ids=("L01",), ends_with=("n", "o")), ws, "slice-5"
    )
    assert res_ends.total_matching_concepts == 10

    # Pagination
    page1 = read_lexicon_slice(ReadLexiconSliceArgs(limit=6, offset=0), ws, "slice-p1")
    assert page1.total_matching_concepts == 20
    assert page1.returned_concept_count == 6
    assert page1.next_offset == 6
    page2 = read_lexicon_slice(ReadLexiconSliceArgs(limit=6, offset=6), ws, "slice-p2")
    assert page2.returned_concept_count == 6
    assert page2.next_offset == 12
    page4 = read_lexicon_slice(ReadLexiconSliceArgs(limit=6, offset=18), ws, "slice-p4")
    assert page4.returned_concept_count == 2
    assert page4.next_offset is None


# ---------------------------------------------------------------------------
# Fix 2: Eliminate silent omission in workspace_get_alignments
# ---------------------------------------------------------------------------


def test_get_alignments_reports_unaligned_concepts_without_silent_omission() -> None:
    concepts = tuple(f"C{i:03d}" for i in range(1, 13))
    base_stems = (
        ("p", "a", "t", "a"),
        ("t", "a", "k", "a"),
        ("k", "a", "n", "a"),
        ("m", "o", "t", "u"),
        ("s", "a", "l", "a"),
        ("n", "a", "m", "a"),
        ("l", "i", "p", "a"),
        ("r", "a", "t", "u"),
    )
    forms: list[InputForm] = []
    for idx, cid in enumerate(concepts[:8]):
        stem = base_stems[idx]
        forms.append(InputForm(form_id=f"A:{cid}:1", taxon_id="A", concept_id=cid, segments=stem))
        forms.append(InputForm(form_id=f"B:{cid}:1", taxon_id="B", concept_id=cid, segments=stem))
    # C009: completely divergent forms in A vs B -> singleton cognate clusters
    forms.append(InputForm(form_id="A:C009:1", taxon_id="A", concept_id="C009", segments=("p", "a", "t", "a")))
    forms.append(InputForm(form_id="B:C009:1", taxon_id="B", concept_id="C009", segments=("ʒ", "ø", "ʁ", "y")))
    # C010: attested only in child A
    forms.append(InputForm(form_id="A:C010:1", taxon_id="A", concept_id="C010", segments=("k", "u", "m", "a")))
    # C011: attested in both A and B, then B's form will be quarantined as borrowed
    forms.append(InputForm(form_id="A:C011:1", taxon_id="A", concept_id="C011", segments=("t", "o", "m", "a")))
    forms.append(InputForm(form_id="B:C011:1", taxon_id="B", concept_id="C011", segments=("t", "o", "m", "a")))
    # C012: cognate pair (used as control)
    forms.append(InputForm(form_id="A:C012:1", taxon_id="A", concept_id="C012", segments=("n", "o", "l", "a")))
    forms.append(InputForm(form_id="B:C012:1", taxon_id="B", concept_id="C012", segments=("n", "o", "l", "a")))

    wl = WordlistInput(
        dataset_id="unaligned_diag_test",
        taxa=(TaxonSpec(taxon_id="A"), TaxonSpec(taxon_id="B")),
        concept_ids=concepts,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)

    # Ensure C009 is split across singleton clusters even if bootstrap grouped them
    c009_clusters = [
        cg for cg in ws.current_snapshot.cognate_clusters.values() if cg.concept_id == "C009"
    ]
    if any(len(cg.form_ids) > 1 for cg in c009_clusters):
        edit_cognate_clusters_tool(
            EditCognateClustersArgs(
                rationale="Split C009 into singletons to test unaligned concept reporting.",
                concept_id="C009",
                action="split_form",
                form_ids=("B:C009:1",),
            ),
            ws,
            "split-c009",
        )

    # Quarantine B:C011:1 as borrowed
    mark_borrowing_tool(
        MarkBorrowingArgs(
            rationale="Quarantine B:C011:1 as borrowed to verify borrowing-quarantine reason.",
            form_id="B:C011:1",
            status="borrowed",
            donor="?",
        ),
        ws,
        "loan-c011",
    )

    res = workspace_get_alignments(
        WorkspaceGetAlignmentsArgs(
            node_id="Root",
            concept_ids=("C001", "C009", "C010", "C011"),
        ),
        ws,
        "get-aln-1",
    )

    assert [a.concept_id for a in res.alignments] == ["C001"]
    unaligned_by_c = {u.concept_id: u for u in res.unaligned_concepts}
    assert set(unaligned_by_c) == {"C009", "C010", "C011"}

    # C009: split across singleton cg* clusters
    u9 = unaligned_by_c["C009"]
    assert "split_across_singleton_cognate_clusters" in u9.reason
    assert "merge_forms" in u9.reason
    assert {cf.form_id for cf in u9.child_forms} == {"A:C009:1", "B:C009:1"}
    c9_clusters = {cf.cluster_id for cf in u9.child_forms}
    assert len(c9_clusters) == 2 and all(cid is not None for cid in c9_clusters)

    # C010: single child attested
    u10 = unaligned_by_c["C010"]
    assert "single_child_attested" in u10.reason
    assert [cf.form_id for cf in u10.child_forms] == ["A:C010:1"]

    # C011: excluded by borrowing quarantine — still surfaces both forms with borrowing_status!
    u11 = unaligned_by_c["C011"]
    assert "excluded_by_borrowing_quarantine" in u11.reason
    by_fid_11 = {cf.form_id: cf for cf in u11.child_forms}
    assert set(by_fid_11) == {"A:C011:1", "B:C011:1"}
    assert by_fid_11["A:C011:1"].borrowing_status is None
    assert by_fid_11["B:C011:1"].borrowing_status == "borrowed"
    assert "[borrowed-loan]" in by_fid_11["B:C011:1"].badge

    # Merging C009 moves it out of unaligned_concepts into alignments
    edit_cognate_clusters_tool(
        EditCognateClustersArgs(
            rationale="Merge C009 forms into one cognate cluster to verify alignment recovery.",
            concept_id="C009",
            action="merge_forms",
            form_ids=("A:C009:1", "B:C009:1"),
        ),
        ws,
        "merge-c009",
    )
    res_after = workspace_get_alignments(
        WorkspaceGetAlignmentsArgs(node_id="Root", concept_ids=("C001", "C009")),
        ws,
        "get-aln-2",
    )
    assert {a.concept_id for a in res_after.alignments} == {"C001", "C009"}
    assert res_after.unaligned_concepts == ()


# ---------------------------------------------------------------------------
# Fix 3: Smart conservative default residue witness in workspace_test_proto_assembly
# ---------------------------------------------------------------------------


def test_proto_assembly_defaults_to_conservative_witness() -> None:
    concepts = tuple(f"C{i:03d}" for i in range(1, 13))
    # Eroded_A is child_ids[0] and loses all codas; Conservative_B preserves all codas!
    conservative_forms = (
        ("p", "a", "t"),
        ("p", "i", "k"),
        ("t", "a", "n"),
        ("t", "o", "p"),
        ("k", "a", "m"),
        ("k", "u", "t"),
        ("m", "a", "n"),
        ("m", "o", "k"),
        ("n", "a", "p"),
        ("s", "a", "t"),
        ("l", "a", "k"),
        ("r", "o", "m"),
    )
    forms: list[InputForm] = []
    for cid, c_segs in zip(concepts, conservative_forms, strict=True):
        # Eroded_A drops the final consonant on every concept
        forms.append(
            InputForm(
                form_id=f"Eroded_A:{cid}:1",
                taxon_id="Eroded_A",
                concept_id=cid,
                segments=c_segs[:-1],
            )
        )
        forms.append(
            InputForm(
                form_id=f"Conservative_B:{cid}:1",
                taxon_id="Conservative_B",
                concept_id=cid,
                segments=c_segs,
            )
        )

    wl = WordlistInput(
        dataset_id="conservative_default_witness",
        taxa=(
            TaxonSpec(taxon_id="Eroded_A"),
            TaxonSpec(taxon_id="Conservative_B"),
        ),
        concept_ids=concepts,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)
    assert ws.current_snapshot.nodes["Root"].children == ("Eroded_A", "Conservative_B")

    # 1. Calling test_proto_assembly WITHOUT explicit residue_witness_child_id picks Conservative_B!
    res_auto = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root"),
        ws,
        "asm-auto",
    )
    hyp_auto = ws._node_hypotheses[res_auto.hypothesis_id]
    assert hyp_auto["residue_witness_child_id"] == "Conservative_B"
    assert not any("eroding_residue_witness" in adv for adv in res_auto.advisories)

    # 2. Explicit residue_witness_child_id="Eroded_A" still overrides cleanly and triggers advisory!
    res_explicit = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_witness_child_id="Eroded_A",
        ),
        ws,
        "asm-explicit",
    )
    hyp_explicit = ws._node_hypotheses[res_explicit.hypothesis_id]
    assert hyp_explicit["residue_witness_child_id"] == "Eroded_A"
    assert any("eroding_residue_witness" in adv for adv in res_explicit.advisories)


# ---------------------------------------------------------------------------
# Fix 4A: Real-time checkpoint flushing on rev advance & compaction
# ---------------------------------------------------------------------------


def test_realtime_checkpoint_flushing_on_rev_advance_and_compaction() -> None:
    concepts = tuple(f"C{i:03d}" for i in range(1, 11))
    forms = tuple(
        InputForm(form_id=f"{t}:{cid}:1", taxon_id=t, concept_id=cid, segments=("p", "a", "t", "a"))
        for cid in concepts
        for t in ("A", "B")
    )
    wl = WordlistInput(
        dataset_id="ckpt_flush_test",
        taxa=(TaxonSpec(taxon_id="A"), TaxonSpec(taxon_id="B")),
        concept_ids=concepts,
        forms=forms,
    )
    ws = FamilyWorkspace(wl)

    saves: list[dict[str, int]] = []

    def _record_ckpt(active_orch: FamilySessionOrchestrator) -> None:
        cp_state = active_orch.export_workspace_checkpoint_state()
        saves.append(
            {
                "turn": cp_state.turn_count,
                "rev": cp_state.latest_snapshot.rev,
                "compactions": cp_state.compaction_telemetry.total_compactions,
                "prompt_len": len(cp_state.prompt_messages),
            }
        )

    class _FlushProvider:
        def __init__(self) -> None:
            self.turn = 0

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            *,
            tool_choice: str = "auto",
        ) -> ProviderResponse:
            if any("[COMPACTION_REQUEST" in (m.content or "") for m in messages):
                nb = CompactionNotebook(
                    rev=ws.rev,
                    active_hypotheses_in_flight=("Verifying compaction checkpoint flush",),
                    ruled_out_ideas=(),
                    open_concept_puzzles=(),
                    immediate_next_steps=("Finish test cleanly",),
                )
                return _mk_response(content=nb.model_dump_json(), input_tokens=15_000)

            self.turn += 1
            if self.turn == 1:
                # Read-only turn (rev stays 0): must NOT trigger checkpoint flush
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t1-read",
                            name="read_working_board",
                            arguments={},
                        ),
                    ),
                    input_tokens=10_000,
                )
            if self.turn == 2:
                # Mutating turn (rev 0 -> 1): MUST flush checkpoint at end of turn!
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t2-focus",
                            name="set_board_focus",
                            arguments={
                                "rationale": "Advance workspace rev to verify real-time checkpoint flush.",
                                "node_ids": ["A"],
                            },
                        ),
                    ),
                    input_tokens=12_000,
                )
            if self.turn == 3:
                # Voluntary compaction turn: MUST flush checkpoint right after Phase B reset!
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t3-compact",
                            name="compact_context",
                            arguments={
                                "rationale": "Milestone boundary to test post-compaction checkpoint flush.",
                                "phase_completed": "Phase 1 complete",
                                "next_phase_focus": ["Root"],
                            },
                        ),
                    ),
                    input_tokens=14_000,
                )
            return _mk_response(content="Done testing real-time checkpoint flushes.")

    orch = FamilySessionOrchestrator(
        _FlushProvider(),  # type: ignore[arg-type]
        ws,
        checkpoint_callback=_record_ckpt,
    )
    res = orch.run()
    assert res.turn_count == 4
    # Exactly 2 saves: end of Turn 2 (rev=1) and right after Turn 3 compaction (compactions=1, prompt_len=4)
    assert len(saves) == 2
    assert saves[0] == {"turn": 2, "rev": 1, "compactions": 0, "prompt_len": 6}
    assert saves[1]["turn"] == 3
    assert saves[1]["compactions"] == 1
    assert saves[1]["prompt_len"] == 4


# ---------------------------------------------------------------------------
# Fix 4B: Post-repair finalize_reconstruction convergence + structural guards
# ---------------------------------------------------------------------------


def _build_imperfect_branch_workspace(*, matching_count: int = 4) -> FamilyWorkspace:
    """Build a 3-taxon workspace where Root->A has ``matching_count/10`` exact fit."""
    concepts = tuple(f"C{i:03d}" for i in range(1, 11))
    stems = (
        ("p", "a", "t", "a"),
        ("p", "o", "t", "a"),
        ("p", "u", "t", "a"),
        ("p", "i", "t", "a"),
        ("p", "e", "t", "a"),
        ("k", "a", "n", "a"),
        ("k", "o", "n", "a"),
        ("k", "u", "n", "a"),
        ("k", "i", "n", "a"),
        ("k", "e", "n", "a"),
    )
    forms: list[InputForm] = []
    for idx, (cid, segs) in enumerate(zip(concepts, stems, strict=True)):
        # Branch A: regular p>f on matching_count concepts, genuinely divergent high-NED residuals on the rest
        if idx < matching_count:
            a_segs = tuple("f" if s == "p" else s for s in segs)
        else:
            a_segs = ("q", "o", "z", "u", "m", "i")
        forms.append(InputForm(form_id=f"A:{cid}:1", taxon_id="A", concept_id=cid, segments=a_segs))
        forms.append(InputForm(form_id=f"B:{cid}:1", taxon_id="B", concept_id=cid, segments=segs))
        forms.append(InputForm(form_id=f"C:{cid}:1", taxon_id="C", concept_id=cid, segments=segs))

    wl = WordlistInput(
        dataset_id="imperfect_branch_finalize",
        taxa=(TaxonSpec(taxon_id="A"), TaxonSpec(taxon_id="B"), TaxonSpec(taxon_id="C")),
        concept_ids=concepts,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)

    # Commit exact Root proto-lexicon matching B/C
    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            concept_overrides={cid: segs for cid, segs in zip(concepts, stems, strict=True)},
        ),
        ws,
        "asm-root",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Root proto-lexicon matching conservative B and C.",
            node_id="Root",
            hypothesis_id=asm.hypothesis_id,
        ),
        ws,
        "cm-root",
    )
    # Add real non-vacuous rule p > f on Root -> A (applies 5 times, leaves 10 - matching_count residuals)
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add labial spirantization p > f on Root -> A.",
            parent_id="Root",
            child_id="A",
            action="batch_set",
            rules=(
                {
                    "rationale": "Regular labial spirantization p > f.",
                    "rule_id": "A1",
                    "dsl": "p > f / _",
                },
            ),
        ),
        ws,
        "rules-a",
    )
    return ws


def test_post_repair_finalize_convergence_and_structural_guards() -> None:
    ws = _build_imperfect_branch_workspace(matching_count=4)

    # 1. Standalone evaluate_real_run_substance_v2 stays strictly blocking for < 0.50 exact fit!
    raw_report = evaluate_real_run_substance_v2(ws)
    assert raw_report.passed is False
    assert raw_report.blocking_count == 1
    assert raw_report.findings[0].check_kind == "forward_cascade_residual_mismatch"
    assert raw_report.findings[0].severity == "blocking"
    assert raw_report.findings[0].subject_id == "Root->A"
    assert raw_report.findings[0].edge_key == "Root->A"

    # 1b. Healthy 0.50–0.74 branches are advisory (NOT blocking) and finalize cleanly on Attempt #1!
    for advisory_matches in (5, 7):
        ws_adv = _build_imperfect_branch_workspace(matching_count=advisory_matches)
        adv_report = evaluate_real_run_substance_v2(ws_adv)
        assert adv_report.passed is True
        assert adv_report.blocking_count == 0
        assert adv_report.advisory_count == 1
        assert adv_report.findings[0].check_kind == "forward_cascade_residual_mismatch"
        assert adv_report.findings[0].severity == "advisory"
        assert adv_report.findings[0].subject_id == "Root->A"

        ctx_adv = FamilySessionContext(ws_adv, thresholds=compute_compaction_thresholds())
        fin_adv = finalize_reconstruction(
            FinalizeReconstructionArgs(
                rationale=f"Attempt #1 finalization with {advisory_matches}/10 exact branch fit.",
            ),
            ctx_adv,
            f"fin-adv-{advisory_matches}",
        )
        assert fin_adv.accepted is True
        assert fin_adv.status == "finalized"
        assert fin_adv.blocking_defects == ()
        assert len(fin_adv.advisory_warnings) == 1
        assert ctx_adv.finalize_rejection_count == 0

    # 1c. Branches >= 0.75 emit zero forward_cascade_residual_mismatch findings.
    ws_clean = _build_imperfect_branch_workspace(matching_count=8)
    clean_report = evaluate_real_run_substance_v2(ws_clean)
    assert clean_report.passed is True
    assert clean_report.blocking_count == 0
    assert clean_report.advisory_count == 0

    # 2. First finalize_reconstruction rejects (< 0.50) and increments finalize_rejection_count (0 -> 1).
    ctx = FamilySessionContext(ws, thresholds=compute_compaction_thresholds())
    assert ctx.finalize_rejection_count == 0
    fin1 = finalize_reconstruction(
        FinalizeReconstructionArgs(
            rationale="First finalization attempt before repair pass on imperfect Root->A branch.",
        ),
        ctx,
        "fin-1",
    )
    assert fin1.accepted is False
    assert fin1.status == "rejected"
    assert len(fin1.blocking_defects) == 1
    assert fin1.blocking_defects[0].subject_id == "Root->A"
    assert "Perform one concise repair pass" in fin1.summary
    assert "exact_match_rate < 0.50" in fin1.summary
    assert "downgraded to non-blocking advisories" in fin1.summary
    assert ctx.finalize_rejection_count == 1

    # 3. Structural defect (vacuous 0-application rule) MUST stay strictly blocking!
    #    Moreover, on Attempt #2 (prior_rejections == 1), an unimproved failing branch ('Root->A')
    #    stays blocking until measurable improvement OR Attempt #3+ (deadlock prevention).
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Append vacuous rule z > q to verify structural defects never downgrade.",
            parent_id="Root",
            child_id="A",
            action="append",
            rules=(
                {
                    "rationale": "Deliberately vacuous rule for guard test.",
                    "rule_id": "A_VAC",
                    "dsl": "z > q / _",
                },
            ),
        ),
        ws,
        "add-vacuous",
    )
    fin_vac = finalize_reconstruction(
        FinalizeReconstructionArgs(
            rationale="Second finalization attempt while a vacuous 0-application rule still exists and Root->A did not improve.",
        ),
        ctx,
        "fin-vac",
    )
    assert fin_vac.accepted is False
    assert fin_vac.status == "rejected"
    assert [f.subject_id for f in fin_vac.blocking_defects] == ["A_VAC", "Root->A"]
    assert ctx.finalize_rejection_count == 2

    # 3b. On Attempt #3 (prior_rejections == 2), empirical 'Root->A' downgrades to advisory while
    #     structural defect 'A_VAC' STILL stays strictly blocking!
    fin_vac3 = finalize_reconstruction(
        FinalizeReconstructionArgs(
            rationale="Third finalization attempt while vacuous rule A_VAC is still present.",
        ),
        ctx,
        "fin-vac-3",
    )
    assert fin_vac3.accepted is False
    assert fin_vac3.status == "rejected"
    assert [f.subject_id for f in fin_vac3.blocking_defects] == ["A_VAC"]
    assert any(
        f.check_kind == "forward_cascade_residual_mismatch"
        and f.subject_id == "Root->A"
        and f.severity == "advisory"
        for f in fin_vac3.advisory_warnings
    )
    assert ctx.finalize_rejection_count == 3

    # 4. Remove the vacuous rule -> now only empirical branch residual mismatch remains -> CONVERGES!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Remove vacuous 0-application rule A_VAC after repair check.",
            parent_id="Root",
            child_id="A",
            action="remove",
            target_rule_id="A_VAC",
        ),
        ws,
        "rm-vacuous",
    )
    fin_ok = finalize_reconstruction(
        FinalizeReconstructionArgs(
            rationale="Post-repair finalization after removing vacuous rule with honest residuals.",
            summary_notes="Converged cleanly after repair pass.",
        ),
        ctx,
        "fin-ok",
    )
    assert fin_ok.accepted is True
    assert fin_ok.status == "finalized"
    assert fin_ok.blocking_defects == ()
    assert fin_ok.substance_v2_report.passed is True
    assert any(
        f.check_kind == "forward_cascade_residual_mismatch"
        and f.subject_id == "Root->A"
        and f.severity == "advisory"
        for f in fin_ok.advisory_warnings
    )
    assert ws.current_snapshot.node_proto_lexicons["Root"].status == "finalized"

    # 5. Missing internal proto-lexicon is ALWAYS hard-blocking regardless of finalize_rejection_count!
    ws_missing = _build_imperfect_branch_workspace()
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Create uncommitted Proto_BC clade to verify missing_nodes is always blocking.",
            parent_id="Root",
            children=("B", "C"),
            proposed_node_id="Proto_BC",
        ),
        ws_missing,
        "prop-bc",
    )
    ctx_missing = FamilySessionContext(ws_missing, thresholds=compute_compaction_thresholds())
    ctx_missing.finalize_rejection_count = 3
    fin_miss = finalize_reconstruction(
        FinalizeReconstructionArgs(
            rationale="Attempt finalization with uncommitted Proto_BC subclade.",
        ),
        ctx_missing,
        "fin-miss",
    )
    assert fin_miss.accepted is False
    assert fin_miss.missing_proto_node_ids == ("Proto_BC",)

    # 6. finalize_rejection_count persists cleanly across v4.0 checkpoint export/resume!
    class _NoopProvider:
        def complete(self, *args: Any, **kwargs: Any) -> ProviderResponse:
            return _mk_response(content="noop")

    orch = FamilySessionOrchestrator(_NoopProvider(), ws_missing)  # type: ignore[arg-type]
    orch.session_context.finalize_rejection_count = 2
    cp_state = orch.export_workspace_checkpoint_state()
    assert cp_state.finalize_rejection_count == 2
    resumed = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        _NoopProvider(),  # type: ignore[arg-type]
        cp_state,
    )
    assert resumed.session_context.finalize_rejection_count == 2


# ---------------------------------------------------------------------------
# Fix 5: family_workspace_prompt.md 6-phase playbook, pacing & valid DSL
# ---------------------------------------------------------------------------


def test_family_workspace_prompt_contains_6_phase_playbook_and_valid_dsl() -> None:
    prompt = load_family_workspace_instructions()
    fixed_prompt = load_agent_instructions()
    assert prompt != fixed_prompt

    for expected_marker in (
        "## 8. Operational Pacing & Batching Discipline",
        "## 9. Concrete 6-Phase Execution Playbook",
        "### Phase 1",
        "### Phase 2",
        "### Phase 3",
        "### Phase 4",
        "### Phase 5",
        "### Phase 6",
        "unaligned_concepts",
        "inspect_cognate_candidates(include_cross_concept_shifts=True)",
        'action="merge_forms"|"split_form"|"eject_false_cognate"',
        "survey_node_dossier",
        "test_proto_assembly",
        "commit_node_proto_lexicon",
        "edit_branch_rules",
        "verify_branch_derivation",
        "check_loan_stratum",
        "finalize_reconstruction",
    ):
        assert expected_marker in prompt, f"Missing expected marker in family prompt: {expected_marker}"

    # Verify every concrete DSL example in Phase 5 parses cleanly via ForwardRuleEngine!
    engine = ForwardRuleEngine()
    dsl_examples = (
        "t > ts",
        "s > ts",
        "j > dʒ",
        "e > a",
        "o > ɒ",
        "s > ʃ / _ $FRONT_VOWEL",
        "a > aː / _ $CONSONANT",
        "f > v / _ #",
        "h > ∅ / _ #",
        "∅ > ə / $CONSONANT _ $CONSONANT",
    )
    for dsl in dsl_examples:
        assert f'"{dsl}"' in prompt
        parsed = engine.parse(dsl)
        assert parsed.dsl == dsl

    # Verify zero forbidden countdown / wrap-up pressure language
    forbidden_re = re.compile(
        r"turns?\s+(?:left|remaining)|final\s+turn|last\s+turn|"
        r"running\s+out\s+of\s+turns|wrap\s+up\s+now|"
        r"commit\s+immediately\s+before\s+turn|turn\s+\d+\s+of\s+\d+",
        re.IGNORECASE,
    )
    assert not forbidden_re.search(prompt)
    assert "Root -> Outgroup" in prompt
    assert "Mandatory Post-Rule `inspect_cognate_candidates` Re-Scan" in prompt
    assert "colexification" in prompt
    assert "Decisive Finalization" in prompt
    assert "downgraded to non-blocking advisories" in prompt


# ---------------------------------------------------------------------------
# Round-2 Item 1A: Colexification shifts & custom leaf_phoneme_classes
# ---------------------------------------------------------------------------


def test_inspect_cognate_candidates_colexification_and_custom_phoneme_classes() -> None:
    concepts = tuple(f"C{i:03d}" for i in range(1, 13))
    stems = (
        ("p", "a", "t", "a"),  # C001: retained across all 3 taxa; colexified into C002 in L01!
        ("k", "u", "n", "i"),  # C002: retained in L02/L03; replaced by C001 reflex in L01!
        ("m", "o", "l", "u"),
        ("s", "e", "r", "i"),
        ("n", "u", "p", "o"),
        ("l", "a", "m", "i"),
        ("r", "o", "t", "u"),
        ("t", "i", "k", "a"),
        ("d", "a", "n", "o"),
        ("s", "a", "k", "u"),
        ("n", "i", "t", "a"),
        ("l", "o", "m", "e"),
    )
    forms: list[InputForm] = []
    for idx, (cid, stem) in enumerate(zip(concepts, stems, strict=True)):
        # L01 applies a custom $LABIAL_TRIGGER rule: a > o / $LABIAL_TRIGGER _
        if cid == "C001":
            l01_segs = ("p", "o", "t", "a")
        elif cid == "C002":
            # Colexification shift: L01 uses its evolved C001 form ('p o t a') for C002 too!
            l01_segs = ("p", "o", "t", "a")
        else:
            l01_segs = stem
        forms.append(InputForm(form_id=f"L01:{cid}:1", taxon_id="L01", concept_id=cid, segments=l01_segs))
        forms.append(InputForm(form_id=f"L02:{cid}:1", taxon_id="L02", concept_id=cid, segments=stem))
        forms.append(InputForm(form_id=f"L03:{cid}:1", taxon_id="L03", concept_id=cid, segments=stem))

    wl = WordlistInput(
        dataset_id="colexification_custom_class_test",
        taxa=(TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L02"), TaxonSpec(taxon_id="L03")),
        concept_ids=concepts,
        forms=tuple(forms),
        leaf_phoneme_classes=PhonemeClassFileSpec(
            family_id="colex_test",
            classes=(
                PhonemeClassDefinition(class_id="LABIAL_TRIGGER", members=("p",)),
            ),
        ),
    )
    ws = FamilyWorkspace(wl)

    # Ensure C001 is a full-family 3-of-3 cluster and L01:C002:1 is split out of L02/L03's C002 cluster.
    edit_cognate_clusters_tool(
        EditCognateClustersArgs(
            rationale="Ensure C001 forms form a full-family 3-taxon cognate cluster.",
            concept_id="C001",
            action="merge_forms",
            form_ids=("L01:C001:1", "L02:C001:1", "L03:C001:1"),
        ),
        ws,
        "merge-c001",
    )
    c002_l01_cg = next(
        (cg for cg in ws.current_snapshot.cognate_clusters.values() if "L01:C002:1" in cg.form_ids),
        None,
    )
    if c002_l01_cg is not None and len(c002_l01_cg.form_ids) > 1:
        edit_cognate_clusters_tool(
            EditCognateClustersArgs(
                rationale="Keep shifted L01:C002:1 in its own cluster distinct from L02/L03.",
                concept_id="C002",
                action="split_form",
                form_ids=("L01:C002:1",),
            ),
            ws,
            "split-c002",
        )

    # Commit Root proto-lexicon and install a Root -> L01 rule using custom $LABIAL_TRIGGER class.
    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            concept_overrides={cid: segs for cid, segs in zip(concepts, stems, strict=True)},
        ),
        ws,
        "asm-colex-root",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Root proto-lexicon for colexification projection verification.",
            node_id="Root",
            hypothesis_id=asm.hypothesis_id,
        ),
        ws,
        "cm-colex-root",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install labial-conditioned vowel rounding using custom $LABIAL_TRIGGER.",
            parent_id="Root",
            child_id="L01",
            action="batch_set",
            rules=(
                {
                    "rationale": "Round a to o after custom $LABIAL_TRIGGER class.",
                    "rule_id": "L1",
                    "dsl": "a > o / $LABIAL_TRIGGER _",
                },
            ),
        ),
        ws,
        "rule-l01",
    )

    scan = inspect_cognate_candidates(ws, include_cross_concept_shifts=True)
    matched = [
        sc
        for sc in scan.cross_concept_shift_candidates
        if sc.source_concept_id == "C001"
        and sc.target_concept_id == "C002"
        and sc.candidate_form_id == "L01:C002:1"
    ]
    assert matched, f"Expected colexification shift C001->C002 in L01; got {scan.cross_concept_shift_candidates}"
    hit = matched[0]
    assert hit.feature_ned == 0.0
    assert hit.projected_segments == ("p", "o", "t", "a")
    assert hit.applied_rule_ids == ("L1",)
    assert "colexification" in hit.explanation
    assert "link_semantic_shift(" in hit.explanation
    assert "source_concept_id='C001'" in hit.explanation
    assert "target_concept_id='C002'" in hit.explanation
    assert "'L01:C002:1'" in hit.explanation
    assert "root_concept_candidates=['C001', 'C002']" in hit.explanation

    # Reverse check: full-family C001 must NOT be proposed as target from C002.
    assert not any(
        sc.target_concept_id == "C001" and sc.candidate_form_id == "L01:C001:1"
        for sc in scan.cross_concept_shift_candidates
    )


# ---------------------------------------------------------------------------
# Round-2 Item 1B: Singleton & cryptic/intra-family loan outliers
# ---------------------------------------------------------------------------


def test_inspect_cognate_candidates_singleton_and_cryptic_loan_outliers() -> None:
    concepts = tuple(f"C{i:03d}" for i in range(1, 31))
    base_pool = (
        ("p", "a", "t", "a"),
        ("p", "i", "k", "a"),
        ("t", "a", "n", "a"),
        ("t", "o", "p", "u"),
        ("k", "a", "m", "a"),
        ("k", "u", "t", "a"),
        ("m", "a", "n", "i"),
        ("m", "o", "k", "a"),
        ("n", "a", "p", "a"),
        ("s", "a", "t", "u"),
    )
    root_map: dict[str, tuple[str, ...]] = {}
    forms: list[InputForm] = []
    for idx, cid in enumerate(concepts):
        root_segs = base_pool[idx % len(base_pool)]
        if cid == "C005":
            root_segs = ("t", "a", "p", "a")
        elif cid == "C006":
            root_segs = ("k", "a", "t", "a")
        elif cid == "C007":
            root_segs = ("p", "a", "t", "a")
        elif cid == "C008":
            root_segs = ("k", "o", "t", "a")
        root_map[cid] = root_segs

        # Regular reflexes:
        # Root -> L01: k > x
        # Root -> Proto_BC: t > s
        # Proto_BC -> L02: p > f, k > ʔ, V > ∅ / _ # (final vowel apocope), t > ∅ / _ #
        l01_reg = tuple("x" if s == "k" else s for s in root_segs)
        bc_reg = tuple("s" if s == "t" else s for s in root_segs)
        l02_reg = tuple("f" if s == "p" else ("ʔ" if s == "k" else s) for s in bc_reg[:-1])
        l03_reg = bc_reg

        if cid == "C005":
            # Multi-member intra-family loan with minor post-loan drift:
            # pred L02 = ("s","a","f"), obs = ("t","a","b","a","r"):
            # fwd_ned = 0.439 >= 0.30, best_other_taxon_ned vs L01 ("t","a","p","a") = 0.207 in (0.15, 0.22]!
            l02_obs: tuple[str, ...] = ("t", "a", "b", "a", "r")
        elif cid == "C006":
            # Singleton cluster direct intra-family loan from L01 ("x","a","t","a") vs pred ("ʔ","a","s")
            # fwd_ned = 0.329 >= 0.30, best_other_taxon_ned = 0.0 <= 0.22
            l02_obs = ("x", "a", "t", "a")
        elif cid == "C007":
            # Singleton cluster external substrate loan carrying exotic marginal segment 'qʼ'
            # fwd_ned = 0.611 >= 0.30, best_other_taxon_ned = 0.431 > 0.22 -> exotic_segment_signals!
            l02_obs = ("qʼ", "ø", "ʁ", "y", "m", "a")
        elif cid == "C008":
            # Singleton early intra-family loan from L01 ("x","o","t","a") that then underwent
            # L02 apocope + final-t loss -> ("x","o"): best_other_taxon_ned = 0.50 > 0.22,
            # fwd_ned vs pred ("ʔ","o","s") = 0.36 >= 0.30, check_loan_stratum matches L01 at NED=0.0 <= 0.18!
            l02_obs = ("x", "o")
        else:
            l02_obs = l02_reg

        forms.append(InputForm(form_id=f"L01:{cid}:1", taxon_id="L01", concept_id=cid, segments=l01_reg))
        forms.append(InputForm(form_id=f"L02:{cid}:1", taxon_id="L02", concept_id=cid, segments=l02_obs))
        forms.append(InputForm(form_id=f"L03:{cid}:1", taxon_id="L03", concept_id=cid, segments=l03_reg))

    wl = WordlistInput(
        dataset_id="singleton_loan_outliers_test",
        taxa=(TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L02"), TaxonSpec(taxon_id="L03")),
        concept_ids=concepts,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)

    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Group L02 and L03 into Proto_BC based on shared t > s.",
            parent_id="Root",
            children=("L02", "L03"),
            proposed_node_id="Proto_BC",
            defining_rules=(
                {"rationale": "Shared dental assibilation t > s.", "rule_id": "BC1", "dsl": "t > s / _"},
            ),
        ),
        ws,
        "prop-bc",
    )

    # Ensure C005 is multi-member (all 3 merged), while C006/C007/C008 have L02 in singleton clusters!
    edit_cognate_clusters_tool(
        EditCognateClustersArgs(
            rationale="Place C005 L02 loan inside multi-member cluster to test relaxed 0.22 threshold.",
            concept_id="C005",
            action="merge_forms",
            form_ids=("L01:C005:1", "L02:C005:1", "L03:C005:1"),
        ),
        ws,
        "merge-c005",
    )
    for scid in ("C006", "C007", "C008"):
        fid = f"L02:{scid}:1"
        cg = next(
            (c for c in ws.current_snapshot.cognate_clusters.values() if fid in c.form_ids),
            None,
        )
        if cg is not None and len(cg.form_ids) > 1:
            edit_cognate_clusters_tool(
                EditCognateClustersArgs(
                    rationale=f"Keep {fid} in a singleton cluster to test singleton loan detection.",
                    concept_id=scid,
                    action="split_form",
                    form_ids=(fid,),
                ),
                ws,
                f"split-{scid}",
            )

    # Commit Proto_BC & Root proto-lexicons and install branch cascades.
    bc_overrides = {
        cid: tuple("s" if s == "t" else s for s in segs)
        for cid, segs in root_map.items()
    }
    asm_bc = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Proto_BC", concept_overrides=bc_overrides),
        ws,
        "asm-bc",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Proto_BC proto-lexicon.",
            node_id="Proto_BC",
            hypothesis_id=asm_bc.hypothesis_id,
        ),
        ws,
        "cm-bc",
    )
    asm_root = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", concept_overrides=root_map),
        ws,
        "asm-root",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Root proto-lexicon.",
            node_id="Root",
            hypothesis_id=asm_root.hypothesis_id,
        ),
        ws,
        "cm-root",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add k > x on Root -> L01.",
            parent_id="Root",
            child_id="L01",
            action="batch_set",
            rules=({"rationale": "Velar spirantization k > x.", "rule_id": "L1", "dsl": "k > x / _"},),
        ),
        ws,
        "r-l01",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add p > f, k > ʔ, final vowel apocope, and final-t loss on Proto_BC -> L02.",
            parent_id="Proto_BC",
            child_id="L02",
            action="batch_set",
            rules=(
                {"rationale": "Labial spirantization p > f.", "rule_id": "L2", "dsl": "p > f / _"},
                {"rationale": "Velar debuccalization k > ʔ.", "rule_id": "L3", "dsl": "k > ʔ / _"},
                {"rationale": "Final vowel apocope.", "rule_id": "L4", "operation": "delete", "dsl": "V > ∅ / _ #"},
                {"rationale": "Word-final t deletion.", "rule_id": "L5", "operation": "delete", "dsl": "t > ∅ / _ #"},
            ),
        ),
        ws,
        "r-l02",
    )

    scan = inspect_cognate_candidates(
        ws,
        concept_ids=("C005", "C006", "C007", "C008"),
        include_cross_concept_shifts=False,
    )
    by_fid = {o.form_id: o for o in scan.cluster_outliers}
    assert "L02:C005:1" in by_fid
    assert by_fid["L02:C005:1"].recommended_action == "check_loan_stratum"

    assert "L02:C006:1" in by_fid
    assert by_fid["L02:C006:1"].recommended_action == "check_loan_stratum"

    assert "L02:C007:1" in by_fid
    assert by_fid["L02:C007:1"].recommended_action == "check_loan_stratum"
    assert "exotic" in by_fid["L02:C007:1"].reason

    assert "L02:C008:1" in by_fid
    assert by_fid["L02:C008:1"].recommended_action == "check_loan_stratum"
    assert "donor stratum match L01" in by_fid["L02:C008:1"].reason


# ---------------------------------------------------------------------------
# Round-2 Item 2: Unaligned concept_overrides & auto-pruning unmatched P* claims
# ---------------------------------------------------------------------------


def test_proto_assembly_unaligned_concept_overrides_and_unmatched_pattern_pruning() -> None:
    import pytest

    concepts = tuple(f"C{i:03d}" for i in range(1, 11))
    forms: list[InputForm] = []
    for cid in concepts[:9]:
        forms.append(InputForm(form_id=f"A:{cid}:1", taxon_id="A", concept_id=cid, segments=("p", "a", "t", "a")))
        forms.append(InputForm(form_id=f"B:{cid}:1", taxon_id="B", concept_id=cid, segments=("p", "a", "t", "a")))
    # C010 has completely divergent forms -> unaligned singleton clusters
    forms.append(InputForm(form_id="A:C010:1", taxon_id="A", concept_id="C010", segments=("p", "a", "t", "a")))
    forms.append(InputForm(form_id="B:C010:1", taxon_id="B", concept_id="C010", segments=("ʒ", "ø", "ʁ", "y")))

    wl = WordlistInput(
        dataset_id="unaligned_overrides_and_prune",
        taxa=(TaxonSpec(taxon_id="A"), TaxonSpec(taxon_id="B")),
        concept_ids=concepts,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)

    # Ensure C010 is unaligned (split singletons)
    c10_cg = next(
        (cg for cg in ws.current_snapshot.cognate_clusters.values() if "B:C010:1" in cg.form_ids),
        None,
    )
    if c10_cg is not None and len(c10_cg.form_ids) > 1:
        edit_cognate_clusters_tool(
            EditCognateClustersArgs(
                rationale="Keep C010 split across singletons so it has 0 alignments at Root.",
                concept_id="C010",
                action="split_form",
                form_ids=("B:C010:1",),
            ),
            ws,
            "split-c010",
        )

    # 1. Baseline assembly has 9 aligned concepts (missing unaligned C010)
    base_res = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root"),
        ws,
        "asm-base",
    )
    assert base_res.assembled_concept_count == 9
    assert "C010" not in ws._node_hypotheses[base_res.hypothesis_id]["proto_forms_by_concept"]

    # 2. Patch with concept_overrides for unaligned C010 + stale unmatched P999 claim!
    patched = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            base_hypothesis_id=base_res.hypothesis_id,
            shared_claims=({"pattern_id": "P999", "proto_segment": "p"},),
            concept_overrides={"C010": ("p", "a", "t", "a")},
        ),
        ws,
        "asm-patch",
    )
    assert patched.assembled_concept_count == 10
    assert patched.changed_concept_count == 1
    c10_preview = next((c for c in patched.concepts if c.concept_id == "C010"), None)
    assert c10_preview is not None
    assert c10_preview.top1_segments == ("p", "a", "t", "a")
    assert c10_preview.changed_from_base is True

    # Stale/nonexistent P999 claim was auto-pruned and surfaced in advisories!
    assert "P999" not in ws._node_hypotheses[patched.hypothesis_id]["claims_by_pattern"]
    assert any("Pruned unmatched pattern_id(s) ['P999']" in adv for adv in patched.advisories)

    # Committing patched hypothesis persists C010 and yields 0 orphaned_disposition findings!
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Root with unaligned C010 override and pruned stale P999.",
            node_id="Root",
            hypothesis_id=patched.hypothesis_id,
        ),
        ws,
        "cm-patch",
    )
    assert ws.current_snapshot.node_proto_lexicons["Root"].proto_forms_by_concept["C010"] == (
        "p",
        "a",
        "t",
        "a",
    )
    audit = evaluate_real_run_substance_v2(ws)
    assert audit.counts_by_check["orphaned_disposition"] == 0

    # 3. Unknown concept_id in concept_overrides raises ToolInputError(code="empty-scope")!
    with pytest.raises(ToolInputError) as exc_info:
        workspace_test_proto_assembly(
            WorkspaceTestProtoAssemblyArgs(
                node_id="Root",
                concept_overrides={"CONCEPT_DOES_NOT_EXIST": ("p", "a")},
            ),
            ws,
            "asm-bad-cid",
        )
    assert exc_info.value.code == "empty-scope"


# ---------------------------------------------------------------------------
# Round-2 Item 3: examples/sampling/inkling-2-mini.json _harness config
# ---------------------------------------------------------------------------


def test_inkling_2_mini_sampling_config_harness_watermark() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg_path = repo_root / "examples/sampling/inkling-2-mini.json"
    options, harness = load_provider_options_and_harness(cfg_path)

    assert "_harness" not in options
    assert options["max_tokens"] == 16384
    assert harness is not None
    assert harness.context_window_tokens == 500096
    # No static default watermark is hardcoded: single-slot runs use the standard 400k ceiling
    # while multi-slot Unsloth Studio loads derive a per-slot watermark dynamically during preflight.
    assert harness.default_compaction_watermark_tokens is None

    # Both the standard 400k single-slot ceiling and the 4-slot auto watermark (115022) validate cleanly
    harness.validate_watermark(400_000, max_tokens=options["max_tokens"])
    harness.validate_watermark(115_022, max_tokens=options["max_tokens"])
    thresholds_single = compute_compaction_thresholds(400_000)
    assert thresholds_single.opportunistic_soft_watermark == 330_000
    assert thresholds_single.hard_reserve_watermark == 388_000
    thresholds = compute_compaction_thresholds(115_022)
    assert thresholds.opportunistic_soft_watermark == 94_893
    assert thresholds.hard_reserve_watermark == 103_022

    # Phase-A compaction prompt explicitly instructs concise <= 400-token thinking
    ws_tiny = FamilyWorkspace(_build_3lang_65concept_wordlist())
    comp_prompt = build_compaction_request_prompt(
        ws_tiny,
        reason="prespill",
        deferred_calls=(),
        thresholds=thresholds,
    )
    assert "Keep internal thinking brief (<= 400 tokens)" in comp_prompt


# ---------------------------------------------------------------------------
# Round-3 Polish Item 1: Standalone traversal.checkpoint import (no cycle)
# ---------------------------------------------------------------------------


def test_standalone_checkpoint_import_no_circular_error() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from cognate_reconstruction.traversal.checkpoint import "
            "FamilyCheckpoint, CheckpointStore, WorkspaceSessionCheckpoint; "
            "print(FamilyCheckpoint.__name__, CheckpointStore.__name__)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Circular import failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "FamilyCheckpoint CheckpointStore" in proc.stdout


# ---------------------------------------------------------------------------
# Round-3 Polish Item 2: Per-taxon asymmetric donor-phoneme loan signal (rev=0)
# ---------------------------------------------------------------------------


def test_inspect_cognate_candidates_asymmetric_donor_phoneme_loan_at_rev0() -> None:
    concepts = tuple(f"C{i:03d}" for i in range(1, 36))
    # 35 concepts * 4 tokens = 140 tokens per taxon -> 2 'ts' tokens in 1 form in L01 = 1.43% <= 1.5%,
    # while 'ts' occurs in >= 12 tokens (~8.6% >= 2.5%) in donor L02/L03!
    stems = (
        ("t", "a", "k", "a"),
        ("p", "a", "t", "a"),
        ("k", "o", "t", "u"),
        ("m", "a", "n", "i"),
        ("p", "o", "l", "u"),
    )
    forms: list[InputForm] = []
    for idx, cid in enumerate(concepts):
        if cid == "C035":
            # Loanword into L01 carrying donor-characteristic affricate 'ts' twice in 1 form!
            forms.append(
                InputForm(
                    form_id="L01:C035:1",
                    taxon_id="L01",
                    concept_id="C035",
                    segments=("ts", "aː", "ts", "ɒ"),
                )
            )
            forms.append(
                InputForm(
                    form_id="L02:C035:1",
                    taxon_id="L02",
                    concept_id="C035",
                    segments=("ts", "aː", "ts", "ɒ"),
                )
            )
            forms.append(
                InputForm(
                    form_id="L03:C035:1",
                    taxon_id="L03",
                    concept_id="C035",
                    segments=("ts", "aː", "ts", "ɒ"),
                )
            )
            continue

        base = stems[idx % len(stems)]
        # L01 keeps 't'; L02 & L03 shifted t > ts (so 'ts' has > 20 tokens in L02/L03, 0 inherited in L01)
        bc_segs = tuple("ts" if s == "t" else s for s in base)
        forms.append(InputForm(form_id=f"L01:{cid}:1", taxon_id="L01", concept_id=cid, segments=base))
        forms.append(InputForm(form_id=f"L02:{cid}:1", taxon_id="L02", concept_id=cid, segments=bc_segs))
        forms.append(InputForm(form_id=f"L03:{cid}:1", taxon_id="L03", concept_id=cid, segments=bc_segs))

    wl = WordlistInput(
        dataset_id="asymmetric_donor_phoneme_rev0",
        taxa=(TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L02"), TaxonSpec(taxon_id="L03")),
        concept_ids=concepts,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)
    assert ws.rev == 0

    scan = inspect_cognate_candidates(ws, include_cross_concept_shifts=False)
    asym_hits = [
        o for o in scan.cluster_outliers if "asymmetric donor-phoneme" in o.reason
    ]
    assert [o.form_id for o in asym_hits] == ["L01:C035:1"]
    hit = asym_hits[0]
    assert hit.recommended_action == "check_loan_stratum"
    assert "'ts'" in hit.reason
    assert "L01" in hit.reason
    assert "L02:C035:1" in hit.reason or "L03:C035:1" in hit.reason
    assert "NED=0.000" in hit.reason


# ---------------------------------------------------------------------------
# Round-3 Polish Item 3: Meillet per-missing-concept descendant fallback
# ---------------------------------------------------------------------------


def test_meillet_per_missing_concept_descendant_witness_fallback_at_root() -> None:
    concepts = tuple(f"C{i:03d}" for i in range(1, 13))
    stems = (
        ("p", "a", "t", "a"),
        ("k", "a", "n", "a"),
        ("m", "o", "l", "u"),
        ("s", "e", "r", "i"),
        ("n", "u", "p", "o"),
        ("l", "a", "m", "i"),
        ("t", "a", "k", "a"),
        ("r", "o", "t", "u"),
        ("k", "i", "n", "a"),
        ("p", "o", "t", "u"),
        ("d", "a", "n", "o"),
        ("s", "a", "k", "u"),
    )
    forms: list[InputForm] = []
    for idx, (cid, stem) in enumerate(zip(concepts, stems, strict=True)):
        if idx < 6:
            # C001..C006: retained in all 3 taxa -> Proto_BC commits these 6 concepts
            forms.append(InputForm(form_id=f"L01:{cid}:1", taxon_id="L01", concept_id=cid, segments=stem))
            forms.append(InputForm(form_id=f"L02:{cid}:1", taxon_id="L02", concept_id=cid, segments=stem))
            forms.append(InputForm(form_id=f"L03:{cid}:1", taxon_id="L03", concept_id=cid, segments=stem))
        elif idx < 10:
            # C007..C010: Meillet cognate in L01 (outgroup) + L02 only; L03 replaced with unrelated root!
            forms.append(InputForm(form_id=f"L01:{cid}:1", taxon_id="L01", concept_id=cid, segments=stem))
            forms.append(InputForm(form_id=f"L02:{cid}:1", taxon_id="L02", concept_id=cid, segments=stem))
            forms.append(
                InputForm(
                    form_id=f"L03:{cid}:1",
                    taxon_id="L03",
                    concept_id=cid,
                    segments=("ʒ", "ø", "ʁ", "y"),
                )
            )
        else:
            # C011..C012: Meillet cognate in L01 (outgroup) + L03 only; L02 replaced with unrelated root!
            forms.append(InputForm(form_id=f"L01:{cid}:1", taxon_id="L01", concept_id=cid, segments=stem))
            forms.append(
                InputForm(
                    form_id=f"L02:{cid}:1",
                    taxon_id="L02",
                    concept_id=cid,
                    segments=("ʒ", "ø", "ʁ", "y"),
                )
            )
            forms.append(InputForm(form_id=f"L03:{cid}:1", taxon_id="L03", concept_id=cid, segments=stem))

    wl = WordlistInput(
        dataset_id="meillet_fallback_root",
        taxa=(TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L02"), TaxonSpec(taxon_id="L03")),
        concept_ids=concepts,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)

    # Guarantee C007..C012 have 2-taxon cognate clusters (L01+L02 or L01+L03) and singleton replacements
    for cid in concepts[6:10]:
        edit_cognate_clusters_tool(
            EditCognateClustersArgs(
                rationale=f"Ensure L01+L02 share cognate cluster on {cid} while L03 is singleton.",
                concept_id=cid,
                action="merge_forms",
                form_ids=(f"L01:{cid}:1", f"L02:{cid}:1"),
            ),
            ws,
            f"m-{cid}",
        )
        cg_l3 = next(
            (c for c in ws.current_snapshot.cognate_clusters.values() if f"L03:{cid}:1" in c.form_ids),
            None,
        )
        if cg_l3 is not None and len(cg_l3.form_ids) > 1:
            edit_cognate_clusters_tool(
                EditCognateClustersArgs(
                    rationale=f"Keep L03 replacement singleton on {cid}.",
                    concept_id=cid,
                    action="split_form",
                    form_ids=(f"L03:{cid}:1",),
                ),
                ws,
                f"s-{cid}",
            )
    for cid in concepts[10:12]:
        edit_cognate_clusters_tool(
            EditCognateClustersArgs(
                rationale=f"Ensure L01+L03 share cognate cluster on {cid} while L02 is singleton.",
                concept_id=cid,
                action="merge_forms",
                form_ids=(f"L01:{cid}:1", f"L03:{cid}:1"),
            ),
            ws,
            f"m-{cid}",
        )
        cg_l2 = next(
            (c for c in ws.current_snapshot.cognate_clusters.values() if f"L02:{cid}:1" in c.form_ids),
            None,
        )
        if cg_l2 is not None and len(cg_l2.form_ids) > 1:
            edit_cognate_clusters_tool(
                EditCognateClustersArgs(
                    rationale=f"Keep L02 replacement singleton on {cid}.",
                    concept_id=cid,
                    action="split_form",
                    form_ids=(f"L02:{cid}:1",),
                ),
                ws,
                f"s-{cid}",
            )

    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_BC(L02, L03) subclade.",
            parent_id="Root",
            children=("L02", "L03"),
            proposed_node_id="Proto_BC",
        ),
        ws,
        "prop-bc-meillet",
    )

    # Assemble Proto_BC: C001..C006 align across both L02 & L03, AND under Dollo/Meillet
    # outgroup corroboration (Fix B1), C007..C012 (attested in 1 Proto_BC child + outgroup L01)
    # are also recovered directly at Proto_BC (12/12 concepts)!
    # Give C001 a distinct Proto_BC override ('b a t a') to verify proto takes precedence over raw leaves.
    asm_bc = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_BC",
            concept_overrides={"C001": ("b", "a", "t", "a")},
        ),
        ws,
        "asm-bc-meillet",
    )
    assert asm_bc.assembled_concept_count == 12
    # Also test Meillet per-missing-concept descendant witness fallback at Root when Proto_BC
    # carries only a partial 6/12 committed proto-lexicon (C001..C006):
    from cognate_reconstruction.schemas.workspace import NodeProtoLexiconState

    partial_bc_protos = {
        cid: ws._node_hypotheses[asm_bc.hypothesis_id]["proto_forms_by_concept"][cid]
        for cid in concepts[:6]
    }
    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Commit partial 6/12 Proto_BC proto-lexicon to verify Meillet fallback at Root.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                **snap.node_proto_lexicons,
                "Proto_BC": NodeProtoLexiconState(
                    node_id="Proto_BC",
                    hypothesis_id=asm_bc.hypothesis_id,
                    committed_at_rev=snap.rev + 1,
                    proto_forms_by_concept=partial_bc_protos,
                    reconstructed_concept_count=len(partial_bc_protos),
                    total_target_concepts=len(concepts),
                    unaccounted_column_rate=0.0,
                    status="draft",
                ),
            }
        },
    )

    # At Root, Proto_BC's committed proto-forms apply to C001..C006 AND descendant leaf witnesses
    # automatically fill C007..C012 (so Root aligns & reconstructs ALL 12/12 concepts)!
    alns_root = workspace_get_alignments(
        WorkspaceGetAlignmentsArgs(node_id="Root", concept_ids=("C001", "C007", "C011")),
        ws,
        "aln-root-meillet",
    )
    aln_by_c = {a.concept_id: a for a in alns_root.alignments}
    assert set(aln_by_c) == {"C001", "C007", "C011"}
    assert alns_root.unaligned_concepts == ()

    # C001 uses committed Proto_BC proto-form ('b a t a'), NOT raw leaf ('p a t a')!
    bc_row_c1 = next(r for r in aln_by_c["C001"].rows if r.taxon_id == "Proto_BC")
    assert tuple(s for s in bc_row_c1.aligned_segments if s is not None) == ("b", "a", "t", "a")
    # C007 uses L02 witness ('t a k a') and C011 uses L03 witness ('d a n o')!
    bc_row_c7 = next(r for r in aln_by_c["C007"].rows if r.taxon_id == "Proto_BC")
    assert bc_row_c7.form_id == "L02:C007:1"
    bc_row_c11 = next(r for r in aln_by_c["C011"].rows if r.taxon_id == "Proto_BC")
    assert bc_row_c11.form_id == "L03:C011:1"

    asm_root = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root"),
        ws,
        "asm-root-meillet",
    )
    assert asm_root.assembled_concept_count == 12


# ---------------------------------------------------------------------------
# CLI blind-workspace default budget resolution regression
# ---------------------------------------------------------------------------


def test_cli_blind_workspace_default_budget_resolution() -> None:
    from cognate_reconstruction import cli

    parser = cli._parser()

    # 1. Default blind-workspace invocation (no --max-turns / --max-tool-calls) -> (120, 320)!
    args_default = parser.parse_args(
        ["infer", "--mode", "blind-workspace", "--input", "x.json", "--model", "m"]
    )
    assert cli._resolve_blind_workspace_cli_budgets(args_default) == (120, 320)

    # 2. Cost or wall-time budget without explicit --max-turns -> (None, 320)!
    args_time = parser.parse_args(
        [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            "x.json",
            "--model",
            "m",
            "--max-run-seconds",
            "1800",
        ]
    )
    assert cli._resolve_blind_workspace_cli_budgets(args_time) == (None, 320)

    args_cost = parser.parse_args(
        [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            "x.json",
            "--model",
            "m",
            "--max-total-cost-usd",
            "5.0",
        ]
    )
    assert cli._resolve_blind_workspace_cli_budgets(args_cost) == (None, 320)

    # 3. Explicit 0 / 'none' removes caps -> (None, None)!
    args_zero = parser.parse_args(
        [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            "x.json",
            "--model",
            "m",
            "--max-turns",
            "0",
            "--max-tool-calls",
            "0",
        ]
    )
    assert cli._resolve_blind_workspace_cli_budgets(args_zero) == (None, None)

    args_none = parser.parse_args(
        [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            "x.json",
            "--model",
            "m",
            "--max-turns",
            "none",
            "--max-tool-calls",
            "none",
        ]
    )
    assert cli._resolve_blind_workspace_cli_budgets(args_none) == (None, None)

    # 4. Explicit positive limits are honored verbatim!
    args_explicit = parser.parse_args(
        [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            "x.json",
            "--model",
            "m",
            "--max-turns",
            "45",
            "--max-tool-calls",
            "150",
        ]
    )
    assert cli._resolve_blind_workspace_cli_budgets(args_explicit) == (45, 150)


# ---------------------------------------------------------------------------
# Round-4 Fix 1: LiteLLMProvider leaked <|content_invoke_tool_json|> recovery
# ---------------------------------------------------------------------------


def test_litellm_provider_recovers_leaked_tool_invoke_json_and_strips_control_markup() -> None:
    # 1. Single leaked undeclared tool call (exact Run #3 Turn 32 Unsloth Studio pattern)
    leaked_content = (
        '<|content_invoke_tool_json|>{"name":"grep_search",'
        '"args":{"query":"def edit_cognate_clusters"}}<|end_message|>'
    )
    responses_iter = iter(
        [
            {
                "id": "resp-1",
                "model": "openai/inkling-2-mini",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": leaked_content,
                            "tool_calls": [],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": 1050},
            },
            # 2. Multiple nested blocks + JSON-string "arguments" + prose + stray control tags
            {
                "id": "resp-2",
                "model": "openai/inkling-2-mini",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": (
                                "<|content_thinking|>Checking state."
                                '<|content_invoke_tool_json|>{"name":"edit_branch_rules",'
                                '"args":{"rules":[{"dsl":"t > ts"}]}}<|end_message|>'
                                '<|content_invoke_tool_json|>{"name":"read_working_board",'
                                '"arguments":"{\\"include_overflow_hints\\": true}"}<|end_message|>'
                                "<|message_model|>"
                            ),
                            "tool_calls": None,
                        },
                    }
                ],
                "usage": {"prompt_tokens": 1200, "completion_tokens": 80, "total_tokens": 1280},
            },
        ]
    )

    provider = LiteLLMProvider(
        "openai/inkling-2-mini",
        completion_fn=lambda **_kwargs: next(responses_iter),
    )

    r1 = provider.complete([LLMMessage(role=MessageRole.USER, content="hi")], ())
    assert r1.message.content is None
    assert len(r1.message.tool_calls) == 1
    assert r1.message.tool_calls[0].call_id == "call_recovered_0"
    assert r1.message.tool_calls[0].name == "grep_search"
    assert r1.message.tool_calls[0].arguments == {"query": "def edit_cognate_clusters"}

    r2 = provider.complete([LLMMessage(role=MessageRole.USER, content="hi")], ())
    assert r2.message.content == "Checking state."
    assert "<|" not in (r2.message.content or "")
    assert len(r2.message.tool_calls) == 2
    assert r2.message.tool_calls[0].call_id == "call_recovered_0"
    assert r2.message.tool_calls[0].name == "edit_branch_rules"
    assert r2.message.tool_calls[0].arguments == {"rules": [{"dsl": "t > ts"}]}
    assert r2.message.tool_calls[1].call_id == "call_recovered_1"
    assert r2.message.tool_calls[1].name == "read_working_board"
    assert r2.message.tool_calls[1].arguments == {"include_overflow_hints": True}

    # 3. End-to-end inside FamilySessionOrchestrator: leaked grep_search returns unknown-tool error
    #    and lets the session continue cleanly instead of terminating!
    ws = FamilyWorkspace(_build_3lang_65concept_wordlist())
    turn_idx = 0

    def _e2e_completion(**_kwargs: Any) -> dict[str, Any]:
        nonlocal turn_idx
        turn_idx += 1
        if turn_idx == 1:
            return {
                "id": "e2e-1",
                "model": "openai/inkling-2-mini",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": leaked_content, "tool_calls": []},
                    }
                ],
            }
        if turn_idx == 2:
            return {
                "id": "e2e-2",
                "model": "openai/inkling-2-mini",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "c-board",
                                    "type": "function",
                                    "function": {"name": "read_working_board", "arguments": "{}"},
                                }
                            ],
                        },
                    }
                ],
            }
        return {
            "id": "e2e-3",
            "model": "openai/inkling-2-mini",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Stopping.", "tool_calls": []},
                }
            ],
        }

    e2e_provider = LiteLLMProvider("openai/inkling-2-mini", completion_fn=_e2e_completion)
    orch = FamilySessionOrchestrator(e2e_provider, ws)
    res = orch.run()
    assert res.turn_count == 3
    tool_msgs = [m for m in res.prompt_messages if m.role is MessageRole.TOOL]
    assert tool_msgs[0].name == "grep_search"
    assert '"unknown-tool"' in (tool_msgs[0].content or "")
    assert tool_msgs[1].name == "read_working_board"
    assert '"ok":true' in (tool_msgs[1].content or "")
    assert all("<|" not in (m.content or "") for m in res.prompt_messages)


# ---------------------------------------------------------------------------
# Round-4 Fix 2: require_explicit_finalize + --resume trailing ASSISTANT guard
# ---------------------------------------------------------------------------


def test_require_explicit_finalize_and_resume_trailing_assistant_sanitization() -> None:
    concepts = tuple(f"C{i:03d}" for i in range(1, 11))
    forms = tuple(
        InputForm(form_id=f"{t}:{cid}:1", taxon_id=t, concept_id=cid, segments=("p", "a", "t", "a"))
        for cid in concepts
        for t in ("A", "B")
    )
    wl = WordlistInput(
        dataset_id="explicit_finalize_resume_test",
        taxa=(TaxonSpec(taxon_id="A"), TaxonSpec(taxon_id="B")),
        concept_ids=concepts,
        forms=forms,
    )
    ws = FamilyWorkspace(wl)

    # 1. require_explicit_finalize=True nudges plain-text turns, resets counter on tool call,
    #    and breaks cleanly after max_no_tool_turns consecutive no-tool turns!
    seen_user_prompts: list[str] = []

    class _FlakyStopProvider:
        def __init__(self) -> None:
            self.n = 0

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            *,
            tool_choice: str = "auto",
        ) -> ProviderResponse:
            self.n += 1
            if messages and messages[-1].role is MessageRole.USER:
                seen_user_prompts.append(messages[-1].content or "")
            if self.n == 1:
                return _mk_response(content="Draft reasoning without tool call.")
            if self.n == 2:
                # Recovers with a tool call -> resets consecutive_no_tool_turns to 0!
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="rec-1",
                            name="read_working_board",
                            arguments={},
                        ),
                    )
                )
            # Turns 3, 4, 5: 3 consecutive plain-text stops -> breaks cleanly at Turn 5
            return _mk_response(content=f"Plain text stop #{self.n}")

    orch = FamilySessionOrchestrator(
        _FlakyStopProvider(),  # type: ignore[arg-type]
        ws,
        require_explicit_finalize=True,
        max_no_tool_turns=3,
    )
    res = orch.run()
    assert res.finalized is False
    assert res.turn_count == 5
    assert res.tool_call_count == 1
    assert any("No registered workspace tool call was emitted" in txt for txt in seen_user_prompts)

    # 2. --resume from a checkpoint ending in ASSISTANT with raw leaked <|content_invoke_tool_json|>!
    ws_r = FamilyWorkspace(wl)
    leaked_raw = (
        '<|content_invoke_tool_json|>{"name":"grep_search",'
        '"args":{"query":"def link_semantic_shift"}}<|end_message|>'
    )
    orch_pre = FamilySessionOrchestrator(_FlakyStopProvider(), ws_r)  # type: ignore[arg-type]
    orch_pre._messages.append(
        LLMMessage(role=MessageRole.ASSISTANT, content=leaked_raw, tool_calls=())
    )
    cp_state = orch_pre.export_workspace_checkpoint_state()

    captured_resume_msgs: list[list[LLMMessage]] = []

    class _ResumeProvider:
        def __init__(self) -> None:
            self.n = 0

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            *,
            tool_choice: str = "auto",
        ) -> ProviderResponse:
            self.n += 1
            captured_resume_msgs.append(list(messages))
            if self.n == 1:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="res-board",
                            name="read_working_board",
                            arguments={},
                        ),
                    )
                )
            return _mk_response(content="Done after resume.")

    resumed_orch = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        _ResumeProvider(),  # type: ignore[arg-type]
        cp_state,
        require_explicit_finalize=False,
    )
    resumed_res = resumed_orch.run()
    assert resumed_res.tool_call_count == 1
    assert captured_resume_msgs
    first_prompt = captured_resume_msgs[0]
    assert first_prompt[-2].role is MessageRole.ASSISTANT
    assert first_prompt[-2].content == "[unregistered tool attempt omitted]"
    assert "<|" not in (first_prompt[-2].content or "")
    assert first_prompt[-1].role is MessageRole.USER
    assert "Session resumed before finalization" in (first_prompt[-1].content or "")
    assert "finalize_reconstruction" in (first_prompt[-1].content or "")


# ---------------------------------------------------------------------------
# Full-Tree Validated-Target Highlight Metric (synthphylo-eval-v2)
# ---------------------------------------------------------------------------


def test_full_tree_validated_target_penalizes_missed_clade_and_preserves_matched_slices() -> None:
    import pytest

    from cognate_reconstruction.evaluation.synthphylo_eval import (
        ProtoReconstructionEvaluation,
        SynthPhyloRunSubmission,
        evaluate_synthphylo_reconstruction,
    )
    from cognate_reconstruction.ingestion.synthphylo import (
        DEFAULT_SYNTHPHYLO_REGIME,
        DEFAULT_SYNTHPHYLO_VIEW,
        SynthPhyloBranchRulesFile,
        SynthPhyloDerivationTracesFile,
        SynthPhyloEventsFile,
        SynthPhyloMorphemeSlice,
        SynthPhyloProtoForm,
        SynthPhyloProtoLexicons,
        SynthPhyloTruthBundle,
        SynthPhyloViewValidity,
    )
    from cognate_reconstruction.schemas.historical import TargetValidity

    def _mk_pf(
        node_id: str,
        concept_id: str,
        tokens: tuple[str, ...],
        validity: TargetValidity,
    ) -> SynthPhyloProtoForm:
        return SynthPhyloProtoForm(
            form_id=f"{node_id}_{concept_id}",
            node_id=node_id,
            concept_id=concept_id,
            tokens=tokens,
            morpheme_slices=(
                SynthPhyloMorphemeSlice(
                    morph_id=f"M_{node_id}_{concept_id}",
                    etymon_id=f"E_{concept_id}",
                    start_index=1,
                    end_index=len(tokens),
                    tokens=tokens,
                ),
            ),
            etymon_id=f"E_{concept_id}",
            validity_by_view=(
                SynthPhyloViewValidity(
                    regime=DEFAULT_SYNTHPHYLO_REGIME,
                    view=DEFAULT_SYNTHPHYLO_VIEW,
                    validity=validity,
                ),
            ),
        )

    proto_forms = []
    for nid in ("Root", "N01", "N02"):
        proto_forms.extend(
            [
                _mk_pf(nid, "C01", ("p", "a", "t", "a"), TargetValidity.VALIDATED),
                _mk_pf(nid, "C02", ("t", "o", "p"), TargetValidity.VALIDATED),
                _mk_pf(nid, "C03", ("k", "i", "n"), TargetValidity.PROVISIONAL_PROXY),
            ]
        )

    truth = SynthPhyloTruthBundle(
        bundle_root="/tmp/full_tree_metric_test",
        truth_dir="/tmp/full_tree_metric_test/truth",
        family_id="FT_TEST",
        tree_newick="((L01,L02)N01,(L03,L04)N02)Root;",
        proto_lexicons=SynthPhyloProtoLexicons(
            schema_version="synthphylo-truth-v1.1",
            family_id="FT_TEST",
            dataset_id="FT_TEST",
            root_node_id="Root",
            newick="((L01,L02)N01,(L03,L04)N02)Root;",
            proto_forms=tuple(proto_forms),
            blind_leaf_id_map={"L01": "L01", "L02": "L02", "L03": "L03", "L04": "L04"},
        ),
        branch_rules=SynthPhyloBranchRulesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id="FT_TEST",
            rules=(),
        ),
        events=SynthPhyloEventsFile(
            schema_version="synthphylo-truth-v1.1",
            family_id="FT_TEST",
            events=(),
        ),
        derivation_traces=SynthPhyloDerivationTracesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id="FT_TEST",
            edges=(),
        ),
    )

    # Submitted tree matches Root and N01, but collapses/misses ground-truth clade N02.
    submission = SynthPhyloRunSubmission(
        dataset_id="FT_TEST",
        inferred_newick="((L01,L02)C_N01,L03,L04)C_Root;",
        node_proto_forms={
            "C_Root": {
                "C01": ("p", "a", "t", "a"),  # exact
                "C02": ("t", "o", "p"),       # exact
                # C03 (provisional_proxy) intentionally omitted
            },
            "C_N01": {
                "C01": ("p", "a", "t", "a"),  # exact
                "C02": ("t", "ɒ", "p"),       # near-miss (vowel feature diff only)
                # C03 (provisional_proxy) intentionally omitted
            },
        },
    )

    report = evaluate_synthphylo_reconstruction(truth, submission)
    pr = report.proto_reconstruction

    # Legacy matched-only slices remain unchanged (Root + N01 only; N02 excluded)
    assert pr.overall.count == 6
    assert pr.overall.evaluated_count == 4
    assert pr.overall.raw_exact_rate == pytest.approx(3 / 6)

    matched_vt = pr.by_target_validity["validated_target"]
    assert matched_vt.count == 4
    assert matched_vt.evaluated_count == 4
    assert matched_vt.raw_exact_rate == pytest.approx(3 / 4)

    # Full-tree slices include missed clade N02 with exact=0.0, token_ned=1.0, feature_ned=1.0
    assert pr.full_tree_overall is not None
    assert pr.full_tree_validated_target is not None

    ft_all = pr.full_tree_overall
    assert ft_all.count == 9
    assert ft_all.evaluated_count == 4
    assert ft_all.raw_exact_rate == pytest.approx(3 / 9)
    assert ft_all.raw_mean_feature_ned > pr.overall.raw_mean_feature_ned

    ft_vt = pr.full_tree_validated_target
    assert ft_vt.count == 6
    assert ft_vt.evaluated_count == 4
    assert ft_vt.raw_exact_rate == pytest.approx(3 / 6)
    assert ft_vt.raw_exact_rate < matched_vt.raw_exact_rate
    # Missed clade adds two 1.0 penalties; near-miss on N01:C02 has 0 < feat_ned < tok_ned
    expected_ft_vt_fned = (matched_vt.raw_mean_feature_ned * 4 + 2.0) / 6
    expected_ft_vt_tned = (matched_vt.raw_mean_token_ned * 4 + 2.0) / 6
    assert ft_vt.raw_mean_feature_ned == pytest.approx(expected_ft_vt_fned)
    assert ft_vt.raw_mean_token_ned == pytest.approx(expected_ft_vt_tned)
    assert matched_vt.raw_mean_feature_ned < ft_vt.raw_mean_feature_ned < ft_vt.raw_mean_token_ned

    # Backward compatibility: legacy serialized JSON without full_tree_* fields loads cleanly
    legacy_payload = pr.model_dump(mode="json")
    legacy_payload.pop("full_tree_overall")
    legacy_payload.pop("full_tree_validated_target")
    reloaded = ProtoReconstructionEvaluation.model_validate(legacy_payload)
    assert reloaded.full_tree_overall is None
    assert reloaded.full_tree_validated_target is None
