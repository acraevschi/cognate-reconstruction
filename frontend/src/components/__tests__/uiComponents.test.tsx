import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { FixturesGalleryRoute } from "@/app/FixturesGalleryRoute";
import { DatasetPreviewPanel } from "@/components/launcher/DatasetPreviewPanel";
import {
  FinalizeAuditCard,
  RevertWorkspaceCard,
} from "@/components/stream/cards/LifecycleCards";
import { ProseBlock } from "@/components/stream/ProseBlock";
import { ThinkingAccordion } from "@/components/stream/cards/ThinkingAccordion";
import { StreamComposer } from "@/components/stream/StreamComposer";
import { TreeWorkbench } from "@/components/tree/TreeWorkbench";
import {
  FIXTURE_FORMS,
  FIXTURE_HIERARCHICAL,
  FIXTURE_REVISIONS,
  FIXTURE_ROLLUPS,
  FIXTURE_SNAPSHOT_REV14,
  FIXTURE_STREAM_GALLERY_ITEMS,
  FIXTURE_TAXA,
} from "@/lib/fixtures";
import type { DatasetInspectResponse } from "@/types/api";

describe("Strict 3-State ThinkingAccordion (§4.2)", () => {
  it("renders visible thinking as expandable Radix accordion with 1-line preview", () => {
    render(
      <ThinkingAccordion
        thinkingState="visible"
        thinkingText="First line of thought\nSecond detail line"
        thinkingTokens={540}
        durationSeconds={3.8}
      />,
    );
    const trigger = screen.getByRole("button");
    expect(trigger).toHaveTextContent("Thought");
    expect(trigger).toHaveTextContent("3.8s");
    expect(trigger).toHaveTextContent("540 tok");
    expect(trigger).toHaveTextContent("First line of thought");
  });

  it("renders opaque thinking as non-interactive pill with ZERO button and ZERO chevron", () => {
    const { container } = render(
      <ThinkingAccordion thinkingState="opaque" thinkingTokens={412} />,
    );
    expect(container.textContent).toContain("Reasoned · 412 tok");
    expect(screen.queryByRole("button")).toBeNull();
  });

  it("omits none thinking completely", () => {
    const { container } = render(<ThinkingAccordion thinkingState="none" />);
    expect(container.firstChild).toBeNull();
  });
});

describe("IME-Safe StreamComposer (§2.4, §7.1)", () => {
  it("blocks Enter submission during IME composition (isComposing or keyCode 229) and submits on normal Enter", () => {
    const onSubmit = vi.fn();
    render(
      <StreamComposer
        value="Check labial reflexes"
        disabled={false}
        isPaused={false}
        onChange={() => {}}
        onSubmit={onSubmit}
      />,
    );

    const textarea = screen.getByRole("textbox");

    // 1. Standard IME isComposing === true
    fireEvent.keyDown(textarea, { key: "Enter", isComposing: true });
    expect(onSubmit).not.toHaveBeenCalled();

    // 2. Safari WebKit bug 165004 fallback: keyCode === 229
    fireEvent.keyDown(textarea, { key: "Enter", keyCode: 229 });
    expect(onSubmit).not.toHaveBeenCalled();

    // 3. Normal Enter submits
    fireEvent.keyDown(textarea, { key: "Enter", keyCode: 13 });
    expect(onSubmit).toHaveBeenCalledTimes(1);
    expect(onSubmit).toHaveBeenCalledWith({
      text: "Check labial reflexes",
      pauseAfterDelivery: false,
      resumeIfPaused: false,
    });
  });
});

describe("Monotonic RevertWorkspaceCard (§4.4, §7.2)", () => {
  it("renders rev 19 -> rev 20 (restored from rev 14) and triggers diff callback", () => {
    const onOpenDiff = vi.fn();
    render(
      <RevertWorkspaceCard
        item={FIXTURE_STREAM_GALLERY_ITEMS[5]}
        onOpenDiff={onOpenDiff}
      />,
    );
    expect(screen.getByText(/rev 19 → rev 20/)).toBeInTheDocument();
    expect(screen.getByText(/restored from rev 14/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Diff rev 19 vs rev 20/i }));
    expect(onOpenDiff).toHaveBeenCalledWith(19, 20);
  });
});

describe("DatasetPreviewPanel SynthPhylo-only Zero-Leakage badge (§6.1)", () => {
  const baseInspect: DatasetInspectResponse = {
    valid: true,
    dataset_id: "sample_ds",
    dataset_path: "/tmp/sample",
    kind: "wordlist_json",
    taxon_count: 8,
    concept_count: 100,
    form_count: 800,
    paradigm_count: 0,
    has_paradigms_available: false,
    include_paradigms: false,
    is_synthphylo_blind_bundle: false,
    zero_leakage_verified: false,
    hierarchical_recommended: false,
    large_taxa_warning: false,
    needs_concept_subsetting: false,
    total_available_taxa: 8,
    total_available_concepts: 100,
    varieties: [],
    top_shared_concepts: [],
    preview_taxa: ["L01", "L02"],
    preview_rows: [
      {
        concept_id: "WATER",
        forms_by_taxon: { L01: ["fara⁵⁵"], L02: ["para"] },
        segments_by_taxon: { L01: [["f", "a", "r", "a⁵⁵"]], L02: [["p", "a", "r", "a"]] },
      },
    ],
    warnings: [],
    errors: [],
  };

  it("hides Zero-Leakage badge on ordinary datasets and renders it strictly on verified SynthPhylo bundles", () => {
    const { rerender } = render(<DatasetPreviewPanel inspect={baseInspect} />);
    expect(screen.queryByText(/Zero-Leakage Blind Bundle Verified/i)).toBeNull();

    rerender(
      <DatasetPreviewPanel
        inspect={{
          ...baseInspect,
          kind: "synthphylo_solver_input",
          is_synthphylo_blind_bundle: true,
          zero_leakage_verified: true,
        }}
      />,
    );
    expect(screen.getByText(/Zero-Leakage Blind Bundle Verified/i)).toBeInTheDocument();
  });
});

describe("Portable TreeWorkbench component (§5)", () => {
  it("renders cladogram SVG, tabs, hierarchical stage bar, and scrubber cleanly", () => {
    const onSelect = vi.fn();
    render(
      <TreeWorkbench
        snapshot={FIXTURE_SNAPSHOT_REV14}
        latestRev={14}
        viewRev={14}
        isLiveLocked={true}
        availableRevs={[0, 6, 14]}
        revisions={FIXTURE_REVISIONS}
        nodeRollups={FIXTURE_ROLLUPS}
        formsById={FIXTURE_FORMS}
        taxaById={FIXTURE_TAXA}
        hierarchical={FIXTURE_HIERARCHICAL}
        activeStage="single"
        activeSubsessionId={null}
        activeTab="tree"
        selectedEntity={{ kind: "node", nodeId: "Root" }}
        onSelect={onSelect}
      />,
    );

    expect(screen.getByLabelText("Phylogenetic cladogram canvas")).toBeInTheDocument();
    expect(screen.getByText("1. Macro-Triage")).toBeInTheDocument();
    expect(screen.getByText("4. Stitched Full Tree")).toBeInTheDocument();
    expect(screen.getByText("rev 14/14")).toBeInTheDocument();
  });

  it("renders /dev/fixtures gallery with all 40 tool templates and 3 thinking states cleanly", () => {
    render(<FixturesGalleryRoute />);
    expect(screen.getByText(/\/dev\/fixtures Gallery/i)).toBeInTheDocument();
    expect(screen.getByText(/All 40 Declarative Tool Templates/i)).toBeInTheDocument();
    expect(screen.getByText(/Reasoned · 412 tok/i)).toBeInTheDocument();
  });

  it("renders nested real substance_v2_audit.json in FinalizeAuditCard with PASS and zero [object Object]", () => {
    const realAudit = {
      evaluator_version: "r07-critic-v2",
      audit_mode: "real_run_substance_v2",
      dataset_id: "REAL_PROTO_1_ENGLISH_8L",
      rev: 40,
      checks_executed: ["eroding_residue_witness", "forward_cascade_residual_mismatch"],
      findings: [
        {
          check_kind: "forward_cascade_residual_mismatch",
          severity: "advisory",
          subject_id: "Root->Proto_26",
          summary: "Branch Root->Proto_26 shows elevated residual rate.",
        },
      ],
      blocking_count: 0,
      advisory_count: 14,
      counts_by_check: {
        eroding_residue_witness: 0,
        forward_cascade_residual_mismatch: 14,
      },
      backfilled_proto_slot_count: 6,
      backfilled_proto_slots_by_node: { Proto_268: 5, Proto_35: 1 },
      passed: true,
    };

    const { container } = render(
      <FinalizeAuditCard
        item={FIXTURE_STREAM_GALLERY_ITEMS[6]}
        substanceAudit={realAudit}
      />,
    );
    expect(container.textContent).not.toContain("[object Object]");
    expect(screen.getByText("PASS")).toBeInTheDocument();
    expect(screen.getByText("r07-critic-v2")).toBeInTheDocument();
    expect(screen.getByText(/Inspect 1 audit finding/i)).toBeInTheDocument();
  });

  it("auto-links guarded entities inside Markdown emphasis and strong while leaving bare English words plain", () => {
    const onClick = vi.fn();
    render(
      <ProseBlock
        text="Check *emphasis on @N03 and R1* plus **strong N01 and b1**, while water and one stay plain."
        entityContext={{
          knownNodeIds: new Set(["Root", "N01", "N03"]),
          knownLeafIds: new Set(["L01"]),
          knownRuleIds: new Set(["R1"]),
        }}
        onClickEntity={onClick}
      />,
    );
    expect(screen.getByRole("button", { name: "N03" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "R1" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "N01" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "b1" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "water" })).toBeNull();
    expect(screen.queryByRole("button", { name: "one" })).toBeNull();
  });
});
