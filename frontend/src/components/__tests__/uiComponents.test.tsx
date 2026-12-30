import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { FixturesGalleryRoute } from "@/app/FixturesGalleryRoute";
import { DatasetPreviewPanel } from "@/components/launcher/DatasetPreviewPanel";
import { LocalDatasetPicker } from "@/components/launcher/LocalDatasetPicker";
import { NewRunDialog } from "@/components/launcher/NewRunDialog";
import { AgentStreamPane } from "@/components/stream/AgentStreamPane";
import { ElapsedTimerRow } from "@/components/stream/ElapsedTimerRow";
import {
  FinalizeAuditCard,
  RevertWorkspaceCard,
  RunErrorCard,
} from "@/components/stream/cards/LifecycleCards";
import { ProseBlock } from "@/components/stream/ProseBlock";
import { ThinkingAccordion } from "@/components/stream/cards/ThinkingAccordion";
import { StreamComposer } from "@/components/stream/StreamComposer";
import { TreeWorkbench } from "@/components/tree/TreeWorkbench";
import { WorkingBoardDrawer } from "@/components/workbench/WorkingBoardDrawer";
import { apiClient } from "@/lib/apiClient";
import {
  FIXTURE_FORMS,
  FIXTURE_HIERARCHICAL,
  FIXTURE_REVISIONS,
  FIXTURE_ROLLUPS,
  FIXTURE_SNAPSHOT_REV14,
  FIXTURE_STREAM_GALLERY_ITEMS,
  FIXTURE_TAXA,
} from "@/lib/fixtures";
import type { DatasetInspectResponse, UIStreamItem } from "@/types/api";
import type { WorkingBoard } from "@/types/workspace";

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

describe("Antigravity-Clean Stream, WorkingBoard Drawer, Crash Card & Cancellable Datasets", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders WorkingBoardDrawer with Tier A rollups, Tier B focus rules, token budget, and Raw Board toggle", () => {
    const onSelectEntity = vi.fn();
    const onClose = vi.fn();
    const board: WorkingBoard = {
      rev: 8,
      dataset_id: "SYNTH_MANDARIN",
      topology_ascii: "Root(Proto_ASP(L04,L05),L01)",
      polytomy_nodes: [],
      node_rollups: [
        {
          node_id: "Proto_ASP",
          origin: "agent_proposed",
          input_taxon_origin: null,
          epistemic_badge: null,
          proto_draft_count: 98,
          proto_target_count: 100,
          proto_status: "verified",
          forward_fit_pct: 94,
          rule_count: 3,
          quarantined_loan_count: 1,
          unresolved_donor_count: 0,
          semantic_shift_count: 0,
          repair_count: 0,
        },
      ],
      total_archived_clades: 0,
      total_unresolved_donors: 1,
      active_focus_node_ids: ["Proto_ASP"],
      focused_branch_rules: { "Root->Proto_ASP": ["R1: p > pʰ / #_"] },
      focused_open_borrowings_and_shifts: ["b1: L02 ← ? (CONCEPT_004)"],
      focused_repairs_summary: [],
      focused_open_diagnostics: ["Residual mismatch on CONCEPT_011"],
      focused_archived_clade_tombstones: [],
      reverted_history_notes: [],
      overflow_hints: [],
      board_token_estimate: 1840,
      context_tokens_used: 92000,
      context_ceiling_tokens: 300000,
      soft_compaction_watermark_tokens: 210000,
      hard_reserve_watermark_tokens: 270000,
      compaction_count: 1,
    };

    render(
      <WorkingBoardDrawer
        board={board}
        onClose={onClose}
        onSelectEntity={onSelectEntity}
      />,
    );

    expect(screen.getByText("Working Board")).toBeInTheDocument();
    expect(screen.getByText("1,840 / 3,500 tok")).toBeInTheDocument();
    expect(screen.getByText("R1: p > pʰ / #_")).toBeInTheDocument();
    expect(screen.getByText("Residual mismatch on CONCEPT_011")).toBeInTheDocument();

    // Clicking a node selects it on the tree
    fireEvent.click(screen.getByRole("button", { name: "Proto_ASP" }));
    expect(onSelectEntity).toHaveBeenCalledWith({ kind: "node", nodeId: "Proto_ASP" });

    // Switching to Raw Board displays exact JSON
    fireEvent.click(screen.getByRole("tab", { name: "Raw Board" }));
    expect(screen.getByText(/"board_token_estimate": 1840/)).toBeInTheDocument();
  });

  it("renders RunErrorCard with exact provider error, expandable stderr_tail, and Clone & Fix Config action", () => {
    const onClone = vi.fn();
    render(
      <RunErrorCard
        status="crashed"
        lastError="error: provider request failed: authentication_configuration"
        stderrTail="Traceback: LiteLLM authentication_configuration for model mlx-community/Muse"
        exitCode={1}
        modelId="mlx-community/Muse-Glimmer"
        onCloneAndFixConfig={onClone}
      />,
    );

    expect(screen.getByText("Subprocess Crashed")).toBeInTheDocument();
    expect(screen.getByText("exit 1")).toBeInTheDocument();
    expect(
      screen.getByText("error: provider request failed: authentication_configuration"),
    ).toBeInTheDocument();
    expect(screen.getByText(/Inspect subprocess stderr log/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Clone & Fix Config/i }));
    expect(onClone).toHaveBeenCalledTimes(1);
  });

  it("renders Clean mode stream with borderless activity summary, hides HITL pill when empty, and renders ElapsedTimerRow only when live", () => {
    const items: UIStreamItem[] = [
      {
        ...FIXTURE_STREAM_GALLERY_ITEMS[1],
        item_id: "m1",
        turn: 1,
        thinking_state: "opaque",
        thinking_tokens: 412,
        assistant_text: "Starting survey.",
      },
      {
        item_id: "tool-1",
        source: "ui_trace",
        timestamp_utc: "2026-12-30T10:00:01Z",
        stage: "single",
        subsession_id: null,
        turn: 1,
        rev: 0,
        event_id: 2,
        kind: "tool_detail",
        tool_name: "survey_node_dossier",
        summary: "Surveyed Proto_ASP",
        payload_excerpt: {},
        board: null,
        model_id: null,
        provider_id: null,
        finish_reason: null,
        duration_seconds: 0.4,
        assistant_text: null,
        thinking_state: "none",
        thinking_text: null,
        thinking_tokens: null,
        thinking_preview: null,
        tool_calls: [],
        usage: null,
        call_id: "c1",
        ok: true,
        arguments: { node_id: "Proto_ASP" },
        result: { pattern_count: 12 },
        error: null,
        truncated: false,
        original_bytes: null,
      },
      {
        ...FIXTURE_STREAM_GALLERY_ITEMS[1],
        item_id: "m2",
        turn: 2,
        thinking_state: "opaque",
        thinking_tokens: 800,
        assistant_text: "Proposing Proto_ASP clade.",
      },
    ];

    render(
      <AgentStreamPane
        runDetail={null}
        items={items}
        filter="clean"
        subsessionFilter={null}
        hierarchical={null}
        pendingAskLinguist={null}
        queuedInterventions={[]}
        availableArtifacts={[]}
        substanceAudit={null}
        activeTurnStartedUtc={null}
        activeModelId={null}
        providerRetryBanner={null}
        connectionState="connected"
        composerDraft=""
        canControlAgent={false}
        highlightedEventId={null}
        onFilterChange={() => {}}
        onSubsessionFilterChange={() => {}}
        onComposerDraftChange={() => {}}
        onSubmitSteering={async () => {}}
        onEditQueued={async () => {}}
        onCancelQueued={async () => {}}
        onSubmitAskLinguist={async () => {}}
        onResume={async () => {}}
        onRequestUnlockExternal={() => {}}
        onViewOnTree={() => {}}
        onClickProseEntity={() => {}}
        onOpenDiff={() => {}}
      />,
    );

    expect(screen.getByRole("tab", { name: "Clean" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tab", { name: "Detailed" })).toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: "HITL" })).toBeNull();
    // Unified folded borderless summary line:
    expect(screen.getByText(/Thought & explored Proto_ASP · 2 steps/i)).toBeInTheDocument();
    // No T1/T2 turn prefixes in Clean mode:
    expect(screen.queryByText("T1")).toBeNull();
    expect(screen.queryByText("T2")).toBeNull();

    // ElapsedTimerRow respects isLive guard
    const { container: idleContainer } = render(
      <ElapsedTimerRow startedAtUtc={new Date().toISOString()} modelId="gpt-5" isLive={false} />,
    );
    expect(idleContainer.firstChild).toBeNull();
  });

  it("aborts in-flight ABVD dataset inspect immediately when switching datasets and supports Pick first 8", async () => {
    vi.spyOn(apiClient, "listLocalDatasets").mockResolvedValue({
      datasets: [
        {
          id: "abvd",
          name: "abvd",
          path: "/data/abvd",
          kind: "cldf",
          source_root: "datasets_dir",
          has_paradigms: false,
          taxon_count_hint: 2036,
          concept_count_hint: 210,
        },
        {
          id: "small_ds",
          name: "small_ds",
          path: "/data/small_ds",
          kind: "cldf",
          source_root: "datasets_dir",
          has_paradigms: false,
          taxon_count_hint: 6,
          concept_count_hint: 50,
        },
      ],
      roots: ["/data"],
    });

    const signals: (AbortSignal | undefined)[] = [];
    const inspectSpy = vi
      .spyOn(apiClient, "inspectDataset")
      .mockImplementation((payload, opts) => {
        signals.push(opts?.signal);
        if (payload.dataset_path === "/data/abvd" && !payload.selected_taxa) {
          return new Promise<DatasetInspectResponse>((resolve) => {
            setTimeout(
              () =>
                resolve({
                  valid: false,
                  dataset_id: "abvd",
                  dataset_path: "/data/abvd",
                  kind: "cldf",
                  taxon_count: 0,
                  concept_count: 0,
                  form_count: 0,
                  paradigm_count: 0,
                  has_paradigms_available: false,
                  include_paradigms: false,
                  is_synthphylo_blind_bundle: false,
                  zero_leakage_verified: false,
                  hierarchical_recommended: true,
                  large_taxa_warning: true,
                  needs_concept_subsetting: false,
                  needs_taxon_selection: true,
                  total_forms_estimate: 320000,
                  info_message:
                    "Large family (2,036 taxa) — select 2–40 varieties below to load and validate forms.",
                  total_available_taxa: 2036,
                  total_available_concepts: 210,
                  varieties: Array.from({ length: 12 }, (_, i) => ({
                    taxon_id: `T${i + 1}`,
                    name: `Taxon ${i + 1}`,
                    form_count: 0,
                    concept_count: 0,
                  })),
                  top_shared_concepts: [],
                  preview_taxa: [],
                  preview_rows: [],
                  warnings: [],
                  errors: [],
                }),
              100,
            );
          });
        }
        return Promise.resolve({
          valid: true,
          dataset_id: payload.dataset_path === "/data/abvd" ? "abvd" : "small_ds",
          dataset_path: payload.dataset_path,
          kind: "cldf",
          taxon_count: payload.selected_taxa?.length ?? 6,
          concept_count: 50,
          form_count: 300,
          paradigm_count: 0,
          has_paradigms_available: false,
          include_paradigms: false,
          is_synthphylo_blind_bundle: false,
          zero_leakage_verified: false,
          hierarchical_recommended: false,
          large_taxa_warning: false,
          needs_concept_subsetting: false,
          needs_taxon_selection: false,
          total_available_taxa: 6,
          total_available_concepts: 50,
          varieties: [],
          top_shared_concepts: [],
          preview_taxa: [],
          preview_rows: [],
          warnings: [],
          errors: [],
        });
      });

    const onSelectionChange = vi.fn();

    const { rerender } = render(
      <LocalDatasetPicker
        selectedPath={null}
        includeParadigms={false}
        paradigmsPath={null}
        hierarchicalThreshold={15}
        inspect={null}
        selectedTaxa={null}
        selectedConcepts={null}
        topKConcepts={null}
        onInspectStart={() => {}}
        onSelectionChange={onSelectionChange}
        onInspectError={() => {}}
      />,
    );

    await screen.findByText("abvd");

    // Click ABVD then immediately switch to small_ds -> first AbortSignal MUST abort!
    fireEvent.click(screen.getByText("abvd"));
    fireEvent.click(screen.getByText("small_ds"));

    expect(signals[0]?.aborted).toBe(true);
    expect(signals[1]?.aborted).toBe(false);

    await waitFor(() => {
      expect(onSelectionChange).toHaveBeenCalledWith(
        expect.objectContaining({ datasetPath: "/data/small_ds" }),
      );
    });

    // Now render Stage-A needs_taxon_selection state and click "Pick first 8"
    const stageAInspect: DatasetInspectResponse = {
      valid: false,
      dataset_id: "abvd",
      dataset_path: "/data/abvd",
      kind: "cldf",
      taxon_count: 0,
      concept_count: 0,
      form_count: 0,
      paradigm_count: 0,
      has_paradigms_available: false,
      include_paradigms: false,
      is_synthphylo_blind_bundle: false,
      zero_leakage_verified: false,
      hierarchical_recommended: true,
      large_taxa_warning: true,
      needs_concept_subsetting: false,
      needs_taxon_selection: true,
      total_forms_estimate: 320000,
      info_message: "Large family (2,036 taxa) — select 2–40 varieties below to load and validate forms.",
      total_available_taxa: 2036,
      total_available_concepts: 210,
      varieties: Array.from({ length: 12 }, (_, i) => ({
        taxon_id: `T${i + 1}`,
        name: `Taxon ${i + 1}`,
        form_count: 0,
        concept_count: 0,
      })),
      top_shared_concepts: [],
      preview_taxa: [],
      preview_rows: [],
      warnings: [],
      errors: [],
    };

    rerender(
      <LocalDatasetPicker
        selectedPath="/data/abvd"
        includeParadigms={false}
        paradigmsPath={null}
        hierarchicalThreshold={15}
        inspect={stageAInspect}
        selectedTaxa={null}
        selectedConcepts={null}
        topKConcepts={null}
        onInspectStart={() => {}}
        onSelectionChange={onSelectionChange}
        onInspectError={() => {}}
      />,
    );

    expect(screen.getByTestId("needs-taxon-selection-banner")).toBeInTheDocument();
    fireEvent.click(screen.getAllByRole("button", { name: "Pick first 8" })[0]);

    await waitFor(() => {
      expect(inspectSpy).toHaveBeenLastCalledWith(
        expect.objectContaining({
          dataset_path: "/data/abvd",
          selected_taxa: ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"],
        }),
        expect.any(Object),
      );
    });
  });

  it("supports Unsloth Studio preset + Detect Models pills and preserves preset when editing model ID", async () => {
    vi.spyOn(apiClient, "listLocalDatasets").mockResolvedValue({ datasets: [], roots: [] });
    const detectSpy = vi.spyOn(apiClient, "getLocalModels").mockResolvedValue({
      ok: true,
      api_base: "http://127.0.0.1:8000/v1",
      models: ["mlx-community/Muse-Glimmer-1.5-30B-oQ4e", "mlx-community/Qwen3-14B"],
      loaded_models: ["mlx-community/Muse-Glimmer-1.5-30B-oQ4e"],
      error: null,
    });
    const createSpy = vi.spyOn(apiClient, "createRun").mockResolvedValue({
      run_id: "run-local-1",
      run_dir: "/tmp/run-local-1",
      pid: 12345,
      command_preview: [],
      status: "live",
    });

    // Mock dialog showModal/close for jsdom (setting open attribute so elements are accessible)
    HTMLDialogElement.prototype.showModal = vi.fn(function (this: HTMLDialogElement) {
      this.setAttribute("open", "");
    });
    HTMLDialogElement.prototype.close = vi.fn(function (this: HTMLDialogElement) {
      this.removeAttribute("open");
    });

    render(
      <NewRunDialog
        open={true}
        initialConfig={{ datasetPath: "/data/davletshin" }}
        onClose={() => {}}
        onRunCreated={() => {}}
      />,
    );

    await screen.findByText(/No local datasets matched/i);
    fireEvent.click(screen.getByRole("button", { name: /Unsloth Studio \(local\)/i }));
    fireEvent.click(screen.getByRole("button", { name: /Detect Models/i }));

    await screen.findByRole("button", { name: "mlx-community/Qwen3-14B" });
    expect(detectSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        preset: "unsloth-studio",
        apiBase: "http://127.0.0.1:8000/v1",
      }),
    );

    fireEvent.click(screen.getByRole("button", { name: "mlx-community/Qwen3-14B" }));
    fireEvent.click(screen.getByRole("button", { name: /Launch Reconstruction/i }));

    await waitFor(() => {
      expect(createSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          model: "mlx-community/Qwen3-14B",
          preset: "unsloth-studio",
          api_base: "http://127.0.0.1:8000/v1",
        }),
      );
    });
  });
});
