import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { FixturesGalleryRoute } from "@/app/FixturesGalleryRoute";
import { MainWorkbenchRoute } from "@/app/MainWorkbenchRoute";
import { DatasetPreviewPanel } from "@/components/launcher/DatasetPreviewPanel";
import { LocalDatasetPicker } from "@/components/launcher/LocalDatasetPicker";
import { NewRunDialog } from "@/components/launcher/NewRunDialog";
import { AppHeader } from "@/components/shell/AppHeader";
import { MethodsGuideDialog } from "@/components/shell/MethodsGuideDialog";
import { formatRunTimestamp, RunSidebar } from "@/components/shell/RunSidebar";
import { AgentStreamPane } from "@/components/stream/AgentStreamPane";
import { ElapsedTimerRow } from "@/components/stream/ElapsedTimerRow";
import {
  CompactionDividerCard,
  FinalizeAuditCard,
  RevertWorkspaceCard,
  RunErrorCard,
  RunStoppedCard,
} from "@/components/stream/cards/LifecycleCards";
import { ProseBlock } from "@/components/stream/ProseBlock";
import { ThinkingAccordion } from "@/components/stream/cards/ThinkingAccordion";
import { ToolCallCard } from "@/components/stream/cards/ToolCallCard";
import { ToolDetailView } from "@/components/stream/primitives/DetailPrimitives";
import { StreamComposer } from "@/components/stream/StreamComposer";
import { RevisionScrubber } from "@/components/tree/RevisionScrubber";
import { TreeWorkbench } from "@/components/tree/TreeWorkbench";
import { WorkingBoardBar } from "@/components/workbench/WorkingBoardBar";
import { WorkingBoardDrawer } from "@/components/workbench/WorkingBoardDrawer";
import { apiClient } from "@/lib/apiClient";
import * as sseClient from "@/lib/sseClient";
import {
  FIXTURE_FORMS,
  FIXTURE_HIERARCHICAL,
  FIXTURE_REVISIONS,
  FIXTURE_ROLLUPS,
  FIXTURE_SNAPSHOT_REV14,
  FIXTURE_STREAM_GALLERY_ITEMS,
  FIXTURE_TAXA,
} from "@/lib/fixtures";
import { useWorkbenchStore } from "@/store/workbenchStore";
import type {
  DatasetInspectResponse,
  RunDetailResponse,
  RunLivenessInfo,
  RunStatus,
  RunSummaryDTO,
  UIStreamItem,
} from "@/types/api";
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

  it("supports two-step Provider -> live model dropdown, Unsloth :8888, session API key, and keeps Gemini active when typing gemini-helium", async () => {
    vi.spyOn(apiClient, "listLocalDatasets").mockResolvedValue({ datasets: [], roots: [] });
    vi.spyOn(apiClient, "getProvidersStatus").mockResolvedValue({
      internet_available: true,
      checked_utc: "2026-12-30T18:00:00Z",
      providers: [
        {
          id: "anthropic",
          label: "Anthropic",
          is_local: false,
          default_api_base: "",
          key_configured: true,
          key_env_hint: "ANTHROPIC_API_KEY",
          reachable: true,
        },
        {
          id: "openai",
          label: "OpenAI",
          is_local: false,
          default_api_base: "",
          key_configured: false,
          key_env_hint: "OPENAI_API_KEY",
          reachable: true,
        },
        {
          id: "gemini",
          label: "Gemini",
          is_local: false,
          default_api_base: "",
          key_configured: true,
          key_env_hint: "GEMINI_API_KEY",
          reachable: true,
        },
        {
          id: "unsloth-studio",
          label: "Unsloth Studio (local)",
          is_local: true,
          default_api_base: "http://127.0.0.1:8888/v1",
          key_configured: false,
          key_env_hint: "UNSLOTH_STUDIO_API_KEY",
          reachable: true,
        },
        {
          id: "lm-studio",
          label: "LM Studio (local)",
          is_local: true,
          default_api_base: "http://localhost:1234/v1",
          key_configured: false,
          key_env_hint: "LM_STUDIO_API_KEY",
          reachable: false,
        },
      ],
    });
    const modelsSpy = vi.spyOn(apiClient, "getProviderModels").mockImplementation(async (req) => {
      if (req.provider === "gemini") {
        return {
          ok: true,
          provider: "gemini",
          api_base: "",
          models: [
            { id: "gemini-2.5-pro", label: "Gemini 2.5 Pro", loaded: null, recommended: true },
            { id: "gemini-2.5-flash", label: "Gemini 2.5 Flash", loaded: null, recommended: false },
          ],
          error: null,
        };
      }
      if (req.provider === "unsloth-studio") {
        return {
          ok: true,
          provider: "unsloth-studio",
          api_base: "http://127.0.0.1:8888/v1",
          models: [
            {
              id: "mlx-community/Qwen3-14B",
              label: "mlx-community/Qwen3-14B",
              loaded: true,
              recommended: true,
            },
          ],
          error: null,
        };
      }
      return {
        ok: true,
        provider: req.provider,
        api_base: "",
        models: [
          { id: "claude-sonnet-4-5", label: "Claude Sonnet 4.5", loaded: null, recommended: true },
        ],
        error: null,
      };
    });
    const createSpy = vi.spyOn(apiClient, "createRun").mockResolvedValue({
      run_id: "run-gemini-1",
      run_dir: "/tmp/run-gemini-1",
      pid: 12345,
      command_preview: [],
      status: "live",
    });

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

    // Check Unsloth Studio uses :8888
    fireEvent.click(screen.getByRole("button", { name: /Unsloth Studio \(local\)/i }));
    await waitFor(() => {
      expect(modelsSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          provider: "unsloth-studio",
          api_base: "http://127.0.0.1:8888/v1",
        }),
        expect.any(Object),
      );
    });

    // Switch to Gemini, type custom model ID "gemini-helium" -> MUST keep Gemini active!
    fireEvent.click(screen.getByRole("button", { name: /^Gemini/i }));
    await waitFor(() => {
      expect(modelsSpy).toHaveBeenCalledWith(
        expect.objectContaining({ provider: "gemini" }),
        expect.any(Object),
      );
    });

    const modelInput = screen.getByRole("combobox", { name: /Model \(Gemini\)/i });
    fireEvent.change(modelInput, { target: { value: "gemini-helium" } });

    // Gemini button stays pressed (never silently jumps to Custom!)
    expect(screen.getByRole("button", { name: /^Gemini/i })).toHaveAttribute("aria-pressed", "true");

    // Expand session key field and provide memory-only key
    fireEvent.click(screen.getByRole("button", { name: /Session API key/i }));
    const keyInput = screen.getByPlaceholderText(/GEMINI_API_KEY/i);
    fireEvent.change(keyInput, { target: { value: "secret-ephemeral-key" } });

    fireEvent.click(screen.getByRole("button", { name: /Launch Reconstruction/i }));

    await waitFor(() => {
      expect(createSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          model: "gemini-helium",
          preset: "gemini",
          api_key: "secret-ephemeral-key",
        }),
      );
    });
  });

  it("activates Automatic Offline Mode when internet_available=false, hiding cloud providers and retrying with ?refresh=1", async () => {
    vi.spyOn(apiClient, "listLocalDatasets").mockResolvedValue({ datasets: [], roots: [] });
    const statusSpy = vi.spyOn(apiClient, "getProvidersStatus").mockResolvedValue({
      internet_available: false,
      checked_utc: "2026-12-30T18:00:00Z",
      providers: [
        {
          id: "anthropic",
          label: "Anthropic",
          is_local: false,
          default_api_base: "",
          key_configured: true,
          key_env_hint: "ANTHROPIC_API_KEY",
          reachable: false,
        },
        {
          id: "unsloth-studio",
          label: "Unsloth Studio (local)",
          is_local: true,
          default_api_base: "http://127.0.0.1:8888/v1",
          key_configured: false,
          key_env_hint: "UNSLOTH_STUDIO_API_KEY",
          reachable: true,
        },
        {
          id: "lm-studio",
          label: "LM Studio (local)",
          is_local: true,
          default_api_base: "http://localhost:1234/v1",
          key_configured: false,
          key_env_hint: "LM_STUDIO_API_KEY",
          reachable: false,
        },
      ],
    });
    vi.spyOn(apiClient, "getProviderModels").mockResolvedValue({
      ok: true,
      provider: "unsloth-studio",
      api_base: "http://127.0.0.1:8888/v1",
      models: [],
      error: null,
    });

    HTMLDialogElement.prototype.showModal = vi.fn(function (this: HTMLDialogElement) {
      this.setAttribute("open", "");
    });
    HTMLDialogElement.prototype.close = vi.fn(function (this: HTMLDialogElement) {
      this.removeAttribute("open");
    });

    render(<NewRunDialog open={true} onClose={() => {}} onRunCreated={() => {}} />);

    await screen.findByTestId("offline-mode-banner");
    expect(screen.getByText(/Offline mode — showing local servers only/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Unsloth Studio \(local\)/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /LM Studio \(local\)/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Custom Local Server/i })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^Anthropic/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /^OpenAI/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /^Gemini/i })).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: /Retry connection/i }));
    await waitFor(() => {
      expect(statusSpy).toHaveBeenCalledWith(expect.objectContaining({ refresh: true }));
    });
  });
});

describe("Batch 2 Linguist-First UX (WorkingBoardBar, Compaction, Tool Formatters, Borrowings, Scrubber, RunSidebar, Methods Guide)", () => {
  it("renders foldable sticky WorkingBoardBar with Overview progress bars & Raw Board tab", () => {
    const onSelectEntity = vi.fn();
    const onToggle = vi.fn();
    const board: WorkingBoard = {
      rev: 14,
      dataset_id: "PROTO_MANDARIN",
      topology_ascii: "Root(Proto_West,Proto_East)",
      polytomy_nodes: ["Root"],
      node_rollups: [
        {
          node_id: "Proto_West",
          origin: "agent_proposed",
          input_taxon_origin: null,
          epistemic_badge: null,
          proto_draft_count: 99,
          proto_target_count: 100,
          proto_status: "finalized",
          forward_fit_pct: 96,
          rule_count: 5,
          quarantined_loan_count: 0,
          unresolved_donor_count: 0,
          semantic_shift_count: 0,
          repair_count: 0,
        },
        {
          node_id: "Proto_East",
          origin: "agent_proposed",
          input_taxon_origin: null,
          epistemic_badge: null,
          proto_draft_count: 85,
          proto_target_count: 100,
          proto_status: "draft",
          forward_fit_pct: 88,
          rule_count: 6,
          quarantined_loan_count: 1,
          unresolved_donor_count: 1,
          semantic_shift_count: 0,
          repair_count: 0,
        },
      ],
      total_archived_clades: 1,
      total_unresolved_donors: 1,
      active_focus_node_ids: ["Proto_East"],
      focused_branch_rules: { "Root->Proto_East": ["R1: p > f / #_"] },
      focused_open_borrowings_and_shifts: ["b1: L02 ← ? (WATER)"],
      focused_repairs_summary: [],
      focused_open_diagnostics: ["Check palatalization residue in L04"],
      focused_archived_clade_tombstones: ["arch1: Old_Group rejected"],
      reverted_history_notes: [],
      overflow_hints: [],
      board_token_estimate: 1957,
      context_tokens_used: 64000,
      context_ceiling_tokens: 300000,
      soft_compaction_watermark_tokens: 210000,
      hard_reserve_watermark_tokens: 270000,
      compaction_count: 0,
    };

    const { rerender } = render(
      <WorkingBoardBar
        board={board}
        open={false}
        onToggleOpen={onToggle}
        onSelectEntity={onSelectEntity}
      />,
    );

    expect(screen.getByText(/Focusing on Proto_East/)).toBeInTheDocument();
    expect(screen.getByText(/1\/2 proto-nodes/)).toBeInTheDocument();
    expect(screen.getByText(/3 open puzzles/)).toBeInTheDocument();
    expect(screen.queryByText("Currently Working On")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: /Working Board/i }));
    expect(onToggle).toHaveBeenCalledTimes(1);

    rerender(
      <WorkingBoardBar
        board={board}
        open={true}
        onToggleOpen={onToggle}
        onSelectEntity={onSelectEntity}
      />,
    );

    expect(screen.getByText("Currently Working On")).toBeInTheDocument();
    expect(screen.getByText(/99\/100 forms/)).toBeInTheDocument();
    expect(screen.getByText(/Check palatalization residue in L04/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Proto_West" }));
    expect(onSelectEntity).toHaveBeenCalledWith({ kind: "node", nodeId: "Proto_West" });

    fireEvent.click(screen.getByRole("tab", { name: "Raw Board" }));
    expect(screen.getByText("1,957 / 3,500 tok")).toBeInTheDocument();
    expect(screen.getByText(/"board_token_estimate": 1957/)).toBeInTheDocument();
  });

  it("renders CompactionDividerCard as quiet collapsed divider expanding to plain-English bulleted sections + Technical JSON toggle", () => {
    const nb = {
      rev: 12,
      active_hypotheses_in_flight: ["Proto_East lenition", "Tone split on voiced onsets"],
      ruled_out_ideas: ["Rejected North-South split"],
      open_concept_puzzles: ["WATER in L04"],
      immediate_next_steps: ["Commit Proto_East forms"],
    };
    const item: UIStreamItem = {
      ...FIXTURE_STREAM_GALLERY_ITEMS[3],
      assistant_text: JSON.stringify(nb),
    };

    const { container } = render(<CompactionDividerCard item={item} />);
    expect(
      screen.getByText(/Memory summarized · 2 active hypotheses, 1 open puzzle/i),
    ).toBeInTheDocument();
    // Collapsed by default -> raw JSON keys must NOT be visible!
    expect(container.textContent).not.toContain("active_hypotheses_in_flight");

    fireEvent.click(screen.getByRole("button", { name: /Memory summarized/i }));
    expect(screen.getByText("Working Summary")).toBeInTheDocument();
    expect(screen.getByText("Ruled-Out Ideas")).toBeInTheDocument();
    expect(screen.getByText("Open Puzzles")).toBeInTheDocument();
    expect(screen.getByText("Next Steps")).toBeInTheDocument();
    expect(screen.getByText("Proto_East lenition")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Technical JSON/i }));
    expect(container.textContent).toContain('"active_hypotheses_in_flight"');
  });

  it("renders polarize & test_clade_consistency cleanly with Summary | Technical JSON toggle and ZERO raw JSON strings", () => {
    const polarizeRes = {
      rev: 6,
      node_id: "Proto_East",
      pattern_id: "P12",
      reflexes: ["u", "ʊ", "y"],
      outgroup_node_ids: ["L01", "L02", "L03", "L04"],
      matched_concept_ids: ["WATER", "FIRE"],
      candidates: [
        {
          candidate_segment: "u",
          outgroup_attestation_count: 3,
          outgroup_branch_fraction: 0.75,
          naturalness_log_prior: -0.45,
          paradigm_ir_supported: true,
          combined_score: 4.3,
        },
        {
          candidate_segment: "ʊ",
          outgroup_attestation_count: 1,
          outgroup_branch_fraction: 0.25,
          naturalness_log_prior: -1.4,
          paradigm_ir_supported: false,
          combined_score: -0.65,
        },
      ],
      internal_reconstruction_signals: [],
      note: "Polarized P12 across 2 concepts with 4 outgroup branches.",
    };

    const { container: polContainer } = render(
      <ToolDetailView toolName="polarize" args={{ node_id: "Proto_East" }} result={polarizeRes} />,
    );
    expect(screen.getByRole("button", { name: /Summary/i })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: /Technical JSON/i })).toBeInTheDocument();
    expect(polContainer.textContent).not.toContain('{"candidate_segment"');
    expect(polContainer.textContent).toContain("75%");
    expect(polContainer.textContent).toContain("Paradigm IR ✓");

    const consistencyRes = {
      rev: 8,
      node_id: "Proto_West",
      member_leaves: ["L01", "L02", "L03"],
      outgroup_leaves: ["L04", "L05"],
      consistent_synapomorphies: [
        {
          pattern_id: "P4",
          support: 7,
          ingroup_reflexes: ["f"],
          outgroup_reflexes: ["p"],
          dominant_context: "word-initial",
          is_merger_participant: true,
          example_concepts: ["FIRE", "FISH"],
        },
      ],
      consistent_witness_total: 7,
      consistent_weighted_score: 24.5,
      cross_branch_conflicts: [
        {
          pattern_id: "P19",
          support: 2,
          crossing_state: "kʰ",
          crossing_taxa: ["L03", "L04"],
          shared_conflict_states: ["k", "kʰ"],
          example_concepts: ["BONE"],
        },
      ],
      total_cross_branch_conflict_patterns: 1,
      conflicting_witness_total: 2,
      conflicting_weighted_score: 4.0,
      net_weighted_score: 20.5,
      chronology_prefix_violations: [],
      alternative_clade_suggestions: [
        {
          partition: [
            ["L03", "L04"],
            ["L01", "L02", "L05"],
          ],
          net_weighted_score: 4.0,
          summary: "(L03, L04) vs. (L01, L02, L05) resolves 2 conflicting witnesses.",
        },
      ],
    };

    const { container: conContainer } = render(
      <ToolDetailView
        toolName="test_clade_consistency"
        args={{ node_id: "Proto_West" }}
        result={consistencyRes}
      />,
    );
    expect(conContainer.textContent).toContain("Shared innovations supporting clade");
    expect(conContainer.textContent).toContain("Cross-branch conflicts");
    expect(conContainer.textContent).toContain("Supporting witnesses");
    expect(conContainer.textContent).toContain("Net support");
    expect(conContainer.textContent).toContain("+20.5");
    expect(conContainer.textContent).not.toContain("consistent_synapomo");
    expect(conContainer.textContent).not.toContain("[1 items]");
  });

  it("renders BorrowingsLayer with SVG arrowheads, NO External Contact Rail, hover-only brackets, and RevisionScrubber LIVE vs Latest", () => {
    const { container } = render(
      <TreeWorkbench
        snapshot={FIXTURE_SNAPSHOT_REV14}
        latestRev={14}
        viewRev={14}
        isLiveLocked={true}
        runStatus="finalized"
        preferences={{ contactDisplayMode: "arcs" }}
        activeTab="tree"
        selectedEntity={null}
      />,
    );

    // ZERO External Contact Rail or "? Unresolved" top pill
    expect(container.querySelector(".external-contact-rail")).toBeNull();
    expect(container.textContent).not.toContain("External Contact Rail");
    expect(container.textContent).not.toContain("? Unresolved");

    // Crisp SVG arrowhead <marker> + marker-end on curved borrowing arcs
    expect(container.querySelector("marker#borrowing-arrow-contact")).not.toBeNull();
    const arcPaths = container.querySelectorAll('g.contact-arcs path[marker-end^="url(#borrowing-arrow-"]');
    expect(arcPaths.length).toBeGreaterThan(0);

    // Heavy translucent timing brackets hidden by default when unhovered/unselected
    expect(container.querySelectorAll("[data-timing-bracket]").length).toBe(0);

    // External / unknown loan pill rendered plainly on branch
    expect(container.textContent).toContain("← external / unknown (1)");

    // RevisionScrubber shows calm "Latest" on finalized runs and "LIVE" ONLY on active runs
    expect(screen.getByRole("button", { name: "Latest" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "LIVE" })).toBeNull();

    const { rerender } = render(
      <RevisionScrubber
        viewRev={5}
        latestRev={5}
        isLiveLocked={true}
        runStatus="live"
        skipFocusOnlyRevs={true}
        onToggleSkipFocus={() => {}}
        onScrubRev={() => {}}
        onOpenDiff={() => {}}
      />,
    );
    expect(screen.getByRole("button", { name: "LIVE" })).toBeInTheDocument();

    rerender(
      <RevisionScrubber
        viewRev={5}
        latestRev={5}
        isLiveLocked={true}
        runStatus="crashed"
        skipFocusOnlyRevs={true}
        onToggleSkipFocus={() => {}}
        onScrubRev={() => {}}
        onOpenDiff={() => {}}
      />,
    );
    expect(screen.queryByRole("button", { name: "LIVE" })).toBeNull();
    expect(screen.getAllByRole("button", { name: "Latest" }).length).toBeGreaterThan(0);
  });

  it("sorts RunSidebar chronologically newest-first with clean date labels and opens searchable MethodsGuideDialog + inline ToolCallCard ? tooltip", () => {
    const now = new Date(2026, 11, 30, 19, 0, 0);
    expect(formatRunTimestamp(new Date(2026, 11, 30, 17, 50, 0).toISOString(), now)).toBe(
      "Today 17:50",
    );
    expect(formatRunTimestamp(new Date(2026, 11, 20, 13, 15, 0).toISOString(), now)).toBe(
      "Dec 20 · 13:15",
    );

    const makeRun = (id: string, status: RunSummaryDTO["status"], ts: string): RunSummaryDTO => ({
      run_id: id,
      display_name: id,
      run_dir: `/runs/${id}`,
      dataset_id: "ds",
      model_id: "gemini-2.5-pro",
      kind: "ui_launched",
      is_external: false,
      read_only: false,
      steering_unlocked: false,
      status,
      latest_rev: 3,
      hydrated_snapshot_rev: 3,
      live_board_rev: 3,
      turn_count: 5,
      tool_call_count: 10,
      taxon_count: 8,
      concept_count: 100,
      include_paradigms: false,
      is_hierarchical: false,
      has_pending_ask_linguist: false,
      created_utc: ts,
      last_activity_utc: ts,
      usage: {
        provider_turn_count: 0,
        input_tokens: 0,
        cached_input_tokens: 0,
        output_tokens: 0,
        reasoning_output_tokens: 0,
        total_tokens: 0,
        cost_usd: 0,
        elapsed_seconds: 0,
        context_tokens_used: 0,
        context_ceiling_tokens: 0,
        soft_compaction_watermark_tokens: 0,
        hard_reserve_watermark_tokens: 0,
        compaction_count: 0,
      },
    });

    const { container } = render(
      <RunSidebar
        runs={[
          makeRun("older_live", "live", "2026-12-28T10:00:00Z"),
          makeRun("newest_finalized", "finalized", "2026-12-30T17:50:00Z"),
          makeRun("middle_crashed", "crashed", "2026-12-29T12:00:00Z"),
        ]}
        runsDir="/runs"
        activeRunId={null}
        onSelectRun={() => {}}
        onRefresh={() => {}}
        onOpenNewRun={() => {}}
      />,
    );

    const runButtons = Array.from(container.querySelectorAll("aside button")).filter((b) =>
      ["older_live", "newest_finalized", "middle_crashed"].some((id) =>
        b.textContent?.includes(id),
      ),
    );
    expect(runButtons.map((b) => b.textContent)).toEqual([
      expect.stringContaining("newest_finalized"),
      expect.stringContaining("middle_crashed"),
      expect.stringContaining("older_live"),
    ]);

    // ToolCallCard renders subtle inline ? tooltip button
    render(
      <ToolCallCard
        item={{
          ...FIXTURE_STREAM_GALLERY_ITEMS[0],
          kind: "tool_detail",
          tool_name: "polarize",
          arguments: { node_id: "Proto_East" },
          result: {},
        }}
        variant="clean"
      />,
    );
    expect(
      screen.getByRole("button", { name: /What does Determine Original vs\. Innovated Sound do/i }),
    ).toBeInTheDocument();

    // MethodsGuideDialog lists all 40 tools and filters by search
    HTMLDialogElement.prototype.showModal = vi.fn(function (this: HTMLDialogElement) {
      this.setAttribute("open", "");
    });
    HTMLDialogElement.prototype.close = vi.fn(function (this: HTMLDialogElement) {
      this.removeAttribute("open");
    });

    render(<MethodsGuideDialog open={true} onClose={() => {}} />);
    expect(screen.getByText(/Methods & Tools Guide/i)).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "All (40)" })).toBeInTheDocument();

    const search = screen.getByLabelText("Search methods guide");
    fireEvent.change(search, { target: { value: "polarize" } });
    expect(screen.getByText("Determine Original vs. Innovated Sound")).toBeInTheDocument();
  });
});

describe("Always-Available Language Selector, Proto Auto-Exclusion, Preview Matrix & Modal Polish", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  const makeAztecanInspect = (selectedTaxa?: string[] | null): DatasetInspectResponse => {
    const allVarieties = [
      { taxon_id: "ClassicalNahuatl", name: "Classical Nahuatl", glottocode: "clas1250", is_historical: false, looks_like_proto: false, form_count: 100, concept_count: 100 },
      { taxon_id: "Pipil", name: "Pipil", glottocode: "pipi1250", is_historical: false, looks_like_proto: false, form_count: 98, concept_count: 98 },
      { taxon_id: "TetelcingoNahuatl", name: "Tetelcingo Nahuatl", glottocode: "tete1251", is_historical: false, looks_like_proto: false, form_count: 99, concept_count: 99 },
      { taxon_id: "ZacapoaxtlaNahuatl", name: "Zacapoaxtla Nahuatl", glottocode: "high1278", is_historical: false, looks_like_proto: false, form_count: 96, concept_count: 96 },
      { taxon_id: "HuastecaNahuatl", name: "Huasteca Nahuatl", glottocode: "east2538", is_historical: false, looks_like_proto: false, form_count: 97, concept_count: 97 },
      { taxon_id: "MecayapanNahuatl", name: "Mecayapan Nahuatl", glottocode: "isth1242", is_historical: false, looks_like_proto: false, form_count: 95, concept_count: 95 },
      { taxon_id: "PajapanNahuatl", name: "Pajapan Nahuatl", glottocode: "isth1244", is_historical: false, looks_like_proto: false, form_count: 94, concept_count: 94 },
      { taxon_id: "Pochutec", name: "Pochutec", glottocode: "poch1241", is_historical: false, looks_like_proto: false, form_count: 90, concept_count: 90 },
      { taxon_id: "ProtoAztecan", name: "Proto-Aztecan", glottocode: null, is_historical: true, looks_like_proto: true, form_count: 100, concept_count: 100 },
    ];
    const includesProto = Boolean(selectedTaxa && selectedTaxa.includes("ProtoAztecan"));
    const activeCount = selectedTaxa ? selectedTaxa.length : 8;
    const previewTaxa = includesProto
      ? ["ClassicalNahuatl", "Pipil", "Pochutec", "ProtoAztecan"]
      : ["ClassicalNahuatl", "Pipil", "Pochutec", "TetelcingoNahuatl"];

    return {
      valid: true,
      dataset_id: "davletshinaztecan",
      dataset_path: "/data/lexibank/davletshinaztecan/cldf",
      kind: "cldf",
      taxon_count: activeCount,
      concept_count: 100,
      form_count: activeCount * 95,
      paradigm_count: 0,
      has_paradigms_available: false,
      include_paradigms: false,
      is_synthphylo_blind_bundle: false,
      zero_leakage_verified: false,
      hierarchical_recommended: false,
      large_taxa_warning: false,
      needs_concept_subsetting: false,
      needs_taxon_selection: false,
      total_available_taxa: 9,
      total_available_concepts: 100,
      auto_excluded_proto_taxa: includesProto ? [] : ["ProtoAztecan"],
      varieties: allVarieties,
      top_shared_concepts: [
        { concept_id: "GOOD", gloss: "good", taxon_coverage: activeCount, form_count: activeCount },
        { concept_id: "ALL", gloss: "all", taxon_coverage: activeCount, form_count: activeCount },
        { concept_id: "ASH", gloss: "ash", taxon_coverage: activeCount, form_count: activeCount },
      ],
      preview_taxa: previewTaxa,
      preview_rows: [
        {
          concept_id: "GOOD",
          forms_by_taxon: { ClassicalNahuatl: ["kwalli"], Pipil: ["yek"], Pochutec: ["kwali"], TetelcingoNahuatl: ["kwali"] },
          segments_by_taxon: {
            ClassicalNahuatl: [["kʷ", "a", "l", "l", "i"]],
            Pipil: [["j", "e", "k"]],
            Pochutec: [["kʷ", "a", "l", "i"]],
            TetelcingoNahuatl: [["kʷ", "a", "l", "i"]],
          },
        },
        {
          concept_id: "ALL",
          forms_by_taxon: { ClassicalNahuatl: ["moʧi"], Pipil: ["muʧi"], Pochutec: ["muʧi"], TetelcingoNahuatl: ["noʧi"] },
          segments_by_taxon: {
            ClassicalNahuatl: [["m", "o", "t͡ʃ", "i"]],
            Pipil: [["m", "u", "t͡ʃ", "i"]],
            Pochutec: [["m", "u", "t͡ʃ", "i"]],
            TetelcingoNahuatl: [["n", "o", "t͡ʃ", "i"]],
          },
        },
        {
          concept_id: "ASH",
          forms_by_taxon: { ClassicalNahuatl: ["neʃtli"], Pipil: ["neʃti"], Pochutec: ["neʃt"], TetelcingoNahuatl: ["neʃtli"] },
          segments_by_taxon: {
            ClassicalNahuatl: [["n", "e", "ʃ", "t͡ɬ", "i"]],
            Pipil: [["n", "e", "ʃ", "t", "i"]],
            Pochutec: [["n", "e", "ʃ", "t"]],
            TetelcingoNahuatl: [["n", "e", "ʃ", "t͡ɬ", "i"]],
          },
        },
      ],
      warnings: [],
      errors: [],
    };
  };

  it("shows collapsible Select Languages on 9-taxon dataset with ProtoAztecan auto-expanded, auto-unchecked, amber Proto badge & callout, and re-checking includes it in selected_taxa", async () => {
    vi.spyOn(apiClient, "listLocalDatasets").mockResolvedValue({
      datasets: [
        {
          id: "davletshinaztecan",
          name: "davletshinaztecan",
          path: "/data/lexibank/davletshinaztecan/cldf",
          kind: "cldf",
          source_root: "datasets_dir",
          has_paradigms: false,
          taxon_count_hint: 9,
          concept_count_hint: 100,
        },
      ],
      roots: ["/data"],
    });

    const inspectSpy = vi
      .spyOn(apiClient, "inspectDataset")
      .mockImplementation(async (payload) => makeAztecanInspect(payload.selected_taxa));

    const onSelectionChange = vi.fn();

    render(
      <LocalDatasetPicker
        selectedPath="/data/lexibank/davletshinaztecan/cldf"
        includeParadigms={false}
        paradigmsPath={null}
        hierarchicalThreshold={15}
        inspect={makeAztecanInspect(null)}
        selectedTaxa={null}
        selectedConcepts={null}
        topKConcepts={null}
        onInspectStart={() => {}}
        onSelectionChange={onSelectionChange}
        onInspectError={() => {}}
      />,
    );

    // Collapsible Select Languages header is visible & auto-expanded because ProtoAztecan looks_like_proto=true
    const toggleBtn = screen.getByTestId("language-selector-toggle");
    expect(toggleBtn).toHaveAttribute("aria-expanded", "true");
    expect(toggleBtn).toHaveTextContent("Select Languages (8/9)");

    // Amber callout banner shown with exact wording
    const callout = screen.getByTestId("excluded-proto-callout");
    expect(callout).toHaveTextContent(
      "Excluded ProtoAztecan (looks like a proto-language — re-check to include)",
    );

    // Crisp amber Proto pill badge next to ProtoAztecan
    expect(screen.getByTestId("proto-badge-ProtoAztecan")).toHaveTextContent("Proto");

    // ProtoAztecan checkbox starts unchecked, ClassicalNahuatl starts checked
    const protoCheckbox = screen.getByLabelText(/ProtoAztecan/i) as HTMLInputElement;
    const nahuatlCheckbox = screen.getByLabelText(/ClassicalNahuatl/i) as HTMLInputElement;
    expect(protoCheckbox.checked).toBe(false);
    expect(nahuatlCheckbox.checked).toBe(true);

    // Re-checking ProtoAztecan immediately checks it, hides the amber callout, and passes explicit selected_taxa including ProtoAztecan
    fireEvent.click(protoCheckbox);

    expect(protoCheckbox.checked).toBe(true);
    expect(toggleBtn).toHaveTextContent("Select Languages (9/9)");
    expect(screen.queryByTestId("excluded-proto-callout")).toBeNull();

    await waitFor(() => {
      expect(inspectSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          dataset_path: "/data/lexibank/davletshinaztecan/cldf",
          selected_taxa: expect.arrayContaining(["ClassicalNahuatl", "ProtoAztecan"]),
        }),
        expect.any(Object),
      );
    });
    const lastPayload = inspectSpy.mock.calls[inspectSpy.mock.calls.length - 1][0];
    expect(lastPayload.selected_taxa).toHaveLength(9);
    expect(onSelectionChange).toHaveBeenCalledWith(
      expect.objectContaining({
        selectedTaxa: expect.arrayContaining(["ProtoAztecan"]),
      }),
    );
  });

  it("starts Select Languages collapsed on small datasets without proto-languages, expands on click, and enforces minimum 2 languages", async () => {
    vi.spyOn(apiClient, "listLocalDatasets").mockResolvedValue({ datasets: [], roots: [] });
    const smallInspect: DatasetInspectResponse = {
      valid: true,
      dataset_id: "small_modern_3l",
      dataset_path: "/data/small_modern_3l",
      kind: "wordlist_json",
      taxon_count: 3,
      concept_count: 60,
      form_count: 180,
      paradigm_count: 0,
      has_paradigms_available: false,
      include_paradigms: false,
      is_synthphylo_blind_bundle: false,
      zero_leakage_verified: false,
      hierarchical_recommended: false,
      large_taxa_warning: false,
      needs_concept_subsetting: false,
      needs_taxon_selection: false,
      total_available_taxa: 3,
      total_available_concepts: 60,
      auto_excluded_proto_taxa: [],
      varieties: [
        { taxon_id: "LangA", name: "Language A", is_historical: false, looks_like_proto: false, form_count: 60, concept_count: 60 },
        { taxon_id: "LangB", name: "Language B", is_historical: false, looks_like_proto: false, form_count: 60, concept_count: 60 },
        { taxon_id: "LangC", name: "Language C", is_historical: false, looks_like_proto: false, form_count: 60, concept_count: 60 },
      ],
      top_shared_concepts: [],
      preview_taxa: ["LangA", "LangB", "LangC"],
      preview_rows: [],
      warnings: [],
      errors: [],
    };

    const inspectSpy = vi
      .spyOn(apiClient, "inspectDataset")
      .mockResolvedValue({ ...smallInspect, taxon_count: 2 });

    render(
      <LocalDatasetPicker
        selectedPath="/data/small_modern_3l"
        includeParadigms={false}
        paradigmsPath={null}
        hierarchicalThreshold={15}
        inspect={smallInspect}
        selectedTaxa={null}
        selectedConcepts={null}
        topKConcepts={null}
        onInspectStart={() => {}}
        onSelectionChange={() => {}}
        onInspectError={() => {}}
      />,
    );

    // Starts collapsed with clean 1-line header
    const toggleBtn = screen.getByTestId("language-selector-toggle");
    expect(toggleBtn).toHaveAttribute("aria-expanded", "false");
    expect(toggleBtn).toHaveTextContent("Select Languages (3/3)");
    expect(screen.queryByLabelText(/LangA/i)).toBeNull();
    expect(screen.queryByTestId("excluded-proto-callout")).toBeNull();

    // Expands on click
    fireEvent.click(toggleBtn);
    expect(toggleBtn).toHaveAttribute("aria-expanded", "true");
    const cbA = screen.getByLabelText(/LangA/i) as HTMLInputElement;
    const cbB = screen.getByLabelText(/LangB/i) as HTMLInputElement;
    const cbC = screen.getByLabelText(/LangC/i) as HTMLInputElement;
    expect(cbA.checked).toBe(true);
    expect(cbB.checked).toBe(true);
    expect(cbC.checked).toBe(true);

    // Uncheck LangC -> triggers inspect with ["LangA", "LangB"] and locks remaining 2 with clear hint
    fireEvent.click(cbC);
    expect(cbC.checked).toBe(false);
    expect(toggleBtn).toHaveTextContent("Select Languages (2/3)");
    expect(screen.getByTestId("min-languages-hint")).toHaveTextContent(
      /At least 2 languages must remain selected/i,
    );
    expect(cbA).toBeDisabled();
    expect(cbB).toBeDisabled();
    expect(cbC).not.toBeDisabled();

    await waitFor(() => {
      expect(inspectSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          dataset_path: "/data/small_modern_3l",
          selected_taxa: ["LangA", "LangB"],
        }),
        expect.any(Object),
      );
    });
  });

  it("wires proto auto-exclusion and explicit selected_taxa through NewRunDialog launch (including re-checking ProtoAztecan and uploaded CLDF)", async () => {
    vi.spyOn(apiClient, "listLocalDatasets").mockResolvedValue({
      datasets: [
        {
          id: "davletshinaztecan",
          name: "davletshinaztecan",
          path: "/data/lexibank/davletshinaztecan/cldf",
          kind: "cldf",
          source_root: "datasets_dir",
          has_paradigms: false,
          taxon_count_hint: 9,
          concept_count_hint: 100,
        },
      ],
      roots: ["/data"],
    });
    vi.spyOn(apiClient, "getProvidersStatus").mockResolvedValue({
      internet_available: true,
      checked_utc: "2026-12-30T19:00:00Z",
      providers: [
        {
          id: "anthropic",
          label: "Anthropic",
          is_local: false,
          default_api_base: "",
          key_configured: true,
          key_env_hint: "ANTHROPIC_API_KEY",
          reachable: true,
        },
      ],
    });
    vi.spyOn(apiClient, "getProviderModels").mockResolvedValue({
      ok: true,
      provider: "anthropic",
      api_base: "",
      models: [
        { id: "claude-sonnet-4-5", label: "Claude Sonnet 4.5", loaded: null, recommended: true },
      ],
      error: null,
    });
    vi.spyOn(apiClient, "inspectDataset").mockImplementation(async (payload) =>
      makeAztecanInspect(payload.selected_taxa),
    );
    const createSpy = vi.spyOn(apiClient, "createRun").mockResolvedValue({
      run_id: "run-aztecan-1",
      run_dir: "/tmp/run-aztecan-1",
      pid: 9999,
      command_preview: [],
      status: "live",
    });

    HTMLDialogElement.prototype.showModal = vi.fn(function (this: HTMLDialogElement) {
      this.setAttribute("open", "");
    });
    HTMLDialogElement.prototype.close = vi.fn(function (this: HTMLDialogElement) {
      this.removeAttribute("open");
    });

    render(<NewRunDialog open={true} onClose={() => {}} onRunCreated={() => {}} />);

    // Click davletshinaztecan in Local Datasets
    const entryBtn = await screen.findByText("davletshinaztecan");
    fireEvent.click(entryBtn);

    // Wait for auto-expanded selector and IPA Preview Matrix with readable glosses & stripped taxon headers
    const callout = await screen.findByTestId("excluded-proto-callout");
    expect(callout).toHaveTextContent(
      "Excluded ProtoAztecan (looks like a proto-language — re-check to include)",
    );
    expect(screen.getByText("GOOD")).toBeInTheDocument();
    expect(screen.getByText("ALL")).toBeInTheDocument();
    expect(screen.getByText("ASH")).toBeInTheDocument();
    expect(screen.getAllByText("ClassicalNahuatl").length).toBeGreaterThan(0);

    // Re-check ProtoAztecan and launch -> POST /api/runs receives explicit 9-taxon selected_taxa!
    const protoCb = screen.getByLabelText(/ProtoAztecan/i) as HTMLInputElement;
    fireEvent.click(protoCb);
    await waitFor(() => {
      expect(screen.getByTestId("language-selector-toggle")).toHaveTextContent(
        "Select Languages (9/9)",
      );
    });

    fireEvent.click(screen.getByRole("button", { name: /Launch Reconstruction/i }));

    await waitFor(() => {
      expect(createSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          dataset_path: "/data/lexibank/davletshinaztecan/cldf",
          selected_taxa: expect.arrayContaining(["ClassicalNahuatl", "ProtoAztecan"]),
        }),
      );
    });
    expect(createSpy.mock.calls[0][0].selected_taxa).toHaveLength(9);
  });

  it("renders readable concept glosses and Gentium Plus IPA forms in DatasetPreviewPanel and closes MethodsGuideDialog cleanly on Escape", () => {
    const aztecanInspect = makeAztecanInspect(null);
    const { container } = render(<DatasetPreviewPanel inspect={aztecanInspect} />);

    expect(screen.getByText("GOOD")).toBeInTheDocument();
    expect(screen.getByText("ALL")).toBeInTheDocument();
    expect(screen.getByText("ASH")).toBeInTheDocument();
    expect(screen.getByText("ClassicalNahuatl")).toBeInTheDocument();
    expect(container.querySelectorAll(".ipa-form").length).toBeGreaterThan(0);

    // MethodsGuideDialog closes cleanly on Escape even while search input has text
    HTMLDialogElement.prototype.showModal = vi.fn(function (this: HTMLDialogElement) {
      this.setAttribute("open", "");
    });
    HTMLDialogElement.prototype.close = vi.fn(function (this: HTMLDialogElement) {
      this.removeAttribute("open");
    });

    const onClose = vi.fn();
    render(<MethodsGuideDialog open={true} onClose={onClose} />);
    const searchInput = screen.getByLabelText("Search methods guide");
    fireEvent.change(searchInput, { target: { value: "polarize" } });
    fireEvent.keyDown(searchInput, { key: "Escape" });

    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("renders auto-expanded language selector for uploaded CLDF datasets and flips model dropdown upward near modal footer", async () => {
    const uploadedInspect = {
      ...makeAztecanInspect(null),
      dataset_path: "/tmp/staged/upload_1/cldf",
    };

    vi.spyOn(apiClient, "listLocalDatasets").mockResolvedValue({ datasets: [], roots: [] });
    vi.spyOn(apiClient, "getProvidersStatus").mockResolvedValue({
      internet_available: true,
      checked_utc: "2026-12-30T19:00:00Z",
      providers: [
        {
          id: "gemini",
          label: "Gemini",
          is_local: false,
          default_api_base: "",
          key_configured: true,
          key_env_hint: "GEMINI_API_KEY",
          reachable: true,
        },
      ],
    });
    vi.spyOn(apiClient, "getProviderModels").mockResolvedValue({
      ok: true,
      provider: "gemini",
      api_base: "",
      models: [
        { id: "gemini-4-helium", label: "Gemini 4 Helium", loaded: null, recommended: true },
        { id: "gemini-2.5-pro", label: "Gemini 2.5 Pro", loaded: null, recommended: true },
      ],
      error: null,
    });
    vi.spyOn(apiClient, "uploadDatasetFiles").mockResolvedValue({
      upload_id: "upload_1",
      staged_path: "/tmp/staged/upload_1/cldf",
      kind: "cldf",
      files: ["cldf-metadata.json", "languages.csv", "parameters.csv", "forms.csv"],
      paradigms_path: null,
      inspect: uploadedInspect,
      warnings: [],
      errors: [],
    });
    const inspectSpy = vi
      .spyOn(apiClient, "inspectDataset")
      .mockImplementation(async (payload) => ({
        ...makeAztecanInspect(payload.selected_taxa),
        dataset_path: "/tmp/staged/upload_1/cldf",
      }));
    const createSpy = vi.spyOn(apiClient, "createRun").mockResolvedValue({
      run_id: "run-uploaded-1",
      run_dir: "/tmp/run-uploaded-1",
      pid: 4242,
      command_preview: [],
      status: "live",
    });

    HTMLDialogElement.prototype.showModal = vi.fn(function (this: HTMLDialogElement) {
      this.setAttribute("open", "");
    });
    HTMLDialogElement.prototype.close = vi.fn(function (this: HTMLDialogElement) {
      this.removeAttribute("open");
    });

    render(<NewRunDialog open={true} onClose={() => {}} onRunCreated={() => {}} />);

    // Switch to Upload Files tab and upload a CLDF zip
    fireEvent.click(screen.getByRole("tab", { name: /Upload Files/i }));
    const fileInput = screen.getByLabelText("Upload dataset files");
    const mockZip = new File(["PK"], "aztecan.zip", { type: "application/zip" });
    fireEvent.change(fileInput, { target: { files: [mockZip] } });

    // Auto-expanded language selector appears for uploaded CLDF with ProtoAztecan excluded
    const callout = await screen.findByTestId("excluded-proto-callout");
    expect(callout).toHaveTextContent(
      "Excluded ProtoAztecan (looks like a proto-language — re-check to include)",
    );
    expect(screen.getByTestId("language-selector-toggle")).toHaveTextContent(
      "Select Languages (8/9)",
    );

    // Unchecking one more variety re-triggers inspectDataset on uploaded dataset
    fireEvent.click(screen.getByLabelText(/Pipil/i));
    await waitFor(() => {
      expect(inspectSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          dataset_path: "/tmp/staged/upload_1/cldf",
          selected_taxa: expect.not.arrayContaining(["ProtoAztecan", "Pipil"]),
        }),
        expect.any(Object),
      );
    });

    // Switch to Gemini and open live model dropdown when input is near modal footer -> flips upward
    fireEvent.click(screen.getByRole("button", { name: /^Gemini/i }));
    const modelInput = await screen.findByRole("combobox", { name: /Model \(Gemini\)/i });
    await waitFor(() => {
      expect(screen.getByText(/2 live models discovered/i)).toBeInTheDocument();
    });

    // Simulate tight space below input (near modal footer) and ample space above
    const inputWrap = modelInput.parentElement as HTMLElement;
    vi.spyOn(inputWrap, "getBoundingClientRect").mockReturnValue({
      top: 620,
      bottom: 652,
      left: 20,
      right: 420,
      width: 400,
      height: 32,
      x: 20,
      y: 620,
      toJSON: () => ({}),
    });
    const scrollContainer = inputWrap.closest(".overflow-y-auto") as HTMLElement;
    vi.spyOn(scrollContainer, "getBoundingClientRect").mockReturnValue({
      top: 80,
      bottom: 720,
      left: 0,
      right: 680,
      width: 680,
      height: 640,
      x: 0,
      y: 80,
      toJSON: () => ({}),
    });

    fireEvent.focus(modelInput);
    const listbox = await screen.findByRole("listbox", { name: /Live models for Gemini/i });
    expect(listbox).toHaveAttribute("data-placement", "up");
    expect(listbox).toHaveTextContent("gemini-4-helium");

    // Pick gemini-4-helium and launch -> passes explicit 7-taxon selected_taxa
    fireEvent.click(screen.getByRole("option", { name: /gemini-4-helium/i }));
    fireEvent.click(screen.getByRole("button", { name: /Launch Reconstruction/i }));

    await waitFor(() => {
      expect(createSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          dataset_path: "/tmp/staged/upload_1/cldf",
          model: "gemini-4-helium",
          selected_taxa: expect.arrayContaining(["ClassicalNahuatl"]),
        }),
      );
    });
    const launchedTaxa = createSpy.mock.calls[0][0].selected_taxa;
    expect(launchedTaxa).toHaveLength(7);
    expect(launchedTaxa).not.toContain("ProtoAztecan");
    expect(launchedTaxa).not.toContain("Pipil");
  });
});

describe("Resume from Checkpoint UI (crashed & stopped runs)", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    useWorkbenchStore.getState().selectRun(null);
  });

  function makeRunDetailFixture(opts: {
    runId?: string;
    status: RunStatus;
    latestRev?: number;
    canResumeCheckpoint?: boolean;
    lastError?: string | null;
    stderrTail?: string | null;
    exitCode?: number | null;
    isExternal?: boolean;
    readOnly?: boolean;
    activeTurnStartedUtc?: string | null;
  }): RunDetailResponse {
    const runId = opts.runId ?? "run_aztecan_01";
    const latestRev = opts.latestRev ?? 14;
    const isTerminal =
      opts.status === "crashed" ||
      opts.status === "stopped" ||
      opts.status === "finalized";
    const run: RunSummaryDTO = {
      run_id: runId,
      display_name: "aztecan_cldf",
      run_dir: `/tmp/runs/${runId}`,
      dataset_id: "davletshinaztecan",
      model_id: "gemini/gemini-2.5-pro",
      kind: opts.isExternal ? "external" : isTerminal ? "historical" : "ui_launched",
      is_external: Boolean(opts.isExternal),
      read_only: opts.readOnly ?? isTerminal,
      steering_unlocked: false,
      status: opts.status,
      latest_rev: latestRev,
      hydrated_snapshot_rev: latestRev,
      live_board_rev: latestRev,
      turn_count: 12,
      tool_call_count: 34,
      taxon_count: 8,
      concept_count: 100,
      include_paradigms: false,
      is_hierarchical: false,
      has_pending_ask_linguist: false,
      created_utc: "2026-12-30T18:00:00Z",
      last_activity_utc: "2026-12-30T19:00:00Z",
      can_resume_checkpoint: opts.canResumeCheckpoint ?? false,
      usage: {
        provider_turn_count: 12,
        input_tokens: 42000,
        cached_input_tokens: 10000,
        output_tokens: 4200,
        reasoning_output_tokens: 1200,
        total_tokens: 46200,
        cost_usd: 0.18,
        elapsed_seconds: 125,
        context_tokens_used: 38000,
        context_ceiling_tokens: 300000,
        soft_compaction_watermark_tokens: 210000,
        hard_reserve_watermark_tokens: 270000,
        compaction_count: 0,
      },
    };
    const liveness: RunLivenessInfo = {
      status: opts.status,
      pid: opts.status === "live" ? 43210 : null,
      pid_alive: opts.status === "live",
      last_activity_utc: "2026-12-30T19:00:00Z",
      seconds_since_activity: 4,
      has_ui_trace: true,
      has_checkpoint: true,
      has_workspace_events: true,
      has_request_journal: true,
      is_legacy_fixed_tree: false,
      inbox_path: null,
      inbox_size_bytes: 0,
      checkpoint_inbox_offset: 0,
      inbox_unacknowledged: false,
      active_turn_started_utc: opts.activeTurnStartedUtc ?? null,
      active_model_id: "gemini/gemini-2.5-pro",
      last_error: opts.lastError ?? null,
      stderr_tail: opts.stderrTail ?? null,
      exit_code: opts.exitCode ?? null,
      can_resume_checkpoint: opts.canResumeCheckpoint ?? false,
    };
    return {
      run,
      liveness,
      hierarchical: {
        is_hierarchical: false,
        hierarchical_threshold: 15,
        triage_partition: null,
        manifest: null,
        views: [],
        subsessions: [],
      },
      pending_ask_linguist: null,
      pending_ask_linguist_queue: [],
      queued_interventions: [],
      delivered_interventions: [],
      available_artifacts: [],
      available_revs: [0, latestRev],
      rev_metadata: [],
      substance_v2_audit: null,
      latest_board: null,
    };
  }

  it("renders prominent Resume from Checkpoint (rev N) next to Clone & Fix Config on resumable crashed RunErrorCard with spinner and inline error", () => {
    const onResume = vi.fn();
    const onClone = vi.fn();
    const { rerender } = render(
      <RunErrorCard
        status="crashed"
        lastError="KeyError: 'adj_vowel_front'"
        exitCode={1}
        modelId="gemini/gemini-2.5-pro"
        canResumeCheckpoint={true}
        latestRev={14}
        onResumeFromCheckpoint={onResume}
        onCloneAndFixConfig={onClone}
      />,
    );

    const resumeBtn = screen.getByRole("button", {
      name: /Resume from Checkpoint \(rev 14\)/i,
    });
    expect(resumeBtn).toBeInTheDocument();
    expect(resumeBtn).not.toBeDisabled();
    expect(
      screen.getByRole("button", { name: /Clone & Fix Config/i }),
    ).toBeInTheDocument();

    fireEvent.click(resumeBtn);
    expect(onResume).toHaveBeenCalledTimes(1);

    // Loading state shows Resuming… and disables button
    rerender(
      <RunErrorCard
        status="crashed"
        lastError="KeyError: 'adj_vowel_front'"
        exitCode={1}
        canResumeCheckpoint={true}
        latestRev={14}
        resumingCheckpoint={true}
        onResumeFromCheckpoint={onResume}
        onCloneAndFixConfig={onClone}
      />,
    );
    const loadingBtn = screen.getByRole("button", { name: /Resuming…/i });
    expect(loadingBtn).toBeDisabled();

    // Error state shows inline error clearly
    rerender(
      <RunErrorCard
        status="crashed"
        lastError="KeyError: 'adj_vowel_front'"
        exitCode={1}
        canResumeCheckpoint={true}
        latestRev={14}
        resumeError="checkpoint.json not found"
        onResumeFromCheckpoint={onResume}
        onCloneAndFixConfig={onClone}
      />,
    );
    expect(screen.getByTestId("resume-checkpoint-error")).toHaveTextContent(
      "checkpoint.json not found",
    );

    // Non-resumable crashed run hides Resume from Checkpoint while keeping Clone & Fix Config
    rerender(
      <RunErrorCard
        status="crashed"
        lastError="KeyError: 'adj_vowel_front'"
        exitCode={1}
        canResumeCheckpoint={false}
        latestRev={14}
        onResumeFromCheckpoint={onResume}
        onCloneAndFixConfig={onClone}
      />,
    );
    expect(screen.queryByRole("button", { name: /Resume from Checkpoint/i })).toBeNull();
    expect(
      screen.getByRole("button", { name: /Clone & Fix Config/i }),
    ).toBeInTheDocument();
  });

  it("renders Run Stopped card with Resume from Checkpoint on stopped resumable runs and hides on non-resumable & finalized runs in AgentStreamPane", () => {
    const onResumeCheckpoint = vi.fn();
    const onClone = vi.fn();
    const basePaneProps = {
      items: [] as UIStreamItem[],
      filter: "clean" as const,
      subsessionFilter: null,
      hierarchical: null,
      pendingAskLinguist: null,
      queuedInterventions: [],
      availableArtifacts: [],
      substanceAudit: null,
      activeTurnStartedUtc: null,
      activeModelId: "gemini/gemini-2.5-pro",
      providerRetryBanner: null,
      connectionState: "connected" as const,
      composerDraft: "",
      canControlAgent: false,
      highlightedEventId: null,
      onFilterChange: () => {},
      onSubsessionFilterChange: () => {},
      onComposerDraftChange: () => {},
      onSubmitSteering: async () => {},
      onEditQueued: async () => {},
      onCancelQueued: async () => {},
      onSubmitAskLinguist: async () => {},
      onResume: async () => {},
      onRequestUnlockExternal: () => {},
      onViewOnTree: () => {},
      onClickProseEntity: () => {},
      onOpenDiff: () => {},
      onResumeFromCheckpoint: onResumeCheckpoint,
      onCloneAndFixConfig: onClone,
    };

    // 1. Stopped + resumable -> shows calm Run Stopped notice card with Resume from Checkpoint (rev 9) + Clone & Fix Config
    const { rerender } = render(
      <AgentStreamPane
        {...basePaneProps}
        runDetail={makeRunDetailFixture({
          status: "stopped",
          latestRev: 9,
          canResumeCheckpoint: true,
        })}
        latestRev={9}
      />,
    );
    expect(screen.getByText("Run Stopped")).toBeInTheDocument();
    const stoppedResumeBtn = screen.getByRole("button", {
      name: /Resume from Checkpoint \(rev 9\)/i,
    });
    expect(stoppedResumeBtn).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /Clone & Fix Config/i }),
    ).toBeInTheDocument();
    fireEvent.click(stoppedResumeBtn);
    expect(onResumeCheckpoint).toHaveBeenCalledTimes(1);

    // 2. Stopped + non-resumable -> hides Run Stopped card & Resume button
    rerender(
      <AgentStreamPane
        {...basePaneProps}
        runDetail={makeRunDetailFixture({
          status: "stopped",
          latestRev: 9,
          canResumeCheckpoint: false,
        })}
        latestRev={9}
      />,
    );
    expect(screen.queryByText("Run Stopped")).toBeNull();
    expect(screen.queryByRole("button", { name: /Resume from Checkpoint/i })).toBeNull();

    // 3. Finalized -> hides Resume from Checkpoint completely
    rerender(
      <AgentStreamPane
        {...basePaneProps}
        runDetail={makeRunDetailFixture({
          status: "finalized",
          latestRev: 20,
          canResumeCheckpoint: false,
        })}
        latestRev={20}
      />,
    );
    expect(screen.queryByText("Run Stopped")).toBeNull();
    expect(screen.queryByRole("button", { name: /Resume from Checkpoint/i })).toBeNull();

    // 4. Crashed + resumable -> shows RunErrorCard with Resume from Checkpoint (rev 14)
    rerender(
      <AgentStreamPane
        {...basePaneProps}
        runDetail={makeRunDetailFixture({
          status: "crashed",
          latestRev: 14,
          canResumeCheckpoint: true,
          lastError: "Subprocess exited with code 1",
          exitCode: 1,
        })}
        latestRev={14}
      />,
    );
    expect(screen.getByText("Subprocess Crashed")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /Resume from Checkpoint \(rev 14\)/i }),
    ).toBeInTheDocument();

    // 5. RunStoppedCard standalone error & spinner states
    render(
      <RunStoppedCard
        latestRev={7}
        canResumeCheckpoint={true}
        resumingCheckpoint={false}
        resumeError="Run is already live"
        onResumeFromCheckpoint={onResumeCheckpoint}
        onCloneAndFixConfig={onClone}
      />,
    );
    expect(screen.getByTestId("resume-checkpoint-error")).toHaveTextContent(
      "Run is already live",
    );
  });

  it("renders compact Resume button in AppHeader strictly for resumable crashed/stopped runs and hides on finalized/non-resumable", () => {
    const onResumeCheckpoint = vi.fn();
    const baseHeaderProps = {
      usage: null,
      latestRev: 14,
      theme: "light" as const,
      isPoppedOut: false,
      canControlAgent: false,
      onToggleSidebar: () => {},
      onOpenNewRun: () => {},
      onOpenCommandJump: () => {},
      onOpenMethodsGuide: () => {},
      onChangeTheme: () => {},
      onPause: () => {},
      onResume: () => {},
      onResumeFromCheckpoint: onResumeCheckpoint,
      onStop: () => {},
      onPopout: () => {},
    };

    // Crashed + resumable -> shows compact Resume button
    const { rerender } = render(
      <AppHeader
        {...baseHeaderProps}
        runDetail={makeRunDetailFixture({
          status: "crashed",
          latestRev: 14,
          canResumeCheckpoint: true,
        })}
      />,
    );
    const headerBtn = screen.getByRole("button", { name: /^Resume$/i });
    expect(headerBtn).toHaveAttribute("title", "Resume from Checkpoint (rev 14)");
    fireEvent.click(headerBtn);
    expect(onResumeCheckpoint).toHaveBeenCalledTimes(1);

    // Stopped + resumable + in-flight -> shows Resuming… disabled
    rerender(
      <AppHeader
        {...baseHeaderProps}
        resumingCheckpoint={true}
        runDetail={makeRunDetailFixture({
          status: "stopped",
          latestRev: 14,
          canResumeCheckpoint: true,
        })}
      />,
    );
    expect(screen.getByRole("button", { name: /Resuming…/i })).toBeDisabled();

    // Non-resumable crashed -> hidden
    rerender(
      <AppHeader
        {...baseHeaderProps}
        runDetail={makeRunDetailFixture({
          status: "crashed",
          latestRev: 14,
          canResumeCheckpoint: false,
        })}
      />,
    );
    expect(screen.queryByRole("button", { name: /^Resume$/i })).toBeNull();

    // Finalized -> hidden
    rerender(
      <AppHeader
        {...baseHeaderProps}
        runDetail={makeRunDetailFixture({
          status: "finalized",
          latestRev: 14,
          canResumeCheckpoint: false,
        })}
      />,
    );
    expect(screen.queryByRole("button", { name: /^Resume$/i })).toBeNull();
  });

  it("calls POST /api/runs/{id}/resume-checkpoint via apiClient and transitions MainWorkbenchRoute cleanly back to LIVE", async () => {
    // 1. Verify exact HTTP method, URL, and JSON payload of apiClient.resumeFromCheckpoint
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          run_id: "run_crash_42",
          run_dir: "/tmp/runs/run_crash_42",
          pid: 55123,
          resumed_from_rev: 14,
          command_preview: ["python", "-m", "cognate_reconstruction", "--resume"],
          status: "live",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const apiResp = await apiClient.resumeFromCheckpoint("run_crash_42", {
      resume_max_turns: 40,
    });
    expect(apiResp.pid).toBe(55123);
    expect(apiResp.resumed_from_rev).toBe(14);
    expect(apiResp.status).toBe("live");
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/runs/run_crash_42/resume-checkpoint",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ resume_max_turns: 40 }),
      }),
    );
    fetchMock.mockRestore();

    // 2. End-to-end MainWorkbenchRoute wiring: crashed -> click Resume from Checkpoint -> LIVE with ElapsedTimerRow & SSE reconnect
    const crashedDetail = makeRunDetailFixture({
      runId: "run_crash_42",
      status: "crashed",
      latestRev: 14,
      canResumeCheckpoint: true,
      lastError: "KeyError: 'adj_vowel_front'",
      stderrTail: "Traceback line 1098",
      exitCode: 1,
    });
    const liveDetail = makeRunDetailFixture({
      runId: "run_crash_42",
      status: "live",
      latestRev: 14,
      canResumeCheckpoint: false,
      lastError: null,
      stderrTail: null,
      exitCode: null,
      readOnly: false,
    });

    let detailPhase: "crashed" | "live" = "crashed";
    vi.spyOn(apiClient, "sessionInfo").mockResolvedValue({
      authenticated: true,
      runs_dir: "/tmp/runs",
      datasets_dir: null,
      default_run_id: "run_crash_42",
      explicit_run_ids: [],
    });
    const listRunsSpy = vi.spyOn(apiClient, "listRuns").mockImplementation(async () => ({
      runs: [detailPhase === "crashed" ? crashedDetail.run : liveDetail.run],
      runs_dir: "/tmp/runs",
      explicit_runs: [],
    }));
    const detailSpy = vi.spyOn(apiClient, "getRunDetail").mockImplementation(async () =>
      detailPhase === "crashed" ? crashedDetail : liveDetail,
    );
    vi.spyOn(apiClient, "getRunWordlist").mockResolvedValue({
      dataset_id: "davletshinaztecan",
      taxa: [],
      concept_ids: [],
      forms: [],
      include_paradigms: false,
      paradigms: [],
    });
    vi.spyOn(apiClient, "getRunHistory").mockResolvedValue({
      run_id: "run_crash_42",
      stage: "single",
      subsession_id: null,
      items: [],
      cursor: "we:100|ut:50|rq:10|ck:1",
      hydrated_from_fallback: false,
    });
    vi.spyOn(apiClient, "getSnapshot").mockResolvedValue({
      snapshot: FIXTURE_SNAPSHOT_REV14,
      watermark: {
        rev: 14,
        stage: "single",
        subsession_id: null,
        hydrated_up_to_offset: "we:100|ut:50|rq:10|ck:1",
        synthesized_rev0: false,
        latest_available_rev: 14,
        live_board_rev: 14,
      },
      rev_meta: null,
      available_revs: [0, 14],
    });
    vi.spyOn(apiClient, "getRunBoard").mockResolvedValue({
      run_id: "run_crash_42",
      stage: "single",
      subsession_id: null,
      rev: 14,
      source: "none",
      board: null,
    });

    const sseCloseSpy = vi.fn();
    const sseConnectSpy = vi
      .spyOn(sseClient, "connectRunStream")
      .mockImplementation((opts) => {
        opts.callbacks.onConnectionChange?.("connected", 0);
        return {
          close: sseCloseSpy,
          getCursor: () => opts.initialCursor ?? "",
        };
      });

    const resumeSpy = vi
      .spyOn(apiClient, "resumeFromCheckpoint")
      .mockImplementation(async (runId) => {
        detailPhase = "live";
        return {
          run_id: runId,
          run_dir: `/tmp/runs/${runId}`,
          pid: 61234,
          resumed_from_rev: 14,
          command_preview: ["python", "-m", "cognate_reconstruction", "--resume"],
          status: "live",
        };
      });

    render(<MainWorkbenchRoute />);

    // Crashed state renders RunErrorCard + Resume from Checkpoint (rev 14) + AppHeader Resume
    const resumeCardBtn = await screen.findByRole("button", {
      name: /Resume from Checkpoint \(rev 14\)/i,
    });
    expect(screen.getByText("Subprocess Crashed")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Resume$/i })).toBeInTheDocument();

    const listCallsBefore = listRunsSpy.mock.calls.length;
    const detailCallsBefore = detailSpy.mock.calls.length;
    const sseCallsBefore = sseConnectSpy.mock.calls.length;

    fireEvent.click(resumeCardBtn);

    await waitFor(() => {
      expect(resumeSpy).toHaveBeenCalledWith("run_crash_42");
    });

    // Transitions cleanly back to LIVE: crash card gone, LIVE status pill + scrubber visible, ElapsedTimerRow active, detail + runs + SSE refreshed
    await waitFor(() => {
      expect(screen.queryByText("Subprocess Crashed")).toBeNull();
      expect(screen.getAllByText("LIVE").length).toBeGreaterThanOrEqual(1);
      expect(screen.getByText(/Thinking · awaiting/i)).toBeInTheDocument();
    });
    expect(detailSpy.mock.calls.length).toBeGreaterThan(detailCallsBefore);
    expect(listRunsSpy.mock.calls.length).toBeGreaterThan(listCallsBefore);
    expect(sseConnectSpy.mock.calls.length).toBeGreaterThan(sseCallsBefore);
    expect(sseCloseSpy).toHaveBeenCalled();
  });

  it("displays a clear inline error on RunErrorCard if POST /api/runs/{id}/resume-checkpoint fails", async () => {
    const crashedDetail = makeRunDetailFixture({
      runId: "run_crash_err",
      status: "crashed",
      latestRev: 6,
      canResumeCheckpoint: true,
      lastError: "Provider timeout",
      exitCode: 1,
    });

    vi.spyOn(apiClient, "sessionInfo").mockResolvedValue({
      authenticated: true,
      runs_dir: "/tmp/runs",
      datasets_dir: null,
      default_run_id: "run_crash_err",
      explicit_run_ids: [],
    });
    vi.spyOn(apiClient, "listRuns").mockResolvedValue({
      runs: [crashedDetail.run],
      runs_dir: "/tmp/runs",
      explicit_runs: [],
    });
    vi.spyOn(apiClient, "getRunDetail").mockResolvedValue(crashedDetail);
    vi.spyOn(apiClient, "getRunWordlist").mockResolvedValue({
      dataset_id: "davletshinaztecan",
      taxa: [],
      concept_ids: [],
      forms: [],
      include_paradigms: false,
      paradigms: [],
    });
    vi.spyOn(apiClient, "getRunHistory").mockResolvedValue({
      run_id: "run_crash_err",
      stage: "single",
      subsession_id: null,
      items: [],
      cursor: "we:0|ut:0|rq:0|ck:0",
      hydrated_from_fallback: false,
    });
    vi.spyOn(apiClient, "getSnapshot").mockResolvedValue({
      snapshot: FIXTURE_SNAPSHOT_REV14,
      watermark: {
        rev: 6,
        stage: "single",
        subsession_id: null,
        hydrated_up_to_offset: "we:0|ut:0|rq:0|ck:0",
        synthesized_rev0: false,
        latest_available_rev: 6,
        live_board_rev: 6,
      },
      rev_meta: null,
      available_revs: [0, 6],
    });
    vi.spyOn(apiClient, "getRunBoard").mockResolvedValue({
      run_id: "run_crash_err",
      stage: "single",
      subsession_id: null,
      rev: 6,
      source: "none",
      board: null,
    });
    vi.spyOn(sseClient, "connectRunStream").mockReturnValue({
      close: vi.fn(),
      getCursor: () => "we:0|ut:0|rq:0|ck:0",
    });
    vi.spyOn(apiClient, "resumeFromCheckpoint").mockRejectedValue(
      new Error("Missing launch metadata (.ui_launched.json)"),
    );

    render(<MainWorkbenchRoute />);

    const resumeBtn = await screen.findByRole("button", {
      name: /Resume from Checkpoint \(rev 6\)/i,
    });
    fireEvent.click(resumeBtn);

    const inlineErr = await screen.findByTestId("resume-checkpoint-error");
    expect(inlineErr).toHaveTextContent("Missing launch metadata (.ui_launched.json)");
    expect(screen.getByText("Subprocess Crashed")).toBeInTheDocument();
  });
});
