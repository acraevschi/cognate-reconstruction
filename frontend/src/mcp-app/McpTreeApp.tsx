import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  App,
  applyDocumentTheme,
  applyHostFonts,
  applyHostStyleVariables,
  type McpUiHostCapabilities,
  type McpUiHostContext,
} from "@modelcontextprotocol/ext-apps";
import {
  CheckCircle2,
  GitBranch,
  Loader2,
  MessageSquarePlus,
  RefreshCw,
  Send,
  X,
} from "lucide-react";
import { TreeWorkbench } from "@/components/tree/TreeWorkbench";
import type { RevisionDiffResponse, RevisionMetaDTO } from "@/types/api";
import type {
  SelectedEntity,
  TreeWorkbenchPreferences,
  WorkbenchTab,
} from "@/types/workbench";
import type {
  InputForm,
  LexemeParadigm,
  NodeBoardRollup,
  TaxonSpec,
  WorkspaceSnapshot,
} from "@/types/workspace";
import {
  formatEntityModelContext,
  formatFocusModelContext,
  formatSteerModelContext,
  type FormattedModelContext,
} from "./contextFormatter";

interface SnapshotToolPayload {
  loaded: boolean;
  session_id: string | null;
  dataset_id: string | null;
  run_dir: string | null;
  finalized: boolean;
  rev: number;
  latest_rev: number;
  snapshot: WorkspaceSnapshot | null;
  node_rollups?: Record<string, NodeBoardRollup>;
  revisions?: RevisionMetaDTO[];
  available_revs?: number[];
  wordlist_input?: {
    taxa?: TaxonSpec[];
    forms?: InputForm[];
    paradigms?: LexemeParadigm[];
    include_paradigms?: boolean;
  };
}

interface CompactToolResultPayload {
  loaded?: boolean;
  session_id?: string | null;
  dataset_id?: string | null;
  rev?: number;
  latest_rev?: number;
  finalized?: boolean;
  tool_name?: string;
  summary?: string;
}

function extractStructuredPayload<T>(result: unknown): T | null {
  if (!result || typeof result !== "object") return null;
  const record = result as Record<string, unknown>;
  if (record.structuredContent && typeof record.structuredContent === "object") {
    return record.structuredContent as T;
  }
  const content = record.content;
  if (Array.isArray(content)) {
    for (const block of content) {
      if (
        block &&
        typeof block === "object" &&
        (block as Record<string, unknown>).type === "text" &&
        typeof (block as Record<string, unknown>).text === "string"
      ) {
        try {
          const parsed = JSON.parse((block as Record<string, unknown>).text as string);
          if (parsed && typeof parsed === "object") {
            return parsed as T;
          }
        } catch {
          // Ignore non-JSON text blocks
        }
      }
    }
  }
  return null;
}

function applyHostContextToDocument(ctx: McpUiHostContext | undefined): void {
  if (!ctx) return;
  if (ctx.theme) {
    applyDocumentTheme(ctx.theme);
  }
  if (ctx.styles?.variables) {
    applyHostStyleVariables(ctx.styles.variables);
  }
  if (ctx.styles?.css?.fonts) {
    applyHostFonts(ctx.styles.css.fonts);
  }
}

export function McpTreeApp(): React.JSX.Element {
  const appRef = useRef<App | null>(null);
  const snapshotCacheRef = useRef<Map<string, WorkspaceSnapshot>>(new Map());
  const sessionIdRef = useRef<string | null>(null);
  const hasWordlistRef = useRef<boolean>(false);
  const isLiveLockedRef = useRef<boolean>(true);
  const viewRevRef = useRef<number>(0);
  const inFlightRefreshRef = useRef<boolean>(false);
  const pendingRefreshRef = useRef<boolean>(false);

  const [connected, setConnected] = useState(false);
  const [capabilities, setCapabilities] = useState<McpUiHostCapabilities | undefined>(
    undefined,
  );
  const [loaded, setLoaded] = useState(false);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [datasetId, setDatasetId] = useState<string | null>(null);
  const [finalized, setFinalized] = useState(false);
  const [snapshot, setSnapshot] = useState<WorkspaceSnapshot | null>(null);
  const [latestRev, setLatestRev] = useState(0);
  const [viewRev, setViewRev] = useState(0);
  const [isLiveLocked, setIsLiveLocked] = useState(true);
  const [availableRevs, setAvailableRevs] = useState<number[]>([0]);
  const [revisions, setRevisions] = useState<RevisionMetaDTO[]>([]);
  const [nodeRollups, setNodeRollups] = useState<Record<string, NodeBoardRollup>>({});
  const [formsById, setFormsById] = useState<Record<string, InputForm>>({});
  const [taxaById, setTaxaById] = useState<Record<string, TaxonSpec>>({});
  const [paradigms, setParadigms] = useState<LexemeParadigm[]>([]);
  const [includeParadigms, setIncludeParadigms] = useState(false);

  const [activeTab, setActiveTab] = useState<WorkbenchTab>("tree");
  const [selectedEntity, setSelectedEntity] = useState<SelectedEntity | null>(null);
  const [activeDiff, setActiveDiff] = useState<RevisionDiffResponse | null>(null);
  const [diffLoading, setDiffLoading] = useState(false);
  const [loadingMessage, setLoadingMessage] = useState<string | null>(
    "Connecting to Cognate Workspace…",
  );
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [attachedPill, setAttachedPill] = useState<FormattedModelContext | null>(null);
  const [pendingSteerText, setPendingSteerText] = useState<string | null>(null);
  const [preferences, setPreferences] = useState<Partial<TreeWorkbenchPreferences>>({
    ruleDisplayMode: "ticks",
    contactDisplayMode: "markers",
    skipFocusOnlyRevs: true,
    publicationLightExport: true,
  });

  const canCallServerTools = Boolean(capabilities?.serverTools);
  const canUpdateModelContext = Boolean(capabilities?.updateModelContext);
  const canSendMessage = Boolean(capabilities?.message);

  useEffect(() => {
    isLiveLockedRef.current = isLiveLocked;
  }, [isLiveLocked]);

  useEffect(() => {
    viewRevRef.current = viewRev;
  }, [viewRev]);

  const hydrateSnapshot = useCallback(
    async (opts?: { rev?: number | null; forceWordlist?: boolean; quiet?: boolean }) => {
      const app = appRef.current;
      if (!app || !app.getHostCapabilities()?.serverTools) return;

      // Coalesce concurrent refreshes so we never exceed Antigravity's 4-in-flight cap.
      if (inFlightRefreshRef.current && opts?.rev == null) {
        pendingRefreshRef.current = true;
        return;
      }

      const targetRev = opts?.rev;
      const cacheKey =
        targetRev != null && sessionIdRef.current
          ? `${sessionIdRef.current}:${targetRev}`
          : null;
      if (cacheKey && !opts?.forceWordlist) {
        const cached = snapshotCacheRef.current.get(cacheKey);
        if (cached) {
          setSnapshot(cached);
          setViewRev(cached.rev);
          setLoadingMessage(null);
          return;
        }
      }

      inFlightRefreshRef.current = true;
      if (!opts?.quiet) {
        setLoadingMessage(
          targetRev != null
            ? `Loading revision rev=${targetRev}…`
            : "Syncing FamilyWorkspace snapshot…",
        );
      }

      try {
        const wantWordlist = Boolean(opts?.forceWordlist || !hasWordlistRef.current);
        const args: Record<string, unknown> = { include_wordlist: wantWordlist };
        if (targetRev != null) {
          args.rev = targetRev;
        }

        const res = await app.callServerTool({
          name: "get_workspace_snapshot",
          arguments: args,
        });
        const data = extractStructuredPayload<SnapshotToolPayload>(res);
        if (!data) {
          setErrorMessage("Received empty snapshot response from cognate-workspace server.");
          return;
        }
        setErrorMessage(null);

        if (!data.loaded || !data.snapshot) {
          setLoaded(false);
          setSessionId(null);
          sessionIdRef.current = null;
          setDatasetId(null);
          setFinalized(false);
          setSnapshot(null);
          hasWordlistRef.current = false;
          snapshotCacheRef.current.clear();
          return;
        }

        const sessionChanged =
          data.session_id !== null && data.session_id !== sessionIdRef.current;
        if (sessionChanged) {
          snapshotCacheRef.current.clear();
          sessionIdRef.current = data.session_id;
          hasWordlistRef.current = false;
          setSelectedEntity(null);
          setActiveDiff(null);
        }

        if (data.session_id) {
          snapshotCacheRef.current.set(
            `${data.session_id}:${data.snapshot.rev}`,
            data.snapshot,
          );
        }

        setLoaded(true);
        setSessionId(data.session_id);
        setDatasetId(data.dataset_id);
        setFinalized(Boolean(data.finalized));
        setSnapshot(data.snapshot);
        setLatestRev(data.latest_rev);
        setViewRev(data.snapshot.rev);
        if (data.available_revs) {
          setAvailableRevs(data.available_revs);
        } else {
          setAvailableRevs(
            Array.from({ length: data.latest_rev + 1 }, (_, idx) => idx),
          );
        }
        if (data.revisions) {
          setRevisions(data.revisions);
        }
        if (data.node_rollups) {
          setNodeRollups(data.node_rollups);
        }

        if (data.wordlist_input) {
          const nextForms: Record<string, InputForm> = {};
          for (const f of data.wordlist_input.forms ?? []) {
            nextForms[f.form_id] = f;
          }
          const nextTaxa: Record<string, TaxonSpec> = {};
          for (const t of data.wordlist_input.taxa ?? []) {
            nextTaxa[t.taxon_id] = t;
          }
          setFormsById(nextForms);
          setTaxaById(nextTaxa);
          setParadigms(data.wordlist_input.paradigms ?? []);
          setIncludeParadigms(Boolean(data.wordlist_input.include_paradigms));
          hasWordlistRef.current = true;
        } else if (sessionChanged) {
          // Session switched without wordlist payload -> fetch wordlist once cleanly.
          pendingRefreshRef.current = true;
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setErrorMessage(`Snapshot fetch failed: ${msg}`);
      } finally {
        inFlightRefreshRef.current = false;
        setLoadingMessage(null);
        if (pendingRefreshRef.current) {
          pendingRefreshRef.current = false;
          void hydrateSnapshot({
            rev: isLiveLockedRef.current ? undefined : viewRevRef.current,
            forceWordlist: !hasWordlistRef.current,
            quiet: true,
          });
        }
      }
    },
    [],
  );

  // Connect to Antigravity host; register all handlers BEFORE app.connect() per spec.
  useEffect(() => {
    const app = new App(
      { name: "cognate-workspace-tree", version: "0.1.0" },
      {},
    );
    appRef.current = app;

    app.ontoolinput = () => {
      setLoadingMessage("Applying workspace tool update…");
    };

    app.ontoolcancelled = () => {
      setLoadingMessage(null);
    };

    app.ontoolresult = (result) => {
      const compact = extractStructuredPayload<CompactToolResultPayload>(result);
      if (compact && compact.loaded === false) {
        setLoaded(false);
        setSnapshot(null);
        setLoadingMessage(null);
        return;
      }
      const sessionSwitched =
        Boolean(compact?.session_id) && compact?.session_id !== sessionIdRef.current;
      if (sessionSwitched) {
        hasWordlistRef.current = false;
        setIsLiveLocked(true);
        isLiveLockedRef.current = true;
      }
      const targetRev = isLiveLockedRef.current ? undefined : viewRevRef.current;
      void hydrateSnapshot({
        rev: targetRev,
        forceWordlist: sessionSwitched || !hasWordlistRef.current,
        quiet: false,
      });
    };

    app.onhostcontextchanged = (ctx) => {
      applyHostContextToDocument(ctx);
    };

    let active = true;
    void app
      .connect()
      .then(() => {
        if (!active) return;
        setConnected(true);
        const hostCaps = app.getHostCapabilities();
        setCapabilities(hostCaps);
        applyHostContextToDocument(app.getHostContext());
        if (hostCaps?.serverTools) {
          void hydrateSnapshot({ forceWordlist: true, quiet: false });
        } else {
          setLoadingMessage(null);
        }
      })
      .catch((err) => {
        if (!active) return;
        setLoadingMessage(null);
        setErrorMessage(
          `Unable to connect to MCP App host: ${err instanceof Error ? err.message : String(err)}`,
        );
      });

    return () => {
      active = false;
      appRef.current = null;
    };
  }, [hydrateSnapshot]);

  const attachContextPill = useCallback(async (ctx: FormattedModelContext | null) => {
    const app = appRef.current;
    if (!app || !app.getHostCapabilities()?.updateModelContext) {
      setAttachedPill(null);
      return;
    }
    try {
      if (ctx === null) {
        await app.updateModelContext({ content: [] });
        setAttachedPill(null);
        return;
      }
      await app.updateModelContext({
        content: [
          {
            type: "text",
            text: ctx.text,
            // Antigravity human-readable context pill extension
            _meta: {
              "com.google.antigravity/ui": {
                label: ctx.label,
                description: ctx.description,
              },
            },
          } as unknown as { type: "text"; text: string },
        ],
      });
      setAttachedPill(ctx);
    } catch (err) {
      // Non-fatal if surface does not allow context pills
      setErrorMessage(
        `Could not attach chat context: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }, []);

  const handleSelectEntity = useCallback(
    (entity: SelectedEntity | null) => {
      setSelectedEntity(entity);
      if (!entity || !snapshot) {
        if (attachedPill) {
          void attachContextPill(null);
        }
        return;
      }
      if (canUpdateModelContext) {
        const formatted = formatEntityModelContext(entity, snapshot, {
          datasetId,
          nodeRollups,
          formsById,
          taxaById,
        });
        void attachContextPill(formatted);
      }
    },
    [
      snapshot,
      datasetId,
      nodeRollups,
      formsById,
      taxaById,
      canUpdateModelContext,
      attachedPill,
      attachContextPill,
    ],
  );

  const handleScrubRev = useCallback(
    (target: number | "live") => {
      if (target === "live") {
        setIsLiveLocked(true);
        isLiveLockedRef.current = true;
        void hydrateSnapshot({ rev: undefined, quiet: false });
        return;
      }
      const clamped = Math.max(0, Math.min(target, latestRev));
      const lockLive = clamped === latestRev;
      setIsLiveLocked(lockLive);
      isLiveLockedRef.current = lockLive;
      setViewRev(clamped);
      viewRevRef.current = clamped;
      void hydrateSnapshot({ rev: clamped, quiet: false });
    },
    [latestRev, hydrateSnapshot],
  );

  const handleRequestDiff = useCallback(async (fromRev: number, toRev: number) => {
    const app = appRef.current;
    if (!app || !app.getHostCapabilities()?.serverTools) return;
    setDiffLoading(true);
    try {
      const res = await app.callServerTool({
        name: "get_workspace_diff",
        arguments: { from_rev: fromRev, to_rev: toRev },
      });
      const parsed = extractStructuredPayload<RevisionDiffResponse>(res);
      if (parsed) {
        setActiveDiff(parsed);
      }
    } catch (err) {
      setErrorMessage(
        `Diff request failed: ${err instanceof Error ? err.message : String(err)}`,
      );
    } finally {
      setDiffLoading(false);
    }
  }, []);

  const handleFocusAgent = useCallback(
    (nodeIds: string[]) => {
      if (!snapshot || nodeIds.length === 0) return;
      if (canUpdateModelContext) {
        const ctx = formatFocusModelContext(nodeIds, snapshot.rev, datasetId);
        void attachContextPill(ctx);
      }
      if (canSendMessage) {
        setPendingSteerText(
          `Focus the WorkingBoard on ${nodeIds.join(", ")} using set_board_focus and summarize their evidence.`,
        );
      }
    },
    [snapshot, datasetId, canUpdateModelContext, canSendMessage, attachContextPill],
  );

  const handleInsertSteer = useCallback(
    (text: string) => {
      const trimmed = text.trim();
      if (!trimmed) return;
      if (canUpdateModelContext && snapshot) {
        const ctx = formatSteerModelContext(trimmed, snapshot.rev, datasetId);
        void attachContextPill(ctx);
      }
      if (canSendMessage) {
        setPendingSteerText(trimmed);
      }
    },
    [snapshot, datasetId, canUpdateModelContext, canSendMessage, attachContextPill],
  );

  const handleSendPendingSteer = useCallback(async () => {
    const app = appRef.current;
    const text = pendingSteerText?.trim();
    if (!app || !text || !app.getHostCapabilities()?.message) return;
    try {
      await app.sendMessage({
        role: "user",
        content: [{ type: "text", text }],
      });
      setPendingSteerText(null);
    } catch (err) {
      setErrorMessage(
        `Failed to send message: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }, [pendingSteerText]);

  const handlePreferencesChange = useCallback(
    (patch: Partial<TreeWorkbenchPreferences>) => {
      setPreferences((prev) => ({ ...prev, ...patch }));
    },
    [],
  );

  const headerStatusText = useMemo(() => {
    if (!connected) return "Connecting…";
    if (!loaded || !datasetId) return "Idle · No dataset loaded";
    return `${datasetId} · rev ${viewRev}/${latestRev}${finalized ? " · Finalized" : ""}`;
  }, [connected, loaded, datasetId, viewRev, latestRev, finalized]);

  return (
    <div
      className="flex h-screen w-full flex-col overflow-hidden"
      style={{ background: "var(--bg)", color: "var(--fg)" }}
    >
      {/* Compact MCP App Top Status Strip */}
      <header
        className="flex shrink-0 items-center justify-between gap-2 border-b px-2.5 py-1.5"
        style={{
          background: "var(--surface)",
          borderColor: "var(--border)",
        }}
      >
        <div className="flex min-w-0 items-center gap-2">
          <GitBranch
            size={14}
            className="shrink-0"
            style={{ color: "var(--accent-focus)" }}
          />
          <span className="truncate text-xs font-medium">{headerStatusText}</span>
          {finalized && (
            <span
              className="inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium"
              style={{
                background: "var(--accent-focus-soft)",
                color: "var(--accent-focus)",
              }}
            >
              <CheckCircle2 size={11} />
              Finalized
            </span>
          )}
          {loadingMessage && (
            <span
              className="inline-flex shrink-0 items-center gap-1 text-[11px]"
              style={{ color: "var(--fg-muted)" }}
            >
              <Loader2 size={11} className="animate-spin" />
              <span className="hidden sm:inline">{loadingMessage}</span>
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          {attachedPill && canUpdateModelContext && (
            <span
              className="inline-flex max-w-[200px] items-center gap-1 rounded-full border px-2 py-0.5 text-[11px]"
              style={{
                background: "var(--accent-human-soft)",
                borderColor: "var(--accent-human)",
                color: "var(--accent-human)",
              }}
              title={attachedPill.description}
            >
              <MessageSquarePlus size={11} className="shrink-0" />
              <span className="truncate">{attachedPill.label}</span>
              <button
                type="button"
                onClick={() => void attachContextPill(null)}
                aria-label="Clear attached chat context"
                className="ml-0.5 rounded hover:opacity-75"
              >
                <X size={11} />
              </button>
            </span>
          )}

          {canCallServerTools && (
            <button
              type="button"
              onClick={() =>
                void hydrateSnapshot({
                  rev: isLiveLocked ? undefined : viewRev,
                  forceWordlist: !hasWordlistRef.current,
                  quiet: false,
                })
              }
              className="inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[11px] transition-colors hover:opacity-85"
              style={{
                background: "var(--surface-subtle)",
                borderColor: "var(--border)",
                color: "var(--fg)",
              }}
              title="Refresh snapshot from cognate-workspace MCP server"
            >
              <RefreshCw size={11} />
              <span>Sync</span>
            </button>
          )}
        </div>
      </header>

      {/* Optional inline steering bar when inspector triggers Steer / Focus */}
      {pendingSteerText && canSendMessage && (
        <div
          className="flex shrink-0 items-center gap-2 border-b px-2.5 py-1.5 text-xs"
          style={{
            background: "var(--accent-human-soft)",
            borderColor: "var(--border)",
          }}
        >
          <input
            type="text"
            value={pendingSteerText}
            onChange={(e) => setPendingSteerText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.nativeEvent.isComposing) {
                e.preventDefault();
                void handleSendPendingSteer();
              }
            }}
            className="min-w-0 flex-1 rounded border px-2 py-1 text-xs"
            style={{
              background: "var(--surface)",
              borderColor: "var(--border-strong)",
              color: "var(--fg)",
            }}
            aria-label="Message to send to comparative-reconstructor agent"
          />
          <button
            type="button"
            onClick={() => void handleSendPendingSteer()}
            className="inline-flex shrink-0 items-center gap-1 rounded px-2 py-1 text-xs font-medium"
            style={{
              background: "var(--accent-human)",
              color: "#ffffff",
            }}
          >
            <Send size={11} />
            <span>Send</span>
          </button>
          <button
            type="button"
            onClick={() => setPendingSteerText(null)}
            aria-label="Dismiss steering prompt"
            className="rounded p-1 hover:opacity-75"
          >
            <X size={12} />
          </button>
        </div>
      )}

      {errorMessage && (
        <div
          className="flex shrink-0 items-center justify-between gap-2 border-b px-2.5 py-1.5 text-xs"
          style={{
            background: "var(--error-soft)",
            borderColor: "var(--error)",
            color: "var(--error)",
          }}
        >
          <span className="truncate">{errorMessage}</span>
          <button
            type="button"
            onClick={() => setErrorMessage(null)}
            aria-label="Dismiss error"
          >
            <X size={12} />
          </button>
        </div>
      )}

      {/* Main Content: Empty State or Full Portable <TreeWorkbench /> */}
      <main className="min-h-0 flex-1 overflow-hidden">
        {!loaded || !snapshot ? (
          <div className="flex h-full items-center justify-center p-6">
            <div
              className="max-w-md rounded-lg border p-5"
              style={{
                background: "var(--surface)",
                borderColor: "var(--border)",
              }}
            >
              <div className="mb-2 flex items-center gap-2">
                <GitBranch size={16} style={{ color: "var(--accent-focus)" }} />
                <h1 className="text-sm font-semibold">
                  Phylogeny Tree Workbench
                </h1>
              </div>
              <p
                className="mb-3 text-xs leading-relaxed"
                style={{ color: "var(--fg-muted)" }}
              >
                No <code className="ipa-dsl">FamilyWorkspace</code> dataset is
                loaded in this session yet. Ask the{" "}
                <strong>comparative-reconstructor</strong> agent to call{" "}
                <code className="ipa-dsl">load_wordlist_workspace</code> with a
                CLDF directory, SynthPhylo{" "}
                <code className="ipa-dsl">solver_input/</code> bundle, or{" "}
                <code className="ipa-dsl">WordlistInput</code> JSON path.
              </p>
              <p
                className="text-[11px] leading-relaxed"
                style={{ color: "var(--fg-subtle)" }}
              >
                Every clade proposal, sound-change rule edit, proto-lexicon
                commit, and borrowing annotation updates this side pane live in
                place. Click any node, branch, rule, or borrowing to attach
                context to your next chat message.
              </p>
              {canSendMessage && (
                <button
                  type="button"
                  onClick={() =>
                    void appRef.current?.sendMessage({
                      role: "user",
                      content: [
                        {
                          type: "text",
                          text: "Load examples/reconstruction_input.json via load_wordlist_workspace and show me the initial WorkingBoard.",
                        },
                      ],
                    })
                  }
                  className="mt-4 inline-flex items-center gap-1.5 rounded border px-3 py-1.5 text-xs font-medium"
                  style={{
                    background: "var(--surface-subtle)",
                    borderColor: "var(--border-strong)",
                    color: "var(--fg)",
                  }}
                >
                  <Send size={12} />
                  <span>Load example dataset in chat</span>
                </button>
              )}
            </div>
          </div>
        ) : (
          <TreeWorkbench
            snapshot={snapshot}
            latestRev={latestRev}
            viewRev={viewRev}
            hydratedSnapshotRev={snapshot.rev}
            liveBoardRev={latestRev}
            isLiveLocked={isLiveLocked}
            availableRevs={availableRevs}
            revisions={revisions}
            nodeRollups={nodeRollups}
            formsById={formsById}
            taxaById={taxaById}
            paradigms={paradigms}
            includeParadigms={includeParadigms}
            activeTab={activeTab}
            selectedEntity={selectedEntity}
            activeDiff={activeDiff}
            diffLoading={diffLoading}
            layoutMode="embedded"
            canControlAgent={canUpdateModelContext || canSendMessage}
            preferences={preferences}
            loadingMessage={loadingMessage}
            onTabChange={setActiveTab}
            onSelect={handleSelectEntity}
            onScrubRev={handleScrubRev}
            onRequestDiff={(from, to) => void handleRequestDiff(from, to)}
            onCloseDiff={() => setActiveDiff(null)}
            onFocusAgent={handleFocusAgent}
            onInsertSteer={handleInsertSteer}
            onPreferencesChange={handlePreferencesChange}
          />
        )}
      </main>
    </div>
  );
}
