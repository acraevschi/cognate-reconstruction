import React, { useMemo, useState } from "react";
import { Moon, Sun } from "lucide-react";
import { IpaText } from "@/components/common/IpaText";
import { MetricPopover } from "@/components/shell";
import {
  AskLinguistCard,
  CompactionDividerCard,
  ElapsedTimerRow,
  ExplorationEpisodeCard,
  FinalizeAuditCard,
  HumanSteeringBubble,
  ProseBlock,
  RevertWorkspaceCard,
  ThinkingAccordion,
  ToolCallCard,
} from "@/components/stream";
import { TreeWorkbench } from "@/components/tree";
import {
  buildAll40ToolFixtureItems,
  buildFixture28LeafSnapshot,
  FIXTURE_ASK_LINGUIST,
  FIXTURE_DIFF_0_14,
  FIXTURE_FORMS,
  FIXTURE_HIERARCHICAL,
  FIXTURE_PARADIGMS,
  FIXTURE_REVISIONS,
  FIXTURE_ROLLUPS,
  FIXTURE_SNAPSHOT_REV0,
  FIXTURE_SNAPSHOT_REV14,
  FIXTURE_STREAM_GALLERY_ITEMS,
  FIXTURE_TAXA,
  FIXTURE_USAGE,
} from "@/lib/fixtures";
import {
  applyThemePreference,
  readStoredTheme,
  type ThemePreference,
} from "@/lib/theme";
import type { HierarchicalStage } from "@/types/api";
import type { SelectedEntity, WorkbenchTab } from "@/types/workbench";

/**
 * Internal Fixture Gallery (`/dev/fixtures`) replacing Storybook in v1 (§7.6, §9.1).
 *
 * Exercises:
 * 1. Scholarly Gentium Plus IPA + Chao tones + morpheme chips + Warm Archival Paper / Carbon themes
 * 2. All 3 thinking states (visible, opaque, none) + guarded prose linking + ElapsedTimerRow
 * 3. Cross-turn Exploration Episode + ALL 40 declarative tool templates + 6 detail primitives
 * 4. Special lifecycle cards (ask_linguist, compaction divider, monotonic revert rev 19->20, finalize audit)
 * 5. Interactive TreeWorkbench with rev 0 polytomy -> rev 14 morphing, Focus Lens, ALL 6 borrowing edge cases,
 *    rev 0 vs rev 14 diff, and 4-view Hierarchical 28-leaf auto-collapse
 */
export function FixturesGalleryRoute() {
  const [theme, setTheme] = useState<ThemePreference>(() => readStoredTheme());
  const [viewRev, setViewRev] = useState<number>(14);
  const [activeTab, setActiveTab] = useState<WorkbenchTab>("tree");
  const [selectedEntity, setSelectedEntity] = useState<SelectedEntity | null>({
    kind: "node",
    nodeId: "Root",
  });
  const [activeStage, setActiveStage] = useState<HierarchicalStage>("single");
  const [activeSub, setActiveSub] = useState<string | null>(null);
  const [showDiff, setShowDiff] = useState(false);
  const [askResolved, setAskResolved] = useState<{
    human_reply: string;
    selected_option_index: number | null;
    rev: number;
  } | null>(null);

  const all40Tools = useMemo(() => buildAll40ToolFixtureItems(), []);
  const stitched28Snapshot = useMemo(() => buildFixture28LeafSnapshot(), []);
  const timerStart = useMemo(() => new Date(Date.now() - 14_200).toISOString(), []);

  const activeSnapshot =
    activeStage === "stitched"
      ? stitched28Snapshot
      : viewRev === 0
        ? FIXTURE_SNAPSHOT_REV0
        : FIXTURE_SNAPSHOT_REV14;

  const toggleTheme = () => {
    const next: ThemePreference = theme === "dark" ? "light" : "dark";
    setTheme(next);
    applyThemePreference(next, true);
  };

  return (
    <div className="min-h-full bg-[var(--bg)] text-[var(--fg)]">
      <header className="sticky top-0 z-20 flex h-[44px] items-center justify-between border-b border-[var(--border)] bg-[var(--surface)] px-4 text-xs">
        <div className="flex items-center gap-3">
          <h1 className="font-semibold">Cognate Workbench — /dev/fixtures Gallery</h1>
          <span className="rounded bg-[var(--surface-subtle)] px-2 py-0.5 text-[11px] text-[var(--fg-muted)]">
            40 Tools · 3 Thinking States · 6 Borrowing Edge Cases · 4-View Hierarchical
          </span>
        </div>
        <div className="flex items-center gap-2">
          <MetricPopover
            usage={FIXTURE_USAGE}
            modelId="anthropic/claude-sonnet-4-5"
            turnCount={14}
            toolCallCount={40}
          />
          <button
            type="button"
            onClick={toggleTheme}
            className="inline-flex items-center gap-1.5 rounded border border-[var(--border-strong)] px-2.5 py-1 text-[11px]"
          >
            {theme === "dark" ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
            <span>{theme === "dark" ? "Warm Archival Paper" : "Warm Carbon Dark"}</span>
          </button>
        </div>
      </header>

      <div className="mx-auto max-w-[1440px] space-y-6 p-5">
        {/* Section 1: Interactive TreeWorkbench + Borrowing Edge Cases + Hierarchical */}
        <section className="rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] px-4 py-2 text-xs">
            <span className="font-semibold">
              1. Interactive TreeWorkbench (rev 0 polytomy ↔ rev 14 · All 6 Borrowing Chronology Edge Cases · 28-Leaf Stitched)
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setActiveStage("single");
                  setViewRev(0);
                }}
                className="rounded border border-[var(--border)] px-2 py-0.5 text-[11px] hover:bg-[var(--surface-subtle)]"
              >
                rev 0 Polytomy
              </button>
              <button
                type="button"
                onClick={() => {
                  setActiveStage("single");
                  setViewRev(14);
                }}
                className="rounded border border-[var(--border)] px-2 py-0.5 text-[11px] hover:bg-[var(--surface-subtle)]"
              >
                rev 14 Full Clades
              </button>
              <button
                type="button"
                onClick={() => setActiveStage("stitched")}
                className="rounded border border-[var(--border)] px-2 py-0.5 text-[11px] hover:bg-[var(--surface-subtle)]"
              >
                28-Leaf Stitched (Auto-Collapse)
              </button>
            </div>
          </div>
          <div className="h-[620px]">
            <TreeWorkbench
              snapshot={activeSnapshot}
              latestRev={14}
              viewRev={viewRev}
              isLiveLocked={viewRev === 14}
              availableRevs={[0, 1, 6, 14]}
              revisions={FIXTURE_REVISIONS}
              nodeRollups={FIXTURE_ROLLUPS}
              formsById={FIXTURE_FORMS}
              taxaById={FIXTURE_TAXA}
              paradigms={FIXTURE_PARADIGMS}
              includeParadigms={true}
              substanceAudit={{ passed: true, tier1_defects: 0, tier2_warnings: 1 }}
              hierarchical={FIXTURE_HIERARCHICAL}
              activeStage={activeStage}
              activeSubsessionId={activeSub}
              activeTab={activeTab}
              selectedEntity={selectedEntity}
              activeDiff={showDiff ? FIXTURE_DIFF_0_14 : null}
              layoutMode="inline"
              canControlAgent={true}
              onTabChange={setActiveTab}
              onSelect={setSelectedEntity}
              onScrubRev={(r) => setViewRev(r === "live" ? 14 : r)}
              onRequestDiff={() => setShowDiff(true)}
              onCloseDiff={() => setShowDiff(false)}
              onSelectHierarchicalView={(s, sub) => {
                setActiveStage(s);
                setActiveSub(sub ?? null);
              }}
            />
          </div>
        </section>

        {/* Section 2: Scholarly IPA & 3-State Thinking + Lifecycle Cards */}
        <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <div className="space-y-3 rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] p-4">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--fg-muted)]">
              2. Scholarly Gentium Plus IPA, 3-State Thinking &amp; Guarded Prose Linking
            </h2>

            <div className="flex flex-wrap items-center gap-4 rounded border border-[var(--border)] bg-[var(--bg)] p-3">
              <IpaText proto morphemeChips segments={["p", "a", "r", "-", "a⁵⁵"]} />
              <IpaText proto morphemeChips segments={["kʰ", "ə", "l", "-", "a²¹⁴"]} />
              <IpaText proto segments={["t͡s", "n̩", "u̯", "b̤", "a̰", "t̪", "ǵʰ", "h₂"]} />
            </div>

            {FIXTURE_STREAM_GALLERY_ITEMS.slice(0, 3).map((item) => (
              <div key={item.item_id} className="space-y-1.5 rounded border border-[var(--border)] p-2.5">
                <div className="text-[10.5px] font-mono text-[var(--fg-subtle)]">
                  thinking_state=&quot;{item.thinking_state}&quot;
                </div>
                <ThinkingAccordion
                  thinkingState={item.thinking_state}
                  thinkingText={item.thinking_text}
                  thinkingPreview={item.thinking_preview}
                  thinkingTokens={item.thinking_tokens}
                  durationSeconds={item.duration_seconds}
                />
                {item.assistant_text && (
                  <ProseBlock
                    text={item.assistant_text}
                    entityContext={{
                      knownNodeIds: new Set(["Root", "N01", "N02", "N03"]),
                      knownLeafIds: new Set(["L01", "L04", "L05"]),
                      knownRuleIds: new Set(["R1", "R2"]),
                    }}
                  />
                )}
              </div>
            ))}

            <ElapsedTimerRow startedAtUtc={timerStart} modelId="anthropic/claude-sonnet-4-5" />
          </div>

          <div className="space-y-3 rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] p-4">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--fg-muted)]">
              3. Interactive ask_linguist, Compaction, Monotonic Revert &amp; Finalize Audit
            </h2>
            <AskLinguistCard
              prompt={FIXTURE_ASK_LINGUIST}
              resolvedReply={askResolved}
              canAnswer={true}
              onSubmitAnswer={(text, optionIndex) =>
                setAskResolved({ human_reply: text, selected_option_index: optionIndex, rev: 14 })
              }
            />
            <CompactionDividerCard item={FIXTURE_STREAM_GALLERY_ITEMS[3]} onResume={() => {}} />
            <HumanSteeringBubble item={FIXTURE_STREAM_GALLERY_ITEMS[4]} />
            <RevertWorkspaceCard
              item={FIXTURE_STREAM_GALLERY_ITEMS[5]}
              onOpenDiff={() => setShowDiff(true)}
            />
            <FinalizeAuditCard
              item={FIXTURE_STREAM_GALLERY_ITEMS[6]}
              substanceAudit={{ passed: true, tier1_defects: 0, tier2_warnings: 1 }}
              onExportArtifact={() => {}}
              onExportSvg={() => {}}
            />
          </div>
        </section>

        {/* Section 3: Cross-Turn Exploration Episode + All 40 Declarative Tool Templates */}
        <section className="space-y-3 rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] p-4">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--fg-muted)]">
            4. Cross-Turn Exploration Episode &amp; All {all40Tools.length} Declarative Tool Templates
          </h2>
          <ExplorationEpisodeCard items={all40Tools.slice(0, 4)} />
          <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
            {all40Tools.map((item) => (
              <ToolCallCard
                key={item.item_id}
                item={item}
                onViewOnTree={() => {}}
                onOpenDiff={() => setShowDiff(true)}
              />
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
