import React, { useEffect, useMemo, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  GitCompare,
  Pause,
  Play,
  Radio,
} from "lucide-react";
import type { RevisionMetaDTO, RunStatus } from "@/types/api";

export interface RevisionScrubberProps {
  viewRev: number;
  latestRev: number;
  hydratedSnapshotRev?: number | null;
  liveBoardRev?: number | null;
  isLiveLocked: boolean;
  runStatus?: RunStatus;
  availableRevs?: number[];
  revisions?: RevisionMetaDTO[];
  skipFocusOnlyRevs: boolean;
  onToggleSkipFocus: (next: boolean) => void;
  onScrubRev: (rev: number | "live") => void;
  onOpenDiff: (fromRev: number, toRev: number) => void;
}

/**
 * Lossless rev 0..R revision scrubber with milestone ticks, Skip focus-only filter,
 * Play/Pause replay, Live Lock, and rev A vs rev B Diff trigger (§5.2).
 * Pure component — zero fetch/storage/EventSource.
 */
export function RevisionScrubber({
  viewRev,
  latestRev,
  hydratedSnapshotRev,
  liveBoardRev,
  isLiveLocked,
  runStatus,
  availableRevs,
  revisions = [],
  skipFocusOnlyRevs,
  onToggleSkipFocus,
  onScrubRev,
  onOpenDiff,
}: RevisionScrubberProps) {
  const isActiveRun =
    runStatus === "live" || runStatus === "waiting" || runStatus === "paused";
  const [playing, setPlaying] = useState(false);

  const metaByRev = useMemo(() => {
    const map = new Map<number, RevisionMetaDTO>();
    for (const r of revisions) map.set(r.rev, r);
    return map;
  }, [revisions]);

  const orderedRevs = useMemo(() => {
    if (availableRevs && availableRevs.length > 0) {
      return [...new Set(availableRevs)].sort((a, b) => a - b);
    }
    const maxR = Math.max(0, latestRev);
    return Array.from({ length: maxR + 1 }, (_, i) => i);
  }, [availableRevs, latestRev]);

  const steppableRevs = useMemo(() => {
    if (!skipFocusOnlyRevs) return orderedRevs;
    const filtered = orderedRevs.filter((r) => {
      if (r === 0 || r === latestRev) return true;
      const meta = metaByRev.get(r);
      return !meta?.is_focus_only;
    });
    return filtered.length > 0 ? filtered : orderedRevs;
  }, [orderedRevs, skipFocusOnlyRevs, latestRev, metaByRev]);

  const currentStepIdx = useMemo(() => {
    const exact = steppableRevs.indexOf(viewRev);
    if (exact >= 0) return exact;
    let best = 0;
    for (let i = 0; i < steppableRevs.length; i++) {
      if (steppableRevs[i] <= viewRev) best = i;
    }
    return best;
  }, [steppableRevs, viewRev]);

  // Playback timer
  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      if (currentStepIdx >= steppableRevs.length - 1) {
        setPlaying(false);
        return;
      }
      onScrubRev(steppableRevs[currentStepIdx + 1]);
    }, 650);
    return () => window.clearInterval(id);
  }, [playing, currentStepIdx, steppableRevs, onScrubRev]);

  const stepFirst = () => {
    setPlaying(false);
    if (steppableRevs.length > 0) onScrubRev(steppableRevs[0]);
  };
  const stepPrev = () => {
    setPlaying(false);
    if (currentStepIdx > 0) onScrubRev(steppableRevs[currentStepIdx - 1]);
  };
  const stepNext = () => {
    setPlaying(false);
    if (currentStepIdx < steppableRevs.length - 1) {
      onScrubRev(steppableRevs[currentStepIdx + 1]);
    }
  };
  const stepLast = () => {
    setPlaying(false);
    onScrubRev("live");
  };

  const currentMeta = metaByRev.get(viewRev);
  const isTimeTravel = !isLiveLocked && viewRev < latestRev;
  const externalLag =
    typeof liveBoardRev === "number" &&
    typeof hydratedSnapshotRev === "number" &&
    liveBoardRev > hydratedSnapshotRev;

  return (
    <div className="border-t border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 text-xs">
      {/* Time-Travel banner (§2.5) */}
      {isTimeTravel && (
        <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 rounded border border-[var(--accent-attention)]/40 bg-[var(--accent-attention-soft)] px-2.5 py-1 text-[11px]">
          <span className="text-[var(--fg)]">
            Viewing <strong className="tabular-nums">rev {viewRev}</strong> of{" "}
            <span className="tabular-nums">{latestRev}</span>
            {currentMeta?.trigger_tool ? (
              <span className="ml-1.5 ipa-dsl text-[var(--fg-muted)]">
                · {currentMeta.trigger_tool}
              </span>
            ) : null}
          </span>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => onOpenDiff(viewRev, latestRev)}
              className="rounded border border-[var(--border-strong)] bg-[var(--surface)] px-2 py-0.5 text-[11px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
            >
              {isActiveRun ? "Compare with Live" : "Compare with Latest"}
            </button>
            <button
              type="button"
              onClick={() => onScrubRev("live")}
              className="inline-flex items-center gap-1 rounded bg-[var(--accent-focus)] px-2 py-0.5 text-[11px] font-medium text-white"
            >
              {isActiveRun ? "Return to Live" : "Return to Latest"}
            </button>
          </div>
        </div>
      )}

      <div className="flex flex-wrap items-center gap-2">
        {/* Stepper buttons */}
        <div className="flex items-center gap-0.5">
          <button
            type="button"
            onClick={stepFirst}
            disabled={currentStepIdx <= 0}
            title="First revision (rev 0)"
            aria-label="First revision"
            className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)] disabled:opacity-35"
          >
            <ChevronsLeft className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={stepPrev}
            disabled={currentStepIdx <= 0}
            title="Previous revision (←)"
            aria-label="Previous revision"
            className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)] disabled:opacity-35"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setPlaying((p) => !p)}
            disabled={steppableRevs.length <= 1}
            title={playing ? "Pause replay" : "Play revision replay"}
            aria-label={playing ? "Pause replay" : "Play revision replay"}
            className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)] disabled:opacity-35"
          >
            {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
          </button>
          <button
            type="button"
            onClick={stepNext}
            disabled={currentStepIdx >= steppableRevs.length - 1}
            title="Next revision (→)"
            aria-label="Next revision"
            className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)] disabled:opacity-35"
          >
            <ChevronRight className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={stepLast}
            disabled={isLiveLocked && viewRev >= latestRev}
            title="Jump to latest live revision"
            aria-label="Jump to latest"
            className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)] disabled:opacity-35"
          >
            <ChevronsRight className="h-3.5 w-3.5" />
          </button>
        </div>

        {/* Range slider with milestone ticks */}
        <div className="relative flex min-w-[120px] flex-1 items-center">
          <input
            type="range"
            aria-label="Revision scrubber"
            min={0}
            max={Math.max(0, steppableRevs.length - 1)}
            value={currentStepIdx}
            onChange={(e) => {
              setPlaying(false);
              const idx = Number(e.target.value);
              const rev = steppableRevs[idx];
              if (rev !== undefined) {
                onScrubRev(rev === latestRev && isLiveLocked ? "live" : rev);
              }
            }}
            className="w-full cursor-pointer accent-[var(--accent-focus)]"
          />
        </div>

        {/* Rev counter */}
        <span className="tabular-nums text-[11px] font-medium text-[var(--fg)]">
          rev {viewRev}/{latestRev}
        </span>

        {externalLag && (
          <span
            className="rounded bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[10px] tabular-nums text-[var(--fg-muted)]"
            title="External run has uncommitted board deltas ahead of last checkpoint flush"
          >
            hydrated {hydratedSnapshotRev} · board {liveBoardRev}
          </span>
        )}

        {/* Diff button */}
        <button
          type="button"
          onClick={() => {
            const fromR = viewRev > 0 ? Math.max(0, viewRev - 1) : 0;
            const toR = viewRev > 0 ? viewRev : latestRev;
            onOpenDiff(fromR, toR);
          }}
          disabled={latestRev <= 0}
          className="inline-flex items-center gap-1 rounded border border-[var(--border-strong)] bg-[var(--surface)] px-2 py-0.5 text-[11px] text-[var(--fg)] hover:bg-[var(--surface-subtle)] disabled:opacity-40"
        >
          <GitCompare className="h-3 w-3" />
          <span>Diff…</span>
        </button>

        {/* Skip focus-only revs checkbox (default checked §5.2) */}
        <label className="inline-flex cursor-pointer items-center gap-1 text-[11px] text-[var(--fg-muted)] select-none">
          <input
            type="checkbox"
            checked={skipFocusOnlyRevs}
            onChange={(e) => onToggleSkipFocus(e.target.checked)}
            className="h-3 w-3 accent-[var(--accent-focus)]"
          />
          <span>Skip focus</span>
        </label>

        {/* Live Lock / Latest pill (LIVE with dot ONLY on active live/waiting/paused runs) */}
        <button
          type="button"
          onClick={() => onScrubRev("live")}
          className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[10.5px] font-medium ${
            isActiveRun && isLiveLocked
              ? "border border-[var(--accent-focus)]/40 bg-[var(--accent-focus-soft)] text-[var(--accent-focus)]"
              : isLiveLocked
                ? "border border-[var(--border)] bg-[var(--surface-subtle)] text-[var(--fg-muted)]"
                : "border border-[var(--border-strong)] bg-[var(--surface-subtle)] text-[var(--fg-muted)] hover:text-[var(--fg)]"
          }`}
        >
          {isActiveRun ? (
            <>
              {isLiveLocked ? (
                <span
                  className="h-1.5 w-1.5 rounded-full bg-[var(--accent-focus)]"
                  aria-hidden="true"
                />
              ) : (
                <Radio className="h-3 w-3" aria-hidden="true" />
              )}
              <span>{isLiveLocked ? "LIVE" : "Go Live"}</span>
            </>
          ) : (
            <span>{isLiveLocked ? "Latest" : "Jump to Latest"}</span>
          )}
        </button>
      </div>
    </div>
  );
}
