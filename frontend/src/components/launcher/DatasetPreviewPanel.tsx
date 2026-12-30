import {
  AlertTriangle,
  CheckCircle2,
  GitFork,
  Info,
  Layers,
  ShieldCheck,
  Table2,
  XCircle,
} from "lucide-react";
import { IpaText } from "@/components/common/IpaText";
import type { DatasetInspectResponse } from "@/types/api";

export interface DatasetPreviewPanelProps {
  inspect: DatasetInspectResponse | null;
  loading?: boolean;
  error?: string | null;
  hierarchicalThreshold?: number;
  className?: string;
}

/**
 * Live dry-run validation preview (§6.1.4).
 *
 * Strict Zero-Leakage Badge Rule:
 * Renders "Zero-Leakage Blind Bundle Verified" ONLY when
 * `inspect.is_synthphylo_blind_bundle && inspect.zero_leakage_verified`.
 * Completely hidden for regular user datasets.
 */
export function DatasetPreviewPanel({
  inspect,
  loading = false,
  error = null,
  hierarchicalThreshold = 15,
  className = "",
}: DatasetPreviewPanelProps) {
  if (loading) {
    return (
      <div
        className={`rounded-md border border-[var(--border)] bg-[var(--surface-subtle)]/50 p-3 ${className}`}
        role="status"
        aria-live="polite"
      >
        <div className="mb-2 flex items-center gap-2 text-[12px] text-[var(--fg-muted)]">
          <span
            className="inline-block h-2 w-2 animate-pulse rounded-full bg-[var(--accent-focus)]"
            aria-hidden="true"
          />
          Validating dataset with harness loaders…
        </div>
        <div className="grid grid-cols-4 gap-2">
          {[0, 1, 2, 3].map((i) => (
            <div
              key={i}
              className="h-12 rounded border border-[var(--border)] bg-[var(--surface)] opacity-60"
            />
          ))}
        </div>
        <div className="mt-3 h-24 rounded border border-[var(--border)] bg-[var(--surface)] opacity-50" />
      </div>
    );
  }

  if (error && !inspect) {
    return (
      <div
        className={`rounded-md border border-[var(--error)] bg-[var(--error-soft)] p-3 text-[12.5px] text-[var(--error)] ${className}`}
        role="alert"
      >
        <div className="flex items-start gap-2">
          <XCircle className="mt-0.5 h-4 w-4 shrink-0" strokeWidth={1.6} />
          <div>
            <div className="font-medium">Dataset validation failed</div>
            <p className="mt-0.5 text-[12px] opacity-90">{error}</p>
          </div>
        </div>
      </div>
    );
  }

  if (!inspect) {
    return (
      <div
        className={`flex min-h-[120px] flex-col items-center justify-center rounded-md border border-dashed border-[var(--border-strong)] bg-[var(--surface-subtle)]/35 px-4 py-6 text-center ${className}`}
      >
        <Table2 className="mb-1.5 h-4 w-4 text-[var(--fg-subtle)]" strokeWidth={1.5} />
        <p className="text-[12.5px] text-[var(--fg-muted)]">
          Select a local dataset, upload files, or convert a custom table to inspect forms and validate schema.
        </p>
      </div>
    );
  }

  const showZeroLeakageBadge =
    Boolean(inspect.is_synthphylo_blind_bundle) && Boolean(inspect.zero_leakage_verified);
  const needsTaxonSelection = Boolean(inspect.needs_taxon_selection);

  const previewTaxa = inspect.preview_taxa.slice(0, 4);
  const previewRows = inspect.preview_rows.slice(0, 5);

  const varietyNameById = new Map<string, string>();
  for (const v of inspect.varieties) {
    if (v.name) varietyNameById.set(v.taxon_id, v.name);
  }

  const conceptGlossById = new Map<string, string>();
  for (const c of inspect.top_shared_concepts) {
    if (c.gloss) conceptGlossById.set(c.concept_id, c.gloss);
  }

  const formatPreviewTaxonHeader = (taxonId: string): string => {
    if (inspect.is_synthphylo_blind_bundle) return taxonId;
    const prefix = `${inspect.dataset_id}:`;
    if (taxonId.startsWith(prefix) && taxonId.length > prefix.length) {
      return taxonId.slice(prefix.length);
    }
    return taxonId;
  };

  const formatPreviewConceptLabel = (conceptId: string): string => {
    if (inspect.is_synthphylo_blind_bundle) return conceptId;
    const gloss = conceptGlossById.get(conceptId);
    if (/^\d+$/.test(conceptId) && gloss) {
      return gloss
        .trim()
        .toUpperCase()
        .replace(/[^A-Z0-9]+/g, "_")
        .replace(/^_+|_+$/g, "") || conceptId;
    }
    return conceptId;
  };

  return (
    <div
      className={`space-y-2.5 rounded-md border border-[var(--border)] bg-[var(--surface)] p-3 ${className}`}
    >
      {/* Header row: dataset id + validation badge + SynthPhylo-only zero-leakage badge */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          {needsTaxonSelection ? (
            <Info
              className="h-4 w-4 shrink-0 text-[var(--accent-focus)]"
              strokeWidth={1.75}
              aria-hidden="true"
            />
          ) : inspect.valid ? (
            <CheckCircle2
              className="h-4 w-4 shrink-0 text-[var(--accent-focus)]"
              strokeWidth={1.75}
              aria-hidden="true"
            />
          ) : (
            <XCircle
              className="h-4 w-4 shrink-0 text-[var(--error)]"
              strokeWidth={1.75}
              aria-hidden="true"
            />
          )}
          <span className="truncate font-medium text-[var(--fg)]">{inspect.dataset_id}</span>
          <span className="rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[10.5px] text-[var(--fg-muted)]">
            {inspect.kind}
          </span>
        </div>

        {showZeroLeakageBadge && (
          <span
            className="inline-flex items-center gap-1 rounded border border-[var(--accent-focus)]/40 bg-[var(--accent-focus-soft)] px-2 py-0.5 text-[11px] font-medium text-[var(--accent-focus)]"
            data-testid="zero-leakage-badge"
          >
            <ShieldCheck className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
            Zero-Leakage Blind Bundle Verified
          </span>
        )}
      </div>

      {needsTaxonSelection && (
        <div className="rounded border border-[var(--accent-focus)]/35 bg-[var(--accent-focus-soft)]/70 px-2.5 py-2 text-[12px] text-[var(--fg)]">
          {inspect.info_message ||
            `Large family (${inspect.total_available_taxa.toLocaleString()} taxa) — select 2–40 varieties above to preview and validate forms.`}
        </div>
      )}

      {/* Counts grid */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <StatCell
          label={needsTaxonSelection ? "Available Taxa" : "Taxa"}
          value={needsTaxonSelection ? inspect.total_available_taxa : inspect.taxon_count}
          sub={
            !needsTaxonSelection && inspect.total_available_taxa > inspect.taxon_count
              ? `of ${inspect.total_available_taxa}`
              : undefined
          }
        />
        <StatCell
          label={needsTaxonSelection ? "Available Concepts" : "Concepts"}
          value={needsTaxonSelection ? inspect.total_available_concepts : inspect.concept_count}
          sub={
            !needsTaxonSelection && inspect.total_available_concepts > inspect.concept_count
              ? `of ${inspect.total_available_concepts}`
              : undefined
          }
          warn={!needsTaxonSelection && inspect.needs_concept_subsetting}
        />
        <StatCell
          label={needsTaxonSelection && inspect.total_forms_estimate ? "Est. Forms" : "Forms"}
          value={
            needsTaxonSelection && inspect.total_forms_estimate
              ? inspect.total_forms_estimate
              : inspect.form_count
          }
        />
        <StatCell
          label="Paradigms"
          value={inspect.include_paradigms ? inspect.paradigm_count : 0}
          sub={
            inspect.has_paradigms_available && !inspect.include_paradigms
              ? "available (off)"
              : undefined
          }
        />
      </div>

      {/* Hierarchical Mode Notice */}
      {inspect.hierarchical_recommended && (
        <div
          className={`flex items-start gap-2 rounded border px-2.5 py-2 text-[12px] ${
            inspect.large_taxa_warning
              ? "border-[var(--accent-attention)]/50 bg-[var(--accent-attention-soft)] text-[var(--accent-attention)]"
              : "border-[var(--border-strong)] bg-[var(--surface-subtle)] text-[var(--fg)]"
          }`}
        >
          <GitFork className="mt-0.5 h-3.5 w-3.5 shrink-0" strokeWidth={1.7} aria-hidden="true" />
          <div className="space-y-0.5">
            <div className="font-medium">
              {inspect.large_taxa_warning
                ? "Large Taxa Set — Hierarchical Mode Required (60+ Warning)"
                : `Hierarchical Mode Recommended (>${hierarchicalThreshold} taxa)`}
            </div>
            <p className="text-[11.5px] opacity-90">
              {inspect.large_taxa_warning
                ? `${inspect.taxon_count} taxa exceeds the comfortable 60-taxon ceiling. Consider subsetting varieties to keep runtime, cost, and sub-session synthesis tractable.`
                : `With ${inspect.taxon_count} taxa, the harness will partition into Stage-1 macro-triage, Stage-2 clade sub-sessions, and Stage-3 root synthesis.`}
            </p>
          </div>
        </div>
      )}

      {/* Concept subsetting notice */}
      {inspect.needs_concept_subsetting && (
        <div className="flex items-start gap-2 rounded border border-[var(--accent-attention)]/50 bg-[var(--accent-attention-soft)] px-2.5 py-1.5 text-[12px] text-[var(--accent-attention)]">
          <Layers className="mt-0.5 h-3.5 w-3.5 shrink-0" strokeWidth={1.7} aria-hidden="true" />
          <span>
            WordlistInput enforces a 10–300 concept ceiling ({inspect.total_available_concepts}{" "}
            available). Use the Top-K Shared-Concept selector to subset by taxon coverage.
          </span>
        </div>
      )}

      {/* Errors */}
      {inspect.errors.length > 0 && (
        <div
          className="rounded border border-[var(--error)]/50 bg-[var(--error-soft)] px-2.5 py-2 text-[12px] text-[var(--error)]"
          role="alert"
        >
          <div className="mb-1 flex items-center gap-1.5 font-medium">
            <XCircle className="h-3.5 w-3.5 shrink-0" strokeWidth={1.7} aria-hidden="true" />
            Validation Errors ({inspect.errors.length})
          </div>
          <ul className="list-disc space-y-0.5 pl-4 text-[11.5px]">
            {inspect.errors.map((err, idx) => (
              <li key={idx}>{err}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Warnings */}
      {inspect.warnings.length > 0 && (
        <div className="rounded border border-[var(--accent-attention)]/45 bg-[var(--accent-attention-soft)] px-2.5 py-2 text-[12px] text-[var(--accent-attention)]">
          <div className="mb-1 flex items-center gap-1.5 font-medium">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" strokeWidth={1.7} aria-hidden="true" />
            Warnings ({inspect.warnings.length})
          </div>
          <ul className="list-disc space-y-0.5 pl-4 text-[11.5px]">
            {inspect.warnings.map((w, idx) => (
              <li key={idx}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      {/* 5-concept x 4-taxon Gentium Plus IPA preview matrix */}
      {previewTaxa.length > 0 && previewRows.length > 0 && (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-[11px] text-[var(--fg-muted)]">
            <span>IPA Preview Matrix (Gentium Plus · NFC &amp; Chao tones)</span>
            <span className="tabular-nums">
              {previewRows.length} × {previewTaxa.length} sample
            </span>
          </div>
          <div className="overflow-x-auto rounded border border-[var(--border)] bg-[var(--tree-canvas-bg)]">
            <table className="w-full border-collapse text-left text-[12px]">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)]/70">
                  <th className="px-2 py-1.5 font-medium text-[var(--fg-muted)]">Concept</th>
                  {previewTaxa.map((taxon) => {
                    const headerLabel = formatPreviewTaxonHeader(taxon);
                    const fullName = varietyNameById.get(taxon) ?? varietyNameById.get(headerLabel);
                    return (
                      <th
                        key={taxon}
                        title={fullName && fullName !== headerLabel ? `${headerLabel} (${fullName})` : headerLabel}
                        className="taxon-label whitespace-nowrap px-2 py-1.5 font-medium text-[var(--fg)]"
                      >
                        {headerLabel}
                      </th>
                    );
                  })}
                </tr>
              </thead>
              <tbody>
                {previewRows.map((row) => {
                  const conceptLabel = formatPreviewConceptLabel(row.concept_id);
                  const conceptGloss = conceptGlossById.get(row.concept_id);
                  return (
                  <tr
                    key={row.concept_id}
                    className="border-b border-[var(--border)]/60 last:border-b-0"
                  >
                    <td
                      title={conceptGloss && conceptGloss !== conceptLabel ? conceptGloss : conceptLabel}
                      className="whitespace-nowrap px-2 py-1.5 font-mono text-[11px] font-medium text-[var(--fg-muted)]"
                    >
                      {conceptLabel}
                    </td>
                    {previewTaxa.map((taxon) => {
                      const segLists = row.segments_by_taxon[taxon];
                      const formStrings = row.forms_by_taxon[taxon];
                      return (
                        <td key={taxon} className="whitespace-nowrap px-2 py-1.5 text-[var(--fg)]">
                          {segLists && segLists.length > 0 ? (
                            <div className="flex flex-wrap gap-x-2 gap-y-0.5">
                              {segLists.slice(0, 2).map((segs, sIdx) => (
                                <IpaText key={sIdx} segments={segs} />
                              ))}
                              {segLists.length > 2 && (
                                <span className="text-[10.5px] text-[var(--fg-subtle)]">
                                  +{segLists.length - 2}
                                </span>
                              )}
                            </div>
                          ) : formStrings && formStrings.length > 0 ? (
                            <div className="flex flex-wrap gap-x-2 gap-y-0.5">
                              {formStrings.slice(0, 2).map((f, fIdx) => (
                                <IpaText key={fIdx} text={f} />
                              ))}
                            </div>
                          ) : (
                            <span className="text-[var(--fg-subtle)]">—</span>
                          )}
                        </td>
                      );
                    })}
                  </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

function StatCell({
  label,
  value,
  sub,
  warn = false,
}: {
  label: string;
  value: number;
  sub?: string;
  warn?: boolean;
}) {
  return (
    <div
      className={`rounded border px-2.5 py-1.5 ${
        warn
          ? "border-[var(--accent-attention)]/50 bg-[var(--accent-attention-soft)]"
          : "border-[var(--border)] bg-[var(--surface-subtle)]/55"
      }`}
    >
      <div className="text-[10.5px] uppercase tracking-wider text-[var(--fg-muted)]">{label}</div>
      <div className="mt-0.5 flex items-baseline gap-1.5">
        <span
          className={`tabular-nums text-[15px] font-semibold ${
            warn ? "text-[var(--accent-attention)]" : "text-[var(--fg)]"
          }`}
        >
          {value.toLocaleString()}
        </span>
        {sub && <span className="tabular-nums text-[10.5px] text-[var(--fg-subtle)]">{sub}</span>}
      </div>
    </div>
  );
}
