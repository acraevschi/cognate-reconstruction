import { useCallback, useRef, useState, type DragEvent } from "react";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  FileCode2,
  Loader2,
  Upload,
  X,
  XCircle,
} from "lucide-react";
import { IpaText } from "@/components/common/IpaText";
import { apiClient, ApiError } from "@/lib/apiClient";
import type {
  CustomColumnMapping,
  CustomConvertPreviewResponse,
  DatasetInspectResponse,
  TokenizationMode,
} from "@/types/api";

export interface CustomFormatConverterDrawerProps {
  /** When `embedded` is false, controls drawer visibility. */
  open?: boolean;
  /** Render inline inside the New Run tab without overlay chrome. */
  embedded?: boolean;
  includeParadigms: boolean;
  paradigmsPath: string | null;
  hierarchicalThreshold: number;
  onClose?: () => void;
  onUseConvertedDataset: (payload: {
    datasetPath: string;
    inspect: DatasetInspectResponse | null;
  }) => void;
}

const EMPTY_MAPPING: CustomColumnMapping = {
  taxon_col: null,
  concept_col: null,
  form_col: null,
  form_id_col: null,
  pos_col: null,
};

/**
 * Functional v1 Custom Format Converter Drawer (§6.2).
 *
 * Accepts any .csv, .tsv, or .json file (or pasted text), provides deterministic
 * column mapping + lingpy IPA vs pre-segmented tokenization, renders live
 * Gentium Plus tokenized preview, and hands the converted dataset straight back
 * to NewRunDialog — ZERO dead/501 stubs.
 */
export function CustomFormatConverterDrawer({
  open = true,
  embedded = false,
  includeParadigms,
  paradigmsPath,
  hierarchicalThreshold,
  onClose,
  onUseConvertedDataset,
}: CustomFormatConverterDrawerProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [filename, setFilename] = useState("custom_wordlist.csv");
  const [rawContent, setRawContent] = useState("");
  const [datasetId, setDatasetId] = useState("");
  const [delimiter, setDelimiter] = useState<string>("");
  const [tokenizationMode, setTokenizationMode] = useState<TokenizationMode>("lingpy_ipa");
  const [mapping, setMapping] = useState<CustomColumnMapping>(EMPTY_MAPPING);
  const [stagedSourcePath, setStagedSourcePath] = useState<string | null>(null);
  const [preview, setPreview] = useState<CustomConvertPreviewResponse | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runPreview = useCallback(
    async (overrides?: {
      raw?: string;
      fname?: string;
      staged?: string | null;
      colMap?: CustomColumnMapping | null;
      tokMode?: TokenizationMode;
      delim?: string;
      dsId?: string;
    }) => {
      const contentToUse = overrides?.raw !== undefined ? overrides.raw : rawContent;
      const stagedToUse = overrides?.staged !== undefined ? overrides.staged : stagedSourcePath;
      if (!stagedToUse && !contentToUse.trim()) {
        setError("Drop a .csv, .tsv, or .json file or paste tabular content first.");
        return;
      }

      setLoading(true);
      setError(null);
      try {
        const res = await apiClient.convertCustomPreview({
          staged_path: stagedToUse,
          raw_content: stagedToUse ? undefined : contentToUse,
          filename: overrides?.fname ?? filename,
          dataset_id: (overrides?.dsId ?? datasetId).trim() || null,
          delimiter: (overrides?.delim ?? delimiter) || null,
          column_mapping: overrides?.colMap === undefined ? null : overrides.colMap,
          tokenization_mode: overrides?.tokMode ?? tokenizationMode,
          include_paradigms: includeParadigms,
          paradigms_path: paradigmsPath,
          save_converted: true,
          hierarchical_threshold: hierarchicalThreshold,
        });
        setPreview(res);
        setStagedSourcePath(res.staged_source_path);
        if (overrides?.colMap === undefined || overrides?.colMap === null) {
          setMapping(res.suggested_mapping);
        }
      } catch (err) {
        setError(err instanceof ApiError ? err.detail : String(err));
      } finally {
        setLoading(false);
      }
    },
    [
      datasetId,
      delimiter,
      filename,
      hierarchicalThreshold,
      includeParadigms,
      paradigmsPath,
      rawContent,
      stagedSourcePath,
      tokenizationMode,
    ],
  );

  const ingestFile = async (file: File) => {
    setFilename(file.name);
    setStagedSourcePath(null);
    setPreview(null);
    setMapping(EMPTY_MAPPING);
    try {
      const text = await file.text();
      setRawContent(text);
      void runPreview({
        raw: text,
        fname: file.name,
        staged: null,
        colMap: null,
      });
    } catch (err) {
      setError(`Could not read file "${file.name}": ${String(err)}`);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) void ingestFile(file);
  };

  const handleMappingChange = (field: keyof CustomColumnMapping, value: string) => {
    const next: CustomColumnMapping = {
      ...mapping,
      [field]: value === "" ? null : value,
    };
    setMapping(next);
    if (preview) {
      void runPreview({ colMap: next });
    }
  };

  const handleTokenizationChange = (mode: TokenizationMode) => {
    setTokenizationMode(mode);
    if (preview) {
      void runPreview({ colMap: mapping, tokMode: mode });
    }
  };

  const canUseConverted = Boolean(preview?.converted_dataset_path && preview?.valid);

  if (!embedded && !open) return null;

  const body = (
    <div className="space-y-3">
      {/* File dropzone + paste area */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
        className={`rounded-md border border-dashed p-3 transition-colors ${
          dragOver
            ? "border-[var(--accent-focus)] bg-[var(--accent-focus-soft)]"
            : "border-[var(--border-strong)] bg-[var(--surface-subtle)]/35"
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".csv,.tsv,.json,.txt"
          aria-label="Pick custom CSV, TSV, or JSON file"
          className="visually-hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) {
              void ingestFile(file);
              e.target.value = "";
            }
          }}
        />
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-[12px] text-[var(--fg)]">
            <Upload className="h-4 w-4 text-[var(--fg-muted)]" strokeWidth={1.6} aria-hidden="true" />
            <span>
              Drop any <code>.csv</code>, <code>.tsv</code>, or <code>.json</code> table or paste below
            </span>
          </div>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="rounded border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 py-1 text-[11.5px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
          >
            Choose File…
          </button>
        </div>

        <div className="mt-2">
          <label htmlFor="converter-raw-text" className="visually-hidden">
            Paste raw CSV, TSV, or JSON content
          </label>
          <textarea
            id="converter-raw-text"
            rows={4}
            value={rawContent}
            onChange={(e) => {
              setRawContent(e.target.value);
              setStagedSourcePath(null);
            }}
            placeholder={
              "taxon,concept,form\nTurA,water,su\nTurB,water,sʊw\nTurA,hand,el"
            }
            className="w-full resize-y rounded border border-[var(--border)] bg-[var(--bg)] p-2 font-mono text-[11.5px] text-[var(--fg)] placeholder:text-[var(--fg-subtle)]"
          />
        </div>

        <div className="mt-2 flex flex-wrap items-end gap-2">
          <div className="min-w-[140px] flex-1">
            <label
              htmlFor="converter-dataset-id"
              className="mb-0.5 block text-[11px] text-[var(--fg-muted)]"
            >
              Dataset ID (optional)
            </label>
            <input
              id="converter-dataset-id"
              type="text"
              value={datasetId}
              onChange={(e) => setDatasetId(e.target.value)}
              placeholder="custom_wordlist"
              className="w-full rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-[12px] text-[var(--fg)]"
            />
          </div>
          <div className="w-28">
            <label
              htmlFor="converter-delimiter"
              className="mb-0.5 block text-[11px] text-[var(--fg-muted)]"
            >
              Delimiter
            </label>
            <select
              id="converter-delimiter"
              value={delimiter}
              onChange={(e) => setDelimiter(e.target.value)}
              className="w-full rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-[12px] text-[var(--fg)]"
            >
              <option value="">Auto</option>
              <option value=",">Comma (,)</option>
              <option value={"\t"}>Tab (\t)</option>
              <option value=";">Semicolon (;)</option>
              <option value="|">Pipe (|)</option>
            </select>
          </div>
          <button
            type="button"
            disabled={loading || (!rawContent.trim() && !stagedSourcePath)}
            onClick={() => void runPreview({ colMap: preview ? mapping : null })}
            className="inline-flex h-[30px] items-center gap-1.5 rounded border border-[var(--accent-focus)] bg-[var(--accent-focus)] px-3 text-[12px] font-medium text-[var(--surface)] hover:opacity-90 disabled:opacity-50"
          >
            {loading && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
            {preview ? "Re-run Preview" : "Parse & Preview"}
          </button>
        </div>
      </div>

      {/* Tokenization mode radio toggle */}
      <fieldset className="rounded-md border border-[var(--border)] bg-[var(--surface)] p-2.5">
        <legend className="px-1 text-[11px] font-medium uppercase tracking-wider text-[var(--fg-muted)]">
          Tokenization Mode
        </legend>
        <div className="space-y-1.5">
          <label className="flex cursor-pointer items-start gap-2 rounded p-1 hover:bg-[var(--surface-subtle)]/60">
            <input
              type="radio"
              name="converter-tokenization-mode"
              value="lingpy_ipa"
              checked={tokenizationMode === "lingpy_ipa"}
              onChange={() => handleTokenizationChange("lingpy_ipa")}
              className="mt-0.5"
            />
            <span className="text-[12px]">
              <span className="font-medium text-[var(--fg)]">
                IPA / Orthography-Profile Tokenization
              </span>{" "}
              <span className="text-[var(--fg-muted)]">
                (<code>lingpy.ipa2tokens</code> — preserves digraphs, affricates, combining diacritics)
              </span>
            </span>
          </label>
          <label className="flex cursor-pointer items-start gap-2 rounded p-1 hover:bg-[var(--surface-subtle)]/60">
            <input
              type="radio"
              name="converter-tokenization-mode"
              value="pre_segmented"
              checked={tokenizationMode === "pre_segmented"}
              onChange={() => handleTokenizationChange("pre_segmented")}
              className="mt-0.5"
            />
            <span className="text-[12px]">
              <span className="font-medium text-[var(--fg)]">Pre-segmented</span>{" "}
              <span className="text-[var(--fg-muted)]">
                (space-delimited tokens preserved verbatim)
              </span>
            </span>
          </label>
        </div>
      </fieldset>

      {error && (
        <div
          className="flex items-start gap-2 rounded border border-[var(--error)]/50 bg-[var(--error-soft)] px-3 py-2 text-[12px] text-[var(--error)]"
          role="alert"
        >
          <XCircle className="mt-0.5 h-4 w-4 shrink-0" strokeWidth={1.7} aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {/* Raw 10 rows beside deterministic column-mapping dropdowns */}
      {preview && (
        <div className="space-y-3">
          <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
            {/* Column mapper */}
            <div className="space-y-2 rounded-md border border-[var(--border)] bg-[var(--surface)] p-2.5 lg:col-span-5">
              <div className="text-[11.5px] font-medium text-[var(--fg)]">
                Column Mapping
              </div>
              <ColumnSelect
                id="map-taxon-col"
                label="Taxon / Language *"
                value={mapping.taxon_col}
                columns={preview.detected_columns}
                required
                onChange={(v) => handleMappingChange("taxon_col", v)}
              />
              <ColumnSelect
                id="map-concept-col"
                label="Concept / Gloss *"
                value={mapping.concept_col}
                columns={preview.detected_columns}
                required
                onChange={(v) => handleMappingChange("concept_col", v)}
              />
              <ColumnSelect
                id="map-form-col"
                label="Form / IPA *"
                value={mapping.form_col}
                columns={preview.detected_columns}
                required
                onChange={(v) => handleMappingChange("form_col", v)}
              />
              <ColumnSelect
                id="map-form-id-col"
                label="Form ID (optional)"
                value={mapping.form_id_col}
                columns={preview.detected_columns}
                onChange={(v) => handleMappingChange("form_id_col", v)}
              />
              <ColumnSelect
                id="map-pos-col"
                label="POS (optional)"
                value={mapping.pos_col}
                columns={preview.detected_columns}
                onChange={(v) => handleMappingChange("pos_col", v)}
              />
            </div>

            {/* First 10 raw rows */}
            <div className="space-y-1.5 lg:col-span-7">
              <div className="flex items-center justify-between text-[11.5px] font-medium text-[var(--fg)]">
                <span>Raw Preview (first {Math.min(preview.raw_preview_rows.length, 10)} rows)</span>
                <span className="tabular-nums text-[10.5px] font-normal text-[var(--fg-subtle)]">
                  {preview.detected_columns.length} columns
                </span>
              </div>
              <div className="max-h-56 overflow-auto rounded border border-[var(--border)] bg-[var(--bg)]">
                <table className="w-full border-collapse text-left text-[11px]">
                  <thead className="sticky top-0 bg-[var(--surface-subtle)]">
                    <tr className="border-b border-[var(--border)]">
                      {preview.detected_columns.map((col) => (
                        <th
                          key={col}
                          className="whitespace-nowrap px-2 py-1 font-mono font-medium text-[var(--fg-muted)]"
                        >
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {preview.raw_preview_rows.slice(0, 10).map((row, idx) => (
                      <tr
                        key={idx}
                        className="border-b border-[var(--border)]/60 last:border-b-0"
                      >
                        {preview.detected_columns.map((col) => (
                          <td
                            key={col}
                            className="whitespace-nowrap px-2 py-1 font-mono text-[var(--fg)]"
                          >
                            {row[col] === null || row[col] === undefined
                              ? ""
                              : String(row[col])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Validation status & warnings/errors */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/55 px-2.5 py-2 text-[12px]">
            <div className="flex items-center gap-2">
              {preview.valid ? (
                <CheckCircle2
                  className="h-4 w-4 text-[var(--accent-focus)]"
                  strokeWidth={1.75}
                  aria-hidden="true"
                />
              ) : (
                <XCircle
                  className="h-4 w-4 text-[var(--error)]"
                  strokeWidth={1.75}
                  aria-hidden="true"
                />
              )}
              <span className="font-medium text-[var(--fg)]">
                {preview.valid
                  ? "Valid WordlistInput ready"
                  : "Needs mapping or schema fixes"}
              </span>
              {preview.inspect && (
                <span className="tabular-nums text-[11px] text-[var(--fg-muted)]">
                  {preview.inspect.taxon_count} taxa · {preview.inspect.concept_count} concepts ·{" "}
                  {preview.inspect.form_count} forms
                </span>
              )}
            </div>
            <button
              type="button"
              disabled={!canUseConverted}
              onClick={() => {
                if (preview.converted_dataset_path) {
                  onUseConvertedDataset({
                    datasetPath: preview.converted_dataset_path,
                    inspect: preview.inspect,
                  });
                }
              }}
              className="inline-flex items-center gap-1 rounded border border-[var(--accent-focus)] bg-[var(--accent-focus)] px-3 py-1 text-[12px] font-medium text-[var(--surface)] hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-45"
            >
              Use Converted Dataset
              <ArrowRight className="h-3.5 w-3.5" strokeWidth={1.8} aria-hidden="true" />
            </button>
          </div>

          {preview.errors.length > 0 && (
            <div
              className="rounded border border-[var(--error)]/50 bg-[var(--error-soft)] px-2.5 py-2 text-[11.5px] text-[var(--error)]"
              role="alert"
            >
              <ul className="list-disc space-y-0.5 pl-4">
                {preview.errors.map((e, i) => (
                  <li key={i}>{e}</li>
                ))}
              </ul>
            </div>
          )}

          {preview.warnings.length > 0 && (
            <div className="flex items-start gap-1.5 rounded border border-[var(--accent-attention)]/45 bg-[var(--accent-attention-soft)] px-2.5 py-1.5 text-[11.5px] text-[var(--accent-attention)]">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" strokeWidth={1.7} />
              <ul className="list-disc space-y-0.5 pl-3">
                {preview.warnings.map((w, i) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          {/* Live tokenized IPA output table */}
          {preview.converted_sample_forms.length > 0 && (
            <div className="space-y-1">
              <div className="text-[11.5px] font-medium text-[var(--fg)]">
                Tokenized IPA Output Sample (Gentium Plus)
              </div>
              <div className="max-h-48 overflow-auto rounded border border-[var(--border)] bg-[var(--tree-canvas-bg)]">
                <table className="w-full border-collapse text-left text-[12px]">
                  <thead className="sticky top-0 bg-[var(--surface-subtle)]">
                    <tr className="border-b border-[var(--border)] text-[11px] text-[var(--fg-muted)]">
                      <th className="px-2 py-1 font-medium">Taxon</th>
                      <th className="px-2 py-1 font-medium">Concept</th>
                      <th className="px-2 py-1 font-medium">Raw</th>
                      <th className="px-2 py-1 font-medium">Segments</th>
                      <th className="px-2 py-1 font-medium">POS</th>
                    </tr>
                  </thead>
                  <tbody>
                    {preview.converted_sample_forms.map((form) => (
                      <tr
                        key={form.form_id}
                        className="border-b border-[var(--border)]/60 last:border-b-0"
                      >
                        <td className="taxon-label whitespace-nowrap px-2 py-1 text-[var(--fg)]">
                          {form.taxon_id}
                        </td>
                        <td className="whitespace-nowrap px-2 py-1 font-mono text-[11px] text-[var(--fg-muted)]">
                          {form.concept_id}
                        </td>
                        <td className="whitespace-nowrap px-2 py-1 text-[var(--fg-muted)]">
                          <IpaText text={form.raw_value} />
                        </td>
                        <td className="whitespace-nowrap px-2 py-1 text-[var(--fg)]">
                          <IpaText segments={form.segments} />
                        </td>
                        <td className="whitespace-nowrap px-2 py-1 font-mono text-[10.5px] text-[var(--fg-subtle)]">
                          {form.pos ?? "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );

  if (embedded) {
    return body;
  }

  // Inline side-drawer panel overlay inside NewRunDialog
  return (
    <div
      className="flex h-full flex-col border-l border-[var(--border-strong)] bg-[var(--surface)]"
      role="region"
      aria-label="Custom Format Converter"
    >
      <div className="flex items-center justify-between border-b border-[var(--border)] px-4 py-2.5">
        <div className="flex items-center gap-2">
          <FileCode2 className="h-4 w-4 text-[var(--accent-focus)]" strokeWidth={1.7} aria-hidden="true" />
          <h3 className="text-[13px] font-semibold text-[var(--fg)]">
            Convert Custom Format (v1)
          </h3>
        </div>
        {onClose && (
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Custom Format Converter"
            className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
          >
            <X className="h-4 w-4" strokeWidth={1.7} />
          </button>
        )}
      </div>
      <div className="flex-1 overflow-y-auto p-4">{body}</div>
    </div>
  );
}

function ColumnSelect({
  id,
  label,
  value,
  columns,
  required = false,
  onChange,
}: {
  id: string;
  label: string;
  value: string | null;
  columns: string[];
  required?: boolean;
  onChange: (value: string) => void;
}) {
  return (
    <div className="grid grid-cols-12 items-center gap-2">
      <label htmlFor={id} className="col-span-5 text-[11.5px] text-[var(--fg-muted)]">
        {label}
      </label>
      <select
        id={id}
        value={value ?? ""}
        aria-required={required || undefined}
        aria-invalid={required && !value ? true : undefined}
        onChange={(e) => onChange(e.target.value)}
        className="col-span-7 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 font-mono text-[11.5px] text-[var(--fg)]"
      >
        <option value="">{required ? "Select column…" : "— None —"}</option>
        {columns.map((col) => (
          <option key={col} value={col}>
            {col}
          </option>
        ))}
      </select>
    </div>
  );
}
