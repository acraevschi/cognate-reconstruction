import { useRef, useState, type DragEvent } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileSpreadsheet,
  TableProperties,
  Trash2,
  Upload,
  XCircle,
} from "lucide-react";
import { apiClient, ApiError } from "@/lib/apiClient";
import type { DatasetUploadResponse } from "@/types/api";

export interface UploadDropzoneProps {
  includeParadigms: boolean;
  datasetUpload: DatasetUploadResponse | null;
  paradigmsUpload: DatasetUploadResponse | null;
  onUploadStart: () => void;
  onDatasetUploaded: (res: DatasetUploadResponse | null) => void;
  onParadigmsUploaded: (res: DatasetUploadResponse | null) => void;
  onUploadError: (message: string) => void;
}

/**
 * Drag-and-drop dataset & standalone paradigms.csv uploader (§6.1.2 & §6.1.3).
 *
 * Accepts:
 * - WordlistInput JSON (`wordlist-input-v1`)
 * - CLDF .zip archives or multi-file CLDF drops (`*-metadata.json`, `languages.csv`, `parameters.csv`, `forms.csv`)
 * - Bare CSV tables
 * - Standalone `paradigms.csv` attachment slot (surfaces schema errors like `Etymon_ID` rejection upfront)
 */
export function UploadDropzone({
  includeParadigms,
  datasetUpload,
  paradigmsUpload,
  onUploadStart,
  onDatasetUploaded,
  onParadigmsUploaded,
  onUploadError,
}: UploadDropzoneProps) {
  const datasetInputRef = useRef<HTMLInputElement>(null);
  const paradigmsInputRef = useRef<HTMLInputElement>(null);

  const [datasetDragOver, setDatasetDragOver] = useState(false);
  const [paradigmsDragOver, setParadigmsDragOver] = useState(false);
  const [uploadingDataset, setUploadingDataset] = useState(false);
  const [uploadingParadigms, setUploadingParadigms] = useState(false);
  const [datasetError, setDatasetError] = useState<string | null>(null);
  const [paradigmsError, setParadigmsError] = useState<string | null>(null);

  const handleDatasetFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    if (files.length === 0) return;

    setUploadingDataset(true);
    setDatasetError(null);
    onUploadStart();
    try {
      const res = await apiClient.uploadDatasetFiles(files, {
        role: "dataset",
        includeParadigms,
      });
      onDatasetUploaded(res);
      if (res.errors.length > 0) {
        setDatasetError(res.errors.join(" "));
      }
    } catch (err) {
      const msg = err instanceof ApiError ? err.detail : String(err);
      setDatasetError(msg);
      onUploadError(msg);
    } finally {
      setUploadingDataset(false);
    }
  };

  const handleParadigmsFile = async (fileList: FileList | File[]) => {
    const file = Array.from(fileList)[0];
    if (!file) return;

    setUploadingParadigms(true);
    setParadigmsError(null);
    try {
      const res = await apiClient.uploadDatasetFiles([file], {
        role: "paradigms",
        includeParadigms: true,
      });
      onParadigmsUploaded(res);
      if (res.errors.length > 0) {
        setParadigmsError(res.errors.join(" "));
      }
    } catch (err) {
      const msg = err instanceof ApiError ? err.detail : String(err);
      setParadigmsError(msg);
      onUploadError(msg);
    } finally {
      setUploadingParadigms(false);
    }
  };

  const onDatasetDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDatasetDragOver(false);
    if (e.dataTransfer.files?.length) {
      void handleDatasetFiles(e.dataTransfer.files);
    }
  };

  const onParadigmsDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setParadigmsDragOver(false);
    if (e.dataTransfer.files?.length) {
      void handleParadigmsFile(e.dataTransfer.files);
    }
  };

  const hasParadigmsSchemaError =
    Boolean(paradigmsError) || Boolean(paradigmsUpload && paradigmsUpload.errors.length > 0);

  return (
    <div className="space-y-3">
      {/* Primary dataset dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDatasetDragOver(true);
        }}
        onDragLeave={() => setDatasetDragOver(false)}
        onDrop={onDatasetDrop}
        className={`rounded-md border border-dashed p-4 text-center transition-colors ${
          datasetDragOver
            ? "border-[var(--accent-focus)] bg-[var(--accent-focus-soft)]"
            : "border-[var(--border-strong)] bg-[var(--surface-subtle)]/35 hover:border-[var(--fg-muted)]"
        }`}
      >
        <input
          ref={datasetInputRef}
          type="file"
          multiple
          accept=".json,.zip,.csv,.tsv"
          aria-label="Upload dataset files"
          className="visually-hidden"
          onChange={(e) => {
            if (e.target.files) {
              void handleDatasetFiles(e.target.files);
              e.target.value = "";
            }
          }}
        />
        <Upload
          className="mx-auto mb-2 h-5 w-5 text-[var(--fg-muted)]"
          strokeWidth={1.5}
          aria-hidden="true"
        />
        <div className="text-[12.5px] font-medium text-[var(--fg)]">
          {uploadingDataset
            ? "Staging & validating uploaded files…"
            : "Drop WordlistInput JSON, CLDF .zip, multi-file CLDF set, or CSV"}
        </div>
        <p className="mt-0.5 text-[11.5px] text-[var(--fg-muted)]">
          Supports <code>*-metadata.json</code>, <code>languages.csv</code>,{" "}
          <code>parameters.csv</code>, <code>forms.csv</code>, optional{" "}
          <code>leaf_phoneme_classes.json</code>, and <code>paradigms.csv</code>.
        </p>
        <div className="mt-3 flex items-center justify-center gap-2">
          <button
            type="button"
            disabled={uploadingDataset}
            onClick={() => datasetInputRef.current?.click()}
            className="rounded border border-[var(--border-strong)] bg-[var(--surface)] px-3 py-1.5 text-[12px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)] disabled:opacity-50"
          >
            Choose Files…
          </button>
          {datasetUpload && (
            <button
              type="button"
              onClick={() => {
                setDatasetError(null);
                onDatasetUploaded(null);
              }}
              className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-2.5 py-1.5 text-[12px] text-[var(--fg-muted)] hover:text-[var(--error)]"
            >
              <Trash2 className="h-3.5 w-3.5" strokeWidth={1.6} aria-hidden="true" />
              Clear
            </button>
          )}
        </div>
      </div>

      {/* Dataset upload summary / errors */}
      {datasetUpload && (
        <div className="rounded border border-[var(--border)] bg-[var(--surface)] px-3 py-2 text-[12px]">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 font-medium text-[var(--fg)]">
              <FileSpreadsheet className="h-3.5 w-3.5 text-[var(--accent-focus)]" strokeWidth={1.7} />
              Staged: {datasetUpload.files.length} file{datasetUpload.files.length === 1 ? "" : "s"}
              <span className="rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-1.5 py-0 font-mono text-[10px] text-[var(--fg-muted)]">
                {datasetUpload.kind}
              </span>
            </div>
            <span className="truncate font-mono text-[10.5px] text-[var(--fg-subtle)]">
              {datasetUpload.upload_id}
            </span>
          </div>
          <div className="mt-1 flex flex-wrap gap-1">
            {datasetUpload.files.map((fname) => (
              <span
                key={fname}
                className="rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[10.5px] text-[var(--fg-muted)]"
              >
                {fname}
              </span>
            ))}
          </div>
          {datasetUpload.warnings.length > 0 && (
            <div className="mt-1.5 flex items-start gap-1.5 text-[11.5px] text-[var(--accent-attention)]">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" strokeWidth={1.7} />
              <span>{datasetUpload.warnings.join(" ")}</span>
            </div>
          )}
        </div>
      )}

      {datasetError && (
        <div
          className="flex items-start gap-2 rounded border border-[var(--error)]/50 bg-[var(--error-soft)] px-3 py-2 text-[12px] text-[var(--error)]"
          role="alert"
        >
          <XCircle className="mt-0.5 h-4 w-4 shrink-0" strokeWidth={1.7} aria-hidden="true" />
          <span>{datasetError}</span>
        </div>
      )}

      {/* Standalone paradigms.csv attachment slot */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setParadigmsDragOver(true);
        }}
        onDragLeave={() => setParadigmsDragOver(false)}
        onDrop={onParadigmsDrop}
        className={`rounded-md border p-3 transition-colors ${
          hasParadigmsSchemaError
            ? "border-[var(--error)] bg-[var(--error-soft)]/50"
            : paradigmsDragOver
              ? "border-[var(--accent-focus)] bg-[var(--accent-focus-soft)]"
              : "border-[var(--border)] bg-[var(--surface)]"
        }`}
        data-testid="standalone-paradigms-slot"
      >
        <input
          ref={paradigmsInputRef}
          type="file"
          accept=".csv,.tsv"
          aria-label="Attach standalone paradigms.csv"
          className="visually-hidden"
          onChange={(e) => {
            if (e.target.files) {
              void handleParadigmsFile(e.target.files);
              e.target.value = "";
            }
          }}
        />
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-start gap-2">
            <TableProperties
              className="mt-0.5 h-4 w-4 shrink-0 text-[var(--fg-muted)]"
              strokeWidth={1.6}
              aria-hidden="true"
            />
            <div>
              <div className="text-[12px] font-medium text-[var(--fg)]">
                Standalone <code>paradigms.csv</code> Slot{" "}
                <span className="font-normal text-[var(--fg-muted)]">(optional)</span>
              </div>
              <p className="text-[11px] text-[var(--fg-muted)]">
                Validates <code>ID</code>, <code>Language_ID</code>, <code>Parameter_ID</code>,{" "}
                <code>Cell_ID</code>, <code>Is_Citation</code>, <code>Segments</code>. Strictly
                rejects <code>Etymon_ID</code>.
              </p>
            </div>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={uploadingParadigms}
              onClick={() => paradigmsInputRef.current?.click()}
              className="rounded border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-2.5 py-1 text-[11.5px] font-medium text-[var(--fg)] hover:bg-[var(--surface)] disabled:opacity-50"
            >
              {uploadingParadigms ? "Validating…" : paradigmsUpload ? "Replace CSV" : "Attach paradigms.csv"}
            </button>
            {paradigmsUpload && (
              <button
                type="button"
                onClick={() => {
                  setParadigmsError(null);
                  onParadigmsUploaded(null);
                }}
                aria-label="Remove paradigms.csv"
                className="rounded border border-[var(--border)] p-1 text-[var(--fg-muted)] hover:text-[var(--error)]"
              >
                <Trash2 className="h-3.5 w-3.5" strokeWidth={1.6} aria-hidden="true" />
              </button>
            )}
          </div>
        </div>

        {paradigmsUpload && paradigmsUpload.errors.length === 0 && (
          <div className="mt-2 flex items-center gap-1.5 text-[11.5px] text-[var(--accent-focus)]">
            <CheckCircle2 className="h-3.5 w-3.5 shrink-0" strokeWidth={1.7} aria-hidden="true" />
            <span>
              Attached <code className="font-mono">{paradigmsUpload.files[0] ?? "paradigms.csv"}</code>
              {paradigmsUpload.inspect ? ` · ${paradigmsUpload.inspect.paradigm_count} paradigm rows` : ""}
            </span>
          </div>
        )}

        {paradigmsUpload && paradigmsUpload.warnings.length > 0 && (
          <div className="mt-1.5 flex items-start gap-1.5 text-[11.5px] text-[var(--accent-attention)]">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" strokeWidth={1.7} />
            <span>{paradigmsUpload.warnings.join(" ")}</span>
          </div>
        )}

        {hasParadigmsSchemaError && (
          <div
            className="mt-2 flex items-start gap-1.5 rounded border border-[var(--error)]/50 bg-[var(--error-soft)] px-2.5 py-1.5 text-[11.5px] text-[var(--error)]"
            role="alert"
          >
            <XCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" strokeWidth={1.7} aria-hidden="true" />
            <div>
              <span className="font-medium">Paradigms schema/coverage error: </span>
              {paradigmsError ?? paradigmsUpload?.errors.join(" ")}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
