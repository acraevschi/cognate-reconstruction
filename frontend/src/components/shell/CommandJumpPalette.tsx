import React, { useEffect, useMemo, useRef, useState } from "react";
import { GitBranch, Network, Search, Shuffle, X } from "lucide-react";
import type { SelectedEntity } from "@/types/workbench";
import type { WorkspaceSnapshot } from "@/types/workspace";

export interface CommandJumpPaletteProps {
  open: boolean;
  snapshot: WorkspaceSnapshot | null;
  onClose: () => void;
  onSelectEntity: (entity: SelectedEntity) => void;
}

interface JumpEntry {
  id: string;
  label: string;
  subtitle: string;
  kind: "node" | "leaf" | "rule" | "borrowing";
  entity: SelectedEntity;
}

/**
 * Cmd/Ctrl+K quick jump dialog over nodes, leaves, branch rules, and borrowings (§2.4).
 */
export function CommandJumpPalette({
  open,
  snapshot,
  onClose,
  onSelectEntity,
}: CommandJumpPaletteProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [query, setQuery] = useState("");
  const [activeIdx, setActiveIdx] = useState(0);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      setQuery("");
      setActiveIdx(0);
      dialog.showModal();
      setTimeout(() => inputRef.current?.focus(), 0);
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  const entries = useMemo<JumpEntry[]>(() => {
    if (!snapshot) return [];
    const list: JumpEntry[] = [];
    for (const node of Object.values(snapshot.nodes)) {
      list.push({
        id: `node:${node.node_id}`,
        label: node.node_id,
        subtitle: node.is_leaf ? "Leaf taxon" : `Internal proto-node (${node.children.length} children)`,
        kind: node.is_leaf ? "leaf" : "node",
        entity: node.is_leaf
          ? { kind: "leaf", taxonId: node.node_id }
          : { kind: "node", nodeId: node.node_id },
      });
    }
    for (const [edgeKey, rules] of Object.entries(snapshot.branch_rules)) {
      const sep = edgeKey.includes("->") ? "->" : edgeKey.includes("→") ? "→" : ":";
      const [parentId, childId] = edgeKey.split(sep);
      if (!parentId || !childId) continue;
      for (const r of rules) {
        list.push({
          id: `rule:${edgeKey}:${r.rule_id}`,
          label: `${r.rule_id}  ${r.dsl}`,
          subtitle: `Branch ${parentId} → ${childId} (${r.operation}, ${r.tier})`,
          kind: "rule",
          entity: {
            kind: "branch",
            parentId,
            childId,
            edgeKey: `${parentId}->${childId}`,
            ruleId: r.rule_id,
          },
        });
      }
    }
    for (const b of Object.values(snapshot.borrowings)) {
      if (b.status === "inherited") continue;
      const recipient = b.recipient_node_id || b.taxon_id;
      const bundleKey = [b.donor, recipient, b.after_rule ?? "", b.before_rule ?? "", b.status].join("|");
      list.push({
        id: `loan:${b.borrowing_id}`,
        label: `${b.borrowing_id} (${b.form_id})`,
        subtitle: `Loan ←${b.donor} → ${recipient} · ${b.concept_id}`,
        kind: "borrowing",
        entity: {
          kind: "borrowing",
          bundleKey,
          borrowingIds: [b.borrowing_id],
        },
      });
    }
    return list;
  }, [snapshot]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return entries.slice(0, 30);
    return entries
      .filter(
        (e) =>
          e.label.toLowerCase().includes(q) ||
          e.subtitle.toLowerCase().includes(q),
      )
      .slice(0, 30);
  }, [entries, query]);

  const pick = (entry: JumpEntry) => {
    onSelectEntity(entry.entity);
    onClose();
  };

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: "any" } as Record<string, unknown>)}
      onClose={onClose}
      aria-label="Jump to workspace entity"
      className="workbench-dialog max-w-lg"
    >
      <div className="flex items-center gap-2 border-b border-[var(--border)] px-3 py-2.5">
        <Search className="h-4 w-4 text-[var(--fg-muted)]" />
        <input
          ref={inputRef}
          type="text"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setActiveIdx(0);
          }}
          onKeyDown={(e) => {
            if (e.key === "ArrowDown") {
              e.preventDefault();
              setActiveIdx((i) => Math.min(filtered.length - 1, i + 1));
            } else if (e.key === "ArrowUp") {
              e.preventDefault();
              setActiveIdx((i) => Math.max(0, i - 1));
            } else if (
              e.key === "Enter" &&
              !e.nativeEvent.isComposing &&
              e.keyCode !== 229
            ) {
              e.preventDefault();
              if (filtered[activeIdx]) pick(filtered[activeIdx]);
            }
          }}
          placeholder="Jump to node (N02, Root), leaf (L01), rule (R3), or loan (b1)…"
          className="w-full bg-transparent text-xs text-[var(--fg)] placeholder:text-[var(--fg-subtle)] focus:outline-none"
        />
        <button
          type="button"
          onClick={onClose}
          aria-label="Close"
          className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)]"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>

      <div className="max-h-72 overflow-y-auto p-1.5">
        {filtered.length === 0 ? (
          <div className="p-4 text-center text-xs text-[var(--fg-muted)]">
            No matching entities in current snapshot.
          </div>
        ) : (
          filtered.map((item, idx) => (
            <button
              key={item.id}
              type="button"
              onClick={() => pick(item)}
              className={`flex w-full items-center justify-between gap-2 rounded px-2.5 py-1.5 text-left text-xs ${
                idx === activeIdx
                  ? "bg-[var(--accent-focus-soft)] text-[var(--fg)]"
                  : "hover:bg-[var(--surface-subtle)]"
              }`}
            >
              <span className="flex min-w-0 items-center gap-2">
                {item.kind === "borrowing" ? (
                  <Shuffle className="h-3.5 w-3.5 shrink-0 text-[var(--accent-contact)]" />
                ) : item.kind === "rule" ? (
                  <GitBranch className="h-3.5 w-3.5 shrink-0 text-[var(--fg-muted)]" />
                ) : (
                  <Network className="h-3.5 w-3.5 shrink-0 text-[var(--accent-focus)]" />
                )}
                <span className="ipa-dsl truncate font-medium">{item.label}</span>
              </span>
              <span className="shrink-0 text-[11px] text-[var(--fg-muted)]">
                {item.subtitle}
              </span>
            </button>
          ))
        )}
      </div>
    </dialog>
  );
}
