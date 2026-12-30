import React from "react";
import { Streamdown } from "streamdown";
import {
  tokenizeGuardedEntities,
  type EntityLinkMatch,
  type EntityLinkerContext,
} from "@/lib/entityLinks";

export interface ProseBlockProps {
  text: string;
  entityContext?: EntityLinkerContext;
  onClickEntity?: (entity: EntityLinkMatch) => void;
}

const SKIP_RECURSION_TAGS = new Set(["code", "pre", "button", "a"]);

function renderLinkedChildren(
  children: React.ReactNode,
  entityContext: EntityLinkerContext | undefined,
  onClickEntity: ((entity: EntityLinkMatch) => void) | undefined,
): React.ReactNode {
  return React.Children.map(children, (child) => {
    if (typeof child === "string") {
      const tokens = tokenizeGuardedEntities(child, entityContext);
      return tokens.map((tok, idx) => {
        if (tok.type === "text" || !tok.entity) {
          return <React.Fragment key={idx}>{tok.text}</React.Fragment>;
        }
        const ent = tok.entity;
        const isContact = ent.kind === "borrowing";
        return (
          <button
            key={idx}
            type="button"
            onClick={() => onClickEntity?.(ent)}
            className="inline cursor-pointer rounded-xs px-0.5 text-[0.93em] font-medium underline-offset-2 transition-colors hover:underline"
            style={{
              fontFamily: "var(--font-ipa-mono)",
              color: isContact ? "var(--accent-contact)" : "var(--accent-focus)",
            }}
            title={`Inspect ${ent.kind} ${ent.id} on tree`}
          >
            {ent.id}
          </button>
        );
      });
    }

    // Recurse into inline React elements (e.g., <em>, <strong>, <span>) while skipping code/pre/button/a
    if (React.isValidElement<{ children?: React.ReactNode }>(child)) {
      if (typeof child.type === "string" && SKIP_RECURSION_TAGS.has(child.type)) {
        return child;
      }
      if (child.props && child.props.children !== undefined) {
        return React.cloneElement(child, {
          ...child.props,
          children: renderLinkedChildren(child.props.children, entityContext, onClickEntity),
        });
      }
    }

    return child;
  });
}

/**
 * Sanitized Markdown renderer via `streamdown` with Guarded Entity Auto-Linking (§4.1).
 * Never links bare lowercase English concept words; converts only backticked IDs,
 * @-mentions, unambiguous structured IDs, and coded taxon IDs — including inside <em>/<strong>.
 */
export function ProseBlock({ text, entityContext, onClickEntity }: ProseBlockProps) {
  if (!text.trim()) return null;

  return (
    <div className="prose-scholarly min-w-0 max-w-full break-words py-1 text-[13.5px] leading-[1.62] text-[var(--fg)] [&_p]:my-2 [&_p:first-child]:mt-0 [&_p:last-child]:mb-0 [&_ul]:my-2 [&_ul]:list-disc [&_ul]:pl-5 [&_ol]:my-2 [&_ol]:list-decimal [&_ol]:pl-5 [&_code]:break-words [&_code]:rounded [&_code]:bg-[var(--surface-subtle)]/80 [&_code]:px-1 [&_code]:py-0.5 [&_code]:font-mono [&_code]:text-[12px] [&_pre]:max-w-full [&_pre]:overflow-x-auto [&_table]:block [&_table]:max-w-full [&_table]:overflow-x-auto">
      <Streamdown
        components={{
          p: ({ children }) => <p>{renderLinkedChildren(children, entityContext, onClickEntity)}</p>,
          li: ({ children }) => <li>{renderLinkedChildren(children, entityContext, onClickEntity)}</li>,
          em: ({ children }) => <em>{renderLinkedChildren(children, entityContext, onClickEntity)}</em>,
          strong: ({ children }) => (
            <strong>{renderLinkedChildren(children, entityContext, onClickEntity)}</strong>
          ),
          code: ({ children, className }) => {
            const raw = typeof children === "string" ? children : null;
            if (raw && !className?.includes("language-")) {
              const tokens = tokenizeGuardedEntities(`\`${raw}\``, entityContext);
              if (tokens.length === 1 && tokens[0].type === "entity" && tokens[0].entity) {
                const ent = tokens[0].entity;
                const isContact = ent.kind === "borrowing";
                return (
                  <button
                    type="button"
                    onClick={() => onClickEntity?.(ent)}
                    className="ipa-dsl inline cursor-pointer rounded-xs px-0.5 text-[12.5px] font-medium underline-offset-2 transition-colors hover:underline"
                    style={{
                      color: isContact ? "var(--accent-contact)" : "var(--accent-focus)",
                    }}
                    title={`Inspect ${ent.kind} ${ent.id} on tree`}
                  >
                    {ent.id}
                  </button>
                );
              }
            }
            return <code className={`ipa-dsl ${className ?? ""}`}>{children}</code>;
          },
        }}
      >
        {text}
      </Streamdown>
    </div>
  );
}
