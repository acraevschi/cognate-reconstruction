import React from "react";
import {
  formatProtoSegments,
  normalizeIpaNfc,
  splitChaoToneParts,
  splitMorphemeTokens,
} from "@/lib/ipa";

export interface IpaTextProps {
  text?: string;
  segments?: readonly string[];
  proto?: boolean;
  morphemeChips?: boolean;
  spaced?: boolean;
  className?: string;
}

/**
 * Pure scholarly IPA renderer using Gentium Plus with Chao tone superscripts
 * and optional hairline morpheme boundary chips (§2.3).
 */
export function IpaText({
  text,
  segments,
  proto = false,
  morphemeChips = false,
  spaced = true,
  className = "",
}: IpaTextProps) {
  if (morphemeChips && segments && segments.length > 0) {
    const tokens = splitMorphemeTokens(segments);
    return (
      <span className={`ipa-form inline-flex flex-wrap items-baseline gap-0.5 ${className}`}>
        {proto && <span className="select-none font-normal text-[var(--fg-muted)]">*</span>}
        {tokens.map((tok, idx) =>
          tok.kind === "boundary" ? (
            <span key={idx} className="morph-boundary">
              {tok.text}
            </span>
          ) : (
            <span key={idx} className="morph-chip">
              <ChaoSpans text={tok.text} />
            </span>
          ),
        )}
      </span>
    );
  }

  const resolved =
    segments !== undefined
      ? proto
        ? formatProtoSegments(segments, spaced)
        : normalizeIpaNfc(segments.join(spaced ? " " : ""))
      : normalizeIpaNfc(text ?? "");

  const finalText = proto && resolved && !resolved.startsWith("*") ? `*${resolved}` : resolved;

  return (
    <span className={`ipa-form ${className}`}>
      <ChaoSpans text={finalText} />
    </span>
  );
}

export function ChaoSpans({ text }: { text: string }) {
  const tokens = text.split(/(\s+)/);
  return (
    <>
      {tokens.map((tok, tIdx) => {
        if (/^\s+$/.test(tok)) return <React.Fragment key={tIdx}>{tok}</React.Fragment>;
        const parts = splitChaoToneParts(tok);
        return (
          <React.Fragment key={tIdx}>
            {parts.map((part, pIdx) =>
              part.isTone ? (
                <sup key={pIdx} className="chao-tone">
                  {part.text}
                </sup>
              ) : (
                <React.Fragment key={pIdx}>{part.text}</React.Fragment>
              ),
            )}
          </React.Fragment>
        );
      })}
    </>
  );
}

/**
 * Pure SVG <tspan> Chao tone renderer for cladogram labels (§2.3).
 */
export function SvgChaoTspans({ text }: { text: string }) {
  const tokens = text.split(/(\s+)/);
  return (
    <>
      {tokens.map((tok, tIdx) => {
        if (/^\s+$/.test(tok)) return <React.Fragment key={tIdx}>{tok}</React.Fragment>;
        const parts = splitChaoToneParts(tok);
        return (
          <React.Fragment key={tIdx}>
            {parts.map((part, pIdx) =>
              part.isTone ? (
                <React.Fragment key={pIdx}>
                  <tspan className="chao-tone-svg" dy="-0.35em" fontSize="0.72em">
                    {part.text}
                  </tspan>
                  <tspan dy="0.35em">{"\u200B"}</tspan>
                </React.Fragment>
              ) : (
                <React.Fragment key={pIdx}>{part.text}</React.Fragment>
              ),
            )}
          </React.Fragment>
        );
      })}
    </>
  );
}
