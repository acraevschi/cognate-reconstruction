/**
 * Scholarly IPA, Chao Tone Superscript, and Morpheme Chip utilities (§2.3).
 * Pure, side-effect-free functions safe for tree/inspectors/MCP App reuse.
 */

const SUPERSCRIPT_CHAO_MAP: Record<string, string> = {
  "¹": "1",
  "²": "2",
  "³": "3",
  "⁴": "4",
  "⁵": "5",
};

const CHAO_SUPERSCRIPT_RE = /([¹²³⁴⁵]+)/g;
const TRAILING_CHAO_DIGITS_RE = /^([^\d¹²³⁴⁵]+?)([1-5]{1,3})$/;

export interface ChaoPart {
  text: string;
  isTone: boolean;
}

/**
 * Normalize Unicode to NFC so combining diacritics align cleanly with Gentium Plus GPOS tables.
 */
export function normalizeIpaNfc(text: string): string {
  return text.normalize("NFC");
}

/**
 * Parse a single IPA token or string into base text and superscript Chao tone parts.
 * Recognizes Unicode superscript Chao digits (¹²³⁴⁵) as well as trailing tone digits (e.g., "a55" -> "a" + sup("55")).
 */
export function splitChaoToneParts(raw: string): ChaoPart[] {
  const text = normalizeIpaNfc(raw);
  if (!text) return [];

  // First check Unicode superscript Chao digits anywhere in the token
  if (/[¹²³⁴⁵]/.test(text)) {
    const parts: ChaoPart[] = [];
    let lastIndex = 0;
    CHAO_SUPERSCRIPT_RE.lastIndex = 0;
    let match: RegExpExecArray | null;
    while ((match = CHAO_SUPERSCRIPT_RE.exec(text)) !== null) {
      if (match.index > lastIndex) {
        parts.push({ text: text.slice(lastIndex, match.index), isTone: false });
      }
      const normalizedDigits = [...match[1]]
        .map((ch) => SUPERSCRIPT_CHAO_MAP[ch] ?? ch)
        .join("");
      parts.push({ text: normalizedDigits, isTone: true });
      lastIndex = match.index + match[0].length;
    }
    if (lastIndex < text.length) {
      parts.push({ text: text.slice(lastIndex), isTone: false });
    }
    return parts;
  }

  // Standalone Chao tone token (e.g. "55", "31", "214")
  if (/^[1-5]{1,3}$/.test(text)) {
    return [{ text, isTone: true }];
  }

  // Trailing numeric Chao digits attached to phonetic token (e.g. "ma55", "ka214")
  const trailing = TRAILING_CHAO_DIGITS_RE.exec(text);
  if (trailing) {
    return [
      { text: trailing[1], isTone: false },
      { text: trailing[2], isTone: true },
    ];
  }

  return [{ text, isTone: false }];
}

function escapeXml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

/**
 * Format IPA text with Chao tone superscripts as escaped HTML string.
 */
export function formatChaoHtml(text: string): string {
  const parts = splitChaoToneParts(text);
  return parts
    .map((p) =>
      p.isTone
        ? `<sup class="chao-tone">${escapeXml(p.text)}</sup>`
        : escapeXml(p.text),
    )
    .join("");
}

/**
 * Format IPA text with Chao tone superscripts as SVG <tspan> markup.
 */
export function formatChaoSvg(text: string): string {
  const parts = splitChaoToneParts(text);
  return parts
    .map((p) =>
      p.isTone
        ? `<tspan class="chao-tone-svg" dy="-0.35em" font-size="0.72em">${escapeXml(p.text)}</tspan><tspan dy="0.35em">&#8203;</tspan>`
        : escapeXml(p.text),
    )
    .join("");
}

export interface MorphemeChipToken {
  kind: "morpheme" | "boundary";
  text: string;
  segments: string[];
}

/**
 * Group segment tokens into morpheme chunks split by '-' or '+' boundaries (§2.3).
 */
export function splitMorphemeTokens(segments: readonly string[]): MorphemeChipToken[] {
  const result: MorphemeChipToken[] = [];
  let current: string[] = [];

  const flush = () => {
    if (current.length > 0) {
      result.push({
        kind: "morpheme",
        text: normalizeIpaNfc(current.join(" ")),
        segments: [...current],
      });
      current = [];
    }
  };

  for (const rawSeg of segments) {
    const seg = normalizeIpaNfc(rawSeg);
    if (seg === "-" || seg === "+") {
      flush();
      result.push({ kind: "boundary", text: seg, segments: [seg] });
    } else if (seg.includes("-") || seg.includes("+")) {
      // Handle compact form strings with embedded boundary punctuation
      const subParts = seg.split(/([-+])/g).filter(Boolean);
      for (const sub of subParts) {
        if (sub === "-" || sub === "+") {
          flush();
          result.push({ kind: "boundary", text: sub, segments: [sub] });
        } else {
          current.push(sub);
        }
      }
    } else {
      current.push(seg);
    }
  }
  flush();
  return result;
}

/**
 * Format reconstructed proto-form segments with mandatory leading '*' (§2.3).
 */
export function formatProtoSegments(segments: readonly string[], spaced = true): string {
  const body = normalizeIpaNfc(segments.join(spaced ? " " : ""));
  if (!body) return "*∅";
  return body.startsWith("*") ? body : `*${body}`;
}

/**
 * Rule prosodic tier micro-glyphs (strictly monochrome; never violet §2.2).
 */
export function ruleTierGlyph(tier: string): string {
  switch (tier) {
    case "tone":
      return "♪";
    case "syllable":
      return "σ";
    case "register":
      return "ː";
    default:
      return "";
  }
}

/**
 * Operation micro-glyphs for compact rule chips (§2.2).
 */
export function ruleOperationGlyph(operation: string): string {
  switch (operation) {
    case "delete":
      return "∅";
    case "epenthesis":
      return "+";
    case "metathesis":
      return "⇄";
    case "coalesce":
      return "∪";
    case "split":
      return "⑂";
    case "compensatory_lengthening":
      return "ː";
    case "tonogenesis_coda":
      return "♪";
    case "registrogenesis_onset":
      return "ː";
    default:
      return "";
  }
}
