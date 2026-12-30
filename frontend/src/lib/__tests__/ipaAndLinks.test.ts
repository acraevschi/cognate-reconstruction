import { describe, expect, it } from "vitest";
import { tokenizeGuardedEntities } from "@/lib/entityLinks";
import {
  formatChaoHtml,
  formatChaoSvg,
  formatProtoSegments,
  ruleTierGlyph,
  splitChaoToneParts,
  splitMorphemeTokens,
} from "@/lib/ipa";

describe("IPA, Chao tone superscripts, and morpheme chip utilities", () => {
  it("formats Unicode Chao superscripts into HTML and SVG tspans", () => {
    const html = formatChaoHtml("pa⁵⁵");
    expect(html).toContain('<sup class="chao-tone">55</sup>');
    expect(html).toContain("pa");

    const svg = formatChaoSvg("kʰə²¹⁴");
    expect(svg).toContain('class="chao-tone-svg"');
    expect(svg).toContain(">214</tspan>");
    expect(svg).toContain('dy="-0.35em"');
    expect(svg).toContain('dy="0.35em"');
  });

  it("handles trailing numeric Chao digits and standalone Chao tone tokens", () => {
    expect(splitChaoToneParts("ma55")).toEqual([
      { text: "ma", isTone: false },
      { text: "55", isTone: true },
    ]);
    expect(splitChaoToneParts("31")).toEqual([{ text: "31", isTone: true }]);
  });

  it("splits morpheme boundary tokens (- and +) cleanly", () => {
    const chips = splitMorphemeTokens(["kʰ", "ə", "l", "-", "a", "+", "t"]);
    expect(chips).toEqual([
      { kind: "morpheme", text: "kʰ ə l", segments: ["kʰ", "ə", "l"] },
      { kind: "boundary", text: "-", segments: ["-"] },
      { kind: "morpheme", text: "a", segments: ["a"] },
      { kind: "boundary", text: "+", segments: ["+"] },
      { kind: "morpheme", text: "t", segments: ["t"] },
    ]);
  });

  it("always prefixes reconstructed proto-forms with leading asterisk", () => {
    expect(formatProtoSegments(["p", "a", "r", "a⁵⁵"])).toBe("*p a r a⁵⁵");
    expect(formatProtoSegments(["*k", "e", "l"])).toBe("*k e l");
  });

  it("maps prosodic tiers to monochrome micro-glyphs", () => {
    expect(ruleTierGlyph("tone")).toBe("♪");
    expect(ruleTierGlyph("syllable")).toBe("σ");
    expect(ruleTierGlyph("register")).toBe("ː");
    expect(ruleTierGlyph("consonant")).toBe("");
  });
});

describe("Guarded prose entity auto-linking (§4.1)", () => {
  const ctx = {
    knownNodeIds: new Set(["Root", "N01", "N02", "N03"]),
    knownLeafIds: new Set(["L01", "L04", "TUR_ANK", "water"]),
    knownRuleIds: new Set(["R1", "R2"]),
  };

  it("links backticked spans, @-mentions, structured IDs, and coded taxa", () => {
    const tokens = tokenizeGuardedEntities(
      "Comparing `N01` and @N03 with Root rule R1, borrowing b3, cluster cg1, shift s1, pattern mp1, emendation e1, rev pr1, arch1, and TUR_ANK.",
      ctx,
    );
    const ids = tokens.filter((t) => t.type === "entity").map((t) => t.entity!.id);
    expect(ids).toEqual([
      "N01",
      "N03",
      "Root",
      "R1",
      "b3",
      "cg1",
      "s1",
      "mp1",
      "e1",
      "pr1",
      "arch1",
      "TUR_ANK",
    ]);
  });

  it("NEVER links bare lowercase English concept words (water, one, in, not)", () => {
    const tokens = tokenizeGuardedEntities(
      "The reflex for water in one language is not regular.",
      ctx,
    );
    const entities = tokens.filter((t) => t.type === "entity");
    expect(entities).toHaveLength(0);
  });
});
