/**
 * Guarded Prose Entity Auto-Linking (§4.1).
 *
 * Converts ONLY:
 * - Backticked spans matching valid workspace entities (`N02`, `Root`, `L01`, `R12`, `b3`, `cg4`, ...)
 * - @-mentions (@N02, @Root, @L01)
 * - Unambiguous structured workspace IDs (Root, N\d+, R\d+, cg\d+, b\d+, s\d+, mp\d+, e\d+, pr\d+, arch\d+)
 * - Exact uppercase/coded taxon_ids present in active snapshot (e.g. L01, TUR_ANK, OENG)
 *
 * NEVER links bare lowercase English concept words (e.g. "water", "one", "in", "not").
 */

export type EntityLinkKind =
  | "node"
  | "leaf"
  | "rule"
  | "cluster"
  | "borrowing"
  | "shift"
  | "morpheme_pattern"
  | "emendation"
  | "promoted_revision"
  | "archive";

export interface EntityLinkMatch {
  id: string;
  kind: EntityLinkKind;
  raw: string;
}

export interface ProseToken {
  type: "text" | "entity";
  text: string;
  entity?: EntityLinkMatch;
}

const STRUCTURED_ID_PATTERNS: { re: RegExp; kind: EntityLinkKind }[] = [
  { re: /^Root$/, kind: "node" },
  { re: /^N\d+$/, kind: "node" },
  { re: /^R\d+$/, kind: "rule" },
  { re: /^cg\d+$/, kind: "cluster" },
  { re: /^b\d+$/, kind: "borrowing" },
  { re: /^s\d+$/, kind: "shift" },
  { re: /^mp\d+$/, kind: "morpheme_pattern" },
  { re: /^e\d+$/, kind: "emendation" },
  { re: /^pr\d+$/, kind: "promoted_revision" },
  { re: /^arch\d+$/, kind: "archive" },
];

/**
 * Determine whether a taxon_id is an unambiguous uppercase/coded identifier
 * (rather than an ordinary lowercase English word).
 */
export function isCodedTaxonId(taxonId: string): boolean {
  if (!taxonId || taxonId.length < 2) return false;
  // Must contain uppercase letters with digits/underscores OR be all-uppercase code (e.g. L01, OENG, TUR_01, Proto_Turkic)
  if (/^[A-Z][A-Z0-9_-]{1,}$/.test(taxonId)) return true;
  if (/^[A-Z][A-Za-z0-9]*[_-][A-Za-z0-9_-]+$/.test(taxonId)) return true;
  if (/^[A-Z]\d+[A-Za-z0-9_]*$/.test(taxonId)) return true;
  return false;
}

export interface EntityLinkerContext {
  knownNodeIds?: ReadonlySet<string>;
  knownLeafIds?: ReadonlySet<string>;
  knownRuleIds?: ReadonlySet<string>;
}

export function classifyEntityId(
  candidate: string,
  ctx?: EntityLinkerContext,
): EntityLinkKind | null {
  const clean = candidate.trim();
  if (!clean) return null;

  if (ctx?.knownLeafIds?.has(clean)) {
    return "leaf";
  }
  if (ctx?.knownNodeIds?.has(clean)) {
    return "node";
  }
  if (ctx?.knownRuleIds?.has(clean)) {
    return "rule";
  }

  for (const { re, kind } of STRUCTURED_ID_PATTERNS) {
    if (re.test(clean)) return kind;
  }
  return null;
}

/**
 * Tokenize prose into plain text and guarded clickable entity matches.
 * Safely skips bare lowercase words (such as English concept glosses "water", "one", "in", "not").
 */
export function tokenizeGuardedEntities(
  prose: string,
  ctx?: EntityLinkerContext,
): ProseToken[] {
  if (!prose) return [];

  const codedTaxa = new Set<string>();
  if (ctx?.knownLeafIds) {
    for (const id of ctx.knownLeafIds) {
      if (isCodedTaxonId(id)) codedTaxa.add(id);
    }
  }
  if (ctx?.knownNodeIds) {
    for (const id of ctx.knownNodeIds) {
      if (isCodedTaxonId(id)) codedTaxa.add(id);
    }
  }

  // Matches:
  // 1) Backticked span: `...`
  // 2) @-mention: @Root, @N02, @L01, @Taxon_Name
  // 3) Bare unambiguous structured IDs or coded taxon IDs on word boundaries
  const pattern =
    /(`[^`\n]{1,48}`)|(@[A-Za-z][A-Za-z0-9_-]{0,31})|\b(Root|N\d+|R\d+|cg\d+|b\d+|s\d+|mp\d+|e\d+|pr\d+|arch\d+|[A-Z][A-Z0-9_-]{1,23})\b/g;

  const tokens: ProseToken[] = [];
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = pattern.exec(prose)) !== null) {
    const full = match[0];
    const start = match.index;
    let entity: EntityLinkMatch | null = null;

    if (match[1]) {
      // Backticked span: allow any known node/leaf/rule or structured ID
      const inner = match[1].slice(1, -1).trim();
      const kind = classifyEntityId(inner, ctx);
      if (kind) {
        entity = { id: inner, kind, raw: full };
      }
    } else if (match[2]) {
      // @-mention
      const inner = match[2].slice(1);
      const kind = classifyEntityId(inner, ctx);
      if (kind) {
        entity = { id: inner, kind, raw: full };
      }
    } else if (match[3]) {
      // Bare token: strictly structured IDs OR explicitly known coded taxon IDs
      const inner = match[3];
      let matchedStructured = false;
      for (const { re, kind } of STRUCTURED_ID_PATTERNS) {
        if (re.test(inner)) {
          entity = { id: inner, kind, raw: full };
          matchedStructured = true;
          break;
        }
      }
      if (!matchedStructured && codedTaxa.has(inner)) {
        const kind = ctx?.knownLeafIds?.has(inner) ? "leaf" : "node";
        entity = { id: inner, kind, raw: full };
      }
    }

    if (entity) {
      if (start > lastIndex) {
        tokens.push({ type: "text", text: prose.slice(lastIndex, start) });
      }
      tokens.push({ type: "entity", text: entity.id, entity });
      lastIndex = start + full.length;
    }
  }

  if (lastIndex < prose.length) {
    tokens.push({ type: "text", text: prose.slice(lastIndex) });
  }

  return tokens;
}
