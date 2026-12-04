"""LexStat-backed language-distance calculation and tree induction."""

from __future__ import annotations

import math
from typing import Literal

from cognate_reconstruction.ingestion.tree_normalization import to_newick
from cognate_reconstruction.schemas.ingestion import DistanceMatrix, TreeArtifact, TreeOrigin
from cognate_reconstruction.schemas.lexicon import LanguageLexicon
from cognate_reconstruction.tree import TreeNode, parse_newick

_NULL_TOKENS = frozenset({"Ø", "∅"})
_MAX_PAIRWISE_DISTANCE = 1.0


def _sca_usable_tokens(
    segments: tuple[str, ...],
    cache: dict[str, bool],
) -> tuple[str, ...]:
    """Filter out null/gap spellings and tokens unrecognized by LingPy SCA."""
    from lingpy.sequence.sound_classes import tokens2class  # type: ignore[import-untyped]

    usable: list[str] = []
    for token in segments:
        if not token or token in _NULL_TOKENS:
            continue
        recognized = cache.get(token)
        if recognized is None:
            try:
                classes = tokens2class([token], "sca", cldf=True)
                recognized = bool(classes) and any(cls != "0" for cls in classes)
            except Exception:
                recognized = False
            cache[token] = recognized
        if recognized:
            usable.append(token)
    return tuple(usable)


def _lexstat_rows(
    lexicons: tuple[LanguageLexicon, ...],
) -> tuple[dict[int, list[object]], set[str]]:
    rows: dict[int, list[object]] = {
        0: ["doculect", "concept", "ipa", "tokens", "cogid"]
    }
    index = 1
    cognate_ids: dict[tuple[str, object], int] = {}
    sca_cache: dict[str, bool] = {}
    populated_taxa: set[str] = set()
    for lexicon in lexicons:
        for form in lexicon.forms:
            tokens = _sca_usable_tokens(form.phonetic_segments, sca_cache)
            if not tokens:
                continue
            # LexStat accepts one whole-form cognate ID per row. Use source
            # cognacy only when it is unambiguous; partial and alternative
            # memberships are retained in the payload but are not silently
            # weighted in this exploratory fallback.
            if form.cognate_set_id is not None:
                cognate_key: tuple[str, object] = ("explicit", form.cognate_set_id)
            else:
                cognate_key = ("fallback", (form.concept_id, tokens))
            cogid = cognate_ids.setdefault(cognate_key, len(cognate_ids) + 1)
            rows[index] = [
                lexicon.variety_id,
                form.concept_id,
                "".join(tokens),
                list(tokens),
                cogid,
            ]
            populated_taxa.add(lexicon.variety_id)
            index += 1
    return rows, populated_taxa


def _clamp_negative_branch_lengths(node: TreeNode) -> None:
    """Neighbor-Joining can emit tiny negative branch lengths on non-additive distances."""
    if node.branch_length is not None and node.branch_length < 0.0:
        node.branch_length = 0.0
    for child in node.children:
        _clamp_negative_branch_lengths(child)


def induce_tree(
    lexicons: tuple[LanguageLexicon, ...],
    *,
    method: Literal["neighbor", "upgma"] = "neighbor",
) -> TreeArtifact:
    """Infer a Newick tree using LexStat cognate distances and NJ/UPGMA."""
    if len(lexicons) < 2:
        raise ValueError("tree induction requires at least two lexicons")
    if any(not lexicon.forms for lexicon in lexicons):
        raise ValueError("tree induction requires at least one form per lexicon")

    from lingpy import LexStat  # type: ignore[import-untyped]
    from lingpy.algorithm.clustering import matrix2tree  # type: ignore[import-untyped]
    from lingpy.util import combinations2, identity  # type: ignore[import-untyped]

    taxa = tuple(sorted(lexicon.variety_id for lexicon in lexicons))
    if len(set(taxa)) != len(taxa):
        raise ValueError("tree induction requires unique lexicon variety IDs")

    rows, populated_taxa = _lexstat_rows(lexicons)
    pair_distances: dict[tuple[str, str], float] = {}
    if len(populated_taxa) >= 2:
        lexstat = LexStat(rows)
        lexstat_taxa = [str(taxon) for taxon in lexstat.cols]
        for (tax_a, tax_b), distances in zip(
            combinations2(lexstat_taxa),
            lexstat._get_distances("sca", "overlap", 0.5, 0.3, -2, identity, True),
            strict=True,
        ):
            valid = [
                float(value)
                for value in distances
                if math.isfinite(float(value)) and float(value) >= 0.0
            ]
            distance = (
                sum(valid) / len(valid)
                if valid
                else _MAX_PAIRWISE_DISTANCE
            )
            pair_distances[(tax_a, tax_b)] = distance
            pair_distances[(tax_b, tax_a)] = distance

    values = tuple(
        tuple(
            0.0
            if i == j
            else pair_distances.get((tax_a, tax_b), _MAX_PAIRWISE_DISTANCE)
            for j, tax_b in enumerate(taxa)
        )
        for i, tax_a in enumerate(taxa)
    )
    distance_matrix = DistanceMatrix(taxa=taxa, values=values, method="lexstat-sca")
    # Dataset-scoped variety IDs commonly contain ``:``, which Newick treats as
    # the branch-length separator. Build with safe temporary labels, then restore
    # the exact IDs through our quoting-aware serializer.
    safe_taxa = [f"taxon_{index}" for index in range(len(taxa))]
    original_by_safe = dict(zip(safe_taxa, taxa, strict=True))
    tree = matrix2tree(
        [list(row) for row in values],
        safe_taxa,
        tree_calc=method,
    )
    raw_newick = str(tree).strip()
    if not raw_newick.endswith(";"):
        raw_newick += ";"
    root = parse_newick(raw_newick)
    _clamp_negative_branch_lengths(root)
    for leaf in root.get_leaves():
        if leaf.label is None or leaf.label not in original_by_safe:
            raise ValueError(f"tree induction returned unknown taxon {leaf.label!r}")
        leaf.label = original_by_safe[leaf.label]
    newick = to_newick(root)
    return TreeArtifact(
        newick=newick,
        origin=TreeOrigin.INDUCED,
        leaf_variety_ids=taxa,
        induction_method=method,
        distance_matrix=distance_matrix,
    )
