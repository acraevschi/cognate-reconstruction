"""Focused behavioral tests for ProtoInventoryAssembler tie-retention guards."""

from __future__ import annotations

import pytest

from cognate_reconstruction.traversal.assembler import ProtoInventoryAssembler


def test_assembler_rejects_invalid_tied_confidence_threshold() -> None:
    with pytest.raises(ValueError, match="tied_confidence_threshold"):
        ProtoInventoryAssembler(tied_confidence_threshold=0.0)
    with pytest.raises(ValueError, match="tied_confidence_threshold"):
        ProtoInventoryAssembler(tied_confidence_threshold=1.1)
