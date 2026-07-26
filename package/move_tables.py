"""Reference move tables: a small library of canonical dance moves used by a
chart. Each move is encoded as a ProtoGCN embedding plus some metadata
(rough tempo / amplitude / suggested name).

Multiple sequences of the same move can be merged into one MoveTable entry by
averaging their normalized embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .lib.protogcn_model import ProtoGCN
from .lib.dataset import preprocess_for_model, normalize_skeleton


@dataclass
class MoveTable:
    """One canonical move entry, possibly built from multiple examples."""

    name: str
    embed_dim: int
    in_channels: int
    proto_embeddings: np.ndarray  # (k, embed_dim) float32, L2 normalized
    source_count: int = 0
    description: str = ""

    def best_similarity(self, query: np.ndarray) -> float:
        """Max cosine similarity across this move's prototypes."""
        if self.proto_embeddings.shape[0] == 0:
            return 0.0
        q = np.asarray(query, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-8)
        return float((self.proto_embeddings @ q).max())

    def average_similarity(self, query: np.ndarray) -> float:
        if self.proto_embeddings.shape[0] == 0:
            return 0.0
        q = np.asarray(query, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-8)
        return float((self.proto_embeddings @ q).mean())


class MoveLibrary:
    """Collection of MoveTable entries.

    Disk format: a single .npz per move under a directory named
    ``<move_name>.movetab.npz``.
    """

    EXTENSION = ".movetab.npz"

    def __init__(self) -> None:
        self.moves: Dict[str, MoveTable] = {}

    def add_move(self,
                 name: str,
                 sequence: np.ndarray,
                 model: ProtoGCN,
                 target_len: int = 60,
                 description: str = "") -> None:
        """Extract one ProtoGCN embedding from a sequence and add it."""
        sample = preprocess_for_model(sequence, target_len=target_len,
                                        in_channels=model.in_channels if hasattr(model, "in_channels") else 2)
        # NOTE: ProtoGCN doesn't store in_channels as attribute in our refactored
        # lib so default to 2; the chart module will pass it explicitly.
        emb = model.embed(sample[None, ...])[0]  # (D,)
        if name in self.moves:
            existing = self.moves[name]
            combined = np.concatenate([existing.proto_embeddings, emb[None]], axis=0)
            norms = np.linalg.norm(combined, axis=1, keepdims=True) + 1e-8
            combined = (combined / norms).astype(np.float32)
            existing.proto_embeddings = combined
            existing.source_count += 1
        else:
            self.moves[name] = MoveTable(
                name=name,
                embed_dim=int(emb.shape[0]),
                in_channels=2,
                proto_embeddings=(emb[None] / (np.linalg.norm(emb) + 1e-8)).astype(np.float32),
                source_count=1,
                description=description,
            )

    def list_moves(self) -> List[str]:
        return list(self.moves.keys())

    def match(self, query: np.ndarray, strategy: str = "best") -> List[tuple]:
        results = []
        for name, mt in self.moves.items():
            if strategy == "average":
                score = mt.average_similarity(query)
            else:
                score = mt.best_similarity(query)
            results.append((name, score))
        results.sort(key=lambda pair: pair[1], reverse=True)
        return results

    # --- Persistence -----------------------------------------------------

    def save(self, directory: str) -> None:
        import os
        os.makedirs(directory, exist_ok=True)
        for name, m in self.moves.items():
            path = os.path.join(directory, name + self.EXTENSION)
            np.savez(
                path,
                embeddings=m.proto_embeddings.astype(np.float32),
                embed_dim=int(m.embed_dim),
                in_channels=int(m.in_channels),
                source_count=int(m.source_count),
                description=str(m.description),
            )

    def load(self, directory: str) -> None:
        import os
        if not os.path.exists(directory):
            return
        for fn in os.listdir(directory):
            if not fn.endswith(self.EXTENSION):
                continue
            name = fn[: -len(self.EXTENSION)]
            data = np.load(os.path.join(directory, fn), allow_pickle=True)
            self.moves[name] = MoveTable(
                name=name,
                embed_dim=int(data["embed_dim"]),
                in_channels=int(data["in_channels"]),
                proto_embeddings=data["embeddings"].astype(np.float32),
                source_count=int(data["source_count"]),
                description=str(data["description"]) if "description" in data.files else "",
            )


def load_move_library(directory: str) -> MoveLibrary:
    lib = MoveLibrary()
    lib.load(directory)
    return lib


def build_move_table_from_reference_sequence(
    name: str,
    sequence: np.ndarray,
    model: ProtoGCN,
    target_len: int = 60,
    description: str = "",
) -> MoveTable:
    """Convenience: build a single-sample MoveTable."""
    sample = preprocess_for_model(sequence, target_len=target_len,
                                   in_channels=2)
    emb = model.embed(sample[None, ...])[0]
    return MoveTable(
        name=name,
        embed_dim=int(emb.shape[0]),
        in_channels=2,
        proto_embeddings=(emb[None] / (np.linalg.norm(emb) + 1e-8)).astype(np.float32),
        source_count=1,
        description=description,
    )
