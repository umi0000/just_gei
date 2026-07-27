"""Deterministic motion embeddings and prototype-based action matching.

The public ``ProtoGCN`` name is retained for compatibility with the rest of
the project.  Its v3 encoder uses temporal pose, velocity and displacement
features instead of the former untrained random ST-GCN global average, which
could not distinguish actions reliably.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Graph construction (single-body 33-landmark MediaPipe Pose).
# ---------------------------------------------------------------------------

# See skeleton_extractor.py for the original list of physical edges.
POSE_EDGES: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]
NUM_JOINTS = 33
DEFAULT_MODEL_SEED = 20240724
ENCODER_VERSION = "motion-descriptor-v3"

DEFAULT_TEMPORAL_BINS = 12


def build_adjacency(num_joints: int = NUM_JOINTS,
                    edges: List[Tuple[int, int]] = POSE_EDGES,
                    self_loop: bool = True,
                    normalized: bool = True) -> torch.Tensor:
    """Build a spatial adjacency matrix A of shape (num_joints, num_joints).

    The matrix is symmetric: each undirected edge contributes both directions.
    Returns a torch float32 tensor.
    """
    A = torch.zeros(num_joints, num_joints, dtype=torch.float32)
    for a, b in edges:
        A[a, b] = 1.0
        A[b, a] = 1.0
    if self_loop:
        for i in range(num_joints):
            A[i, i] = 1.0
    if normalized:
        # Symmetric Laplacian-like normalization: D^(-1/2) A D^(-1/2).
        deg = A.sum(dim=1)
        deg_inv_sqrt = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
        D_inv_sqrt = torch.diag(deg_inv_sqrt)
        A = D_inv_sqrt @ A @ D_inv_sqrt
    return A


# ---------------------------------------------------------------------------
# Spatio-Temporal Graph Convolution block.
# ---------------------------------------------------------------------------


class STGCNBlock(nn.Module):
    """A single spatial-temporal graph convolution block.

    Spatial mixing is implemented via adjacency multiplication;
    temporal mixing is implemented via 1-D temporal convolutions along
    the frame axis.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 5, stride: int = 1, dropout: float = 0.1):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.tcn = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size,
                             stride=stride, padding=padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride)
        else:
            self.residual = nn.Identity()

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, V) – channels per (time, joint)
        # Spatial graph convolution: for every (b, t) mix joints by A.
        # out[b, c, t, m] = sum_n A[m, n] * x[b, c, t, n] -> (B, C, T, V)
        At = A.to(x.dtype).t().contiguous()  # (V, V)
        spatial = torch.einsum("nm,bctn->bctm", At, x)  # (B, C, T, V)

        # Temporal conv applied independently to each (b, t, v) slice.  We reshape
        # so that the Conv1d input has shape (B*V, C, T): each joint's per-time
        # feature becomes an independent "channel batch".
        B, C, T, V = spatial.shape
        per_joint = spatial.permute(0, 3, 1, 2).reshape(B * V, C, T)  # (B*V, C, T)
        # Conv1d expects (N, C_in, L); we apply the temporal conv per joint.
        out = self.tcn(per_joint)             # (B*V, C_out, T')
        out = self.bn(out)
        out = self.act(out)
        out = self.drop(out)
        res = self.residual(per_joint)         # (B*V, C_out, T')
        merged = (out + res).reshape(B, V, out.shape[1], out.shape[2])
        # Restore to (B, C_out, T, V).
        out_full = merged.permute(0, 2, 3, 1).contiguous()  # (B, C_out, T, V)
        return out_full


# ---------------------------------------------------------------------------
# ProtoGCN backbone.
# ---------------------------------------------------------------------------


class ProtoGCN(nn.Module):
    """Deterministic motion encoder used by the prototype classifier.

    Earlier versions used an untrained random ST-GCN and globally averaged its
    output.  That representation collapsed unrelated actions to cosine values
    near 1.0.  This encoder instead preserves three directly useful signals:
    temporal pose shape, per-bin velocity and start-to-end displacement.  A
    seeded random projection keeps the public embedding size configurable while
    preserving distances between these motion descriptors.

    Parameters
    ----------
    in_channels : int
        Coordinate dimension per joint (3 for x, y, visibility).
    embed_dim : int
        Output embedding dimensionality. Each action prototype has this size.
    num_joints : int
        Number of joints (33 for MediaPipe Pose).
    hidden_channels : tuple of int
        Hidden channel sizes per STGCN block.
    """

    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 128,
        num_joints: int = NUM_JOINTS,
        hidden_channels: Tuple[int, ...] = (32, 64, 64),
        seed: int = DEFAULT_MODEL_SEED,
        temporal_bins: int = DEFAULT_TEMPORAL_BINS,
    ) -> None:
        super().__init__()
        del hidden_channels  # retained in the signature for source compatibility
        self.in_channels = int(in_channels)
        self.num_joints = num_joints
        self.embed_dim = int(embed_dim)
        self.seed = int(seed)
        self.temporal_bins = int(temporal_bins)
        self.encoder_version = ENCODER_VERSION
        self.register_buffer("adjacency", build_adjacency(num_joints))

        raw_dim = self.num_joints * self.in_channels * (2 * self.temporal_bins)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            projection = torch.randn(raw_dim, self.embed_dim, dtype=torch.float32)
            projection /= max(raw_dim, 1) ** 0.5
        self.register_buffer("projection", projection)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Skeleton sequence of shape (B, T, V, C).

        Returns
        -------
        embedding : torch.Tensor, shape (B, embed_dim)
            L2-normalized descriptor of the sequence.
        """
        if x.dim() != 4:
            raise ValueError(f"Expected (B,T,V,C), got shape {tuple(x.shape)}")
        if x.shape[2] != self.num_joints or x.shape[3] != self.in_channels:
            raise ValueError(
                f"Expected V={self.num_joints}, C={self.in_channels}; got {tuple(x.shape)}"
            )
        batch = x.shape[0]
        channels = self.num_joints * self.in_channels
        flattened = x.reshape(batch, x.shape[1], channels).transpose(1, 2)
        sampled = F.interpolate(
            flattened,
            size=self.temporal_bins,
            mode="linear",
            align_corners=True,
        ).transpose(1, 2)

        centered = sampled - sampled.mean(dim=1, keepdim=True)
        velocity = sampled[:, 1:] - sampled[:, :-1]
        displacement = sampled[:, -1] - sampled[:, 0]

        def normalized_block(value: torch.Tensor) -> torch.Tensor:
            value = value.flatten(start_dim=1)
            return F.normalize(value, p=2, dim=1)

        descriptor = torch.cat(
            [
                normalized_block(centered),
                normalized_block(velocity),
                normalized_block(displacement),
            ],
            dim=1,
        )
        emb = descriptor @ self.projection.to(descriptor.dtype)
        emb = F.normalize(emb, p=2, dim=1)
        return emb

    @torch.no_grad()
    def embed(self, x: np.ndarray, device: Optional[torch.device] = None) -> np.ndarray:
        """Convenience: numpy in, numpy out (B, embed_dim)."""
        self.eval()
        device = device or self.projection.device
        t = torch.from_numpy(np.ascontiguousarray(x)).float().to(device)
        emb = self.forward(t)
        return emb.cpu().numpy()


# ---------------------------------------------------------------------------
# Prototype container: one or more prototypes per action.
# ---------------------------------------------------------------------------


@dataclass
class ActionPrototype:
    """Stored prototype(s) for a single action class.

    Attributes
    ----------
    name : str
        Action name.
    embeddings : np.ndarray, shape (k, embed_dim)
        One or more prototype vectors (e.g., k=k-means clusters, or one per
        labeled example). All rows are L2-normalized.
    metadata : dict
        Extra information from training (e.g., number of labeled samples, fps).
    """

    name: str
    embeddings: np.ndarray = field(default_factory=lambda: np.empty((0, 1), dtype=np.float32))
    metadata: dict = field(default_factory=dict)

    def best_similarity(self, query: np.ndarray) -> float:
        """Cosine similarity of a single query (D,) to nearest prototype."""
        if self.embeddings.shape[0] == 0:
            return 0.0
        query = np.asarray(query, dtype=np.float32)
        q_norm = query / (np.linalg.norm(query) + 1e-8)
        sims = self.embeddings @ q_norm  # (k,) cosine sim (rows are unit)
        return float(sims.max())

    def average_similarity(self, query: np.ndarray) -> float:
        """Average cosine similarity to all prototypes (k > 1 case)."""
        if self.embeddings.shape[0] == 0:
            return 0.0
        query = np.asarray(query, dtype=np.float32)
        q_norm = query / (np.linalg.norm(query) + 1e-8)
        sims = self.embeddings @ q_norm
        return float(sims.mean())


# ---------------------------------------------------------------------------
# Prototype library: a serializable collection of ActionPrototypes.
# ---------------------------------------------------------------------------


class PrototypeLibrary:
    """In-memory + on-disk store of :class:`ActionPrototype` instances.

    Disk format: a single .npz file per action named ``<name>.proto.npz``
    with:
      - embeddings : (k, embed_dim) float32
      - metadata   : pickled dict
    """

    EXTENSION = ".proto.npz"

    def __init__(self) -> None:
        self.actions: Dict[str, ActionPrototype] = {}

    # ------------------------------------------------------------------
    # Basic operations.
    # ------------------------------------------------------------------

    def add(self, action: str, embeddings: np.ndarray, metadata: Optional[dict] = None) -> None:
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings[None, :]
        # Normalize rows.
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
        embeddings = embeddings / norms
        self.actions[action] = ActionPrototype(name=action, embeddings=embeddings,
                                               metadata=metadata or {})

    def remove(self, action: str) -> None:
        self.actions.pop(action, None)

    def list_actions(self) -> List[str]:
        return list(self.actions.keys())

    def match(self, query: np.ndarray, strategy: str = "best") -> List[Tuple[str, float]]:
        """Return sorted list of (action_name, similarity) for a query.

        Parameters
        ----------
        query : np.ndarray, shape (embed_dim,)
            L2-normalized query embedding.
        strategy : str
            'best' uses max similarity across prototypes within an action,
            'average' uses the mean similarity.
        Returns sorted list best-first.
        """
        results: List[Tuple[str, float]] = []
        for name, proto in self.actions.items():
            if strategy == "average":
                score = proto.average_similarity(query)
            else:
                score = proto.best_similarity(query)
            results.append((name, score))
        results.sort(key=lambda pair: pair[1], reverse=True)
        return results

    # ------------------------------------------------------------------
    # Persistence.
    # ------------------------------------------------------------------

    def save(self, directory: str) -> None:
        import os
        import pickle
        os.makedirs(directory, exist_ok=True)
        # remove any stale .proto.npz files for actions no longer present
        for fn in os.listdir(directory):
            if fn.endswith(self.EXTENSION):
                name = fn[: -len(self.EXTENSION)]
                if name not in self.actions:
                    os.remove(os.path.join(directory, fn))
        for name, proto in self.actions.items():
            path = os.path.join(directory, name + self.EXTENSION)
            np.savez(
                path,
                embeddings=proto.embeddings.astype(np.float32),
                metadata=np.array(pickle.dumps(proto.metadata), dtype=object),
            )

    def load(self, directory: str) -> None:
        import os
        import pickle
        if not os.path.exists(directory):
            return
        for fn in os.listdir(directory):
            if not fn.endswith(self.EXTENSION):
                continue
            name = fn[: -len(self.EXTENSION)]
            path = os.path.join(directory, fn)
            data = np.load(path, allow_pickle=True)
            embs = data["embeddings"].astype(np.float32)
            metadata = pickle.loads(data["metadata"].item()) if data["metadata"].dtype == object else {}
            self.actions[name] = ActionPrototype(name=name, embeddings=embs, metadata=metadata)
