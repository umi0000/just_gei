"""Versioned reference move library shared by training, charting and play."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .lib.dataset import mirror_preprocessed_sequence, preprocess_for_model
from .lib.protogcn_model import (
    DEFAULT_MODEL_SEED,
    ENCODER_VERSION,
    ProtoGCN,
)


LIBRARY_FORMAT_VERSION = 2
DEFAULT_TARGET_LEN = 60
DEFAULT_MATCH_THRESHOLD = 0.78


@dataclass
class MoveTable:
    """One canonical move, including embeddings and rebuildable references."""

    name: str
    embed_dim: int
    in_channels: int
    proto_embeddings: np.ndarray
    source_count: int = 0
    description: str = ""
    target_len: int = DEFAULT_TARGET_LEN
    model_seed: int = DEFAULT_MODEL_SEED
    encoder_version: str = ENCODER_VERSION
    prototype_sequences: np.ndarray = field(
        default_factory=lambda: np.empty((0, DEFAULT_TARGET_LEN, 33, 2), dtype=np.float32)
    )
    source_durations_sec: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.float32)
    )
    source_durations_beats: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.float32)
    )
    match_threshold: float = DEFAULT_MATCH_THRESHOLD

    @property
    def duration_sec(self) -> float:
        if self.source_durations_sec.size:
            return float(np.median(self.source_durations_sec))
        return self.target_len / 30.0

    @property
    def duration_beats(self) -> float:
        if self.source_durations_beats.size:
            return float(np.median(self.source_durations_beats))
        return 0.0

    def similarities(self, query: np.ndarray) -> np.ndarray:
        """Cosine similarities for one or more query orientations."""
        if self.proto_embeddings.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)
        queries = np.asarray(query, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries[None, :]
        if queries.shape[1] != self.embed_dim:
            raise ValueError(
                f"Move '{self.name}' expects embedding dimension {self.embed_dim}, "
                f"got {queries.shape[1]}"
            )
        queries = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-8)
        return self.proto_embeddings @ queries.T

    def best_similarity(self, query: np.ndarray) -> float:
        sims = self.similarities(query)
        return float(np.clip(sims.max(), 0.0, 1.0)) if sims.size else 0.0

    def best_match_indices(self, query: np.ndarray) -> tuple[int, int, float]:
        sims = self.similarities(query)
        if not sims.size:
            return -1, -1, 0.0
        proto_idx, query_idx = np.unravel_index(int(np.argmax(sims)), sims.shape)
        return int(proto_idx), int(query_idx), float(np.clip(sims[proto_idx, query_idx], 0.0, 1.0))

    def average_similarity(self, query: np.ndarray) -> float:
        sims = self.similarities(query)
        return float(np.clip(sims.mean(), 0.0, 1.0)) if sims.size else 0.0


def embed_sequence_variants(
    sequence: np.ndarray,
    model: ProtoGCN,
    target_len: int,
    in_channels: int,
    mirror: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return preprocessed original and optionally mirrored embeddings."""
    sample = preprocess_for_model(sequence, target_len=target_len, in_channels=in_channels)
    if mirror:
        mirrored = mirror_preprocessed_sequence(sample)
        variants = np.stack([sample, mirrored], axis=0)
    else:
        variants = sample[None, ...]
    return variants, model.embed(variants)


class MoveLibrary:
    """Collection of moves with one encoder configuration for the whole library."""

    EXTENSION = ".movetab.npz"
    MANIFEST = "move_library.json"

    def __init__(
        self,
        target_len: int = DEFAULT_TARGET_LEN,
        in_channels: int = 2,
        embed_dim: int = 128,
        model_seed: int = DEFAULT_MODEL_SEED,
        encoder_version: str = ENCODER_VERSION,
    ) -> None:
        self.moves: Dict[str, MoveTable] = {}
        self.target_len = int(target_len)
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.model_seed = int(model_seed)
        self.encoder_version = str(encoder_version)
        self.format_version = LIBRARY_FORMAT_VERSION
        self.legacy = False

    def create_model(self) -> ProtoGCN:
        if self.legacy:
            raise ValueError(
                "Legacy move library has no encoder seed/version. Retrain it with "
                "train_moves.py --override before creating charts or playing."
            )
        if self.encoder_version != ENCODER_VERSION:
            raise ValueError(
                f"Move library encoder '{self.encoder_version}' is incompatible with "
                f"this code ('{ENCODER_VERSION}'). Retrain the library."
            )
        return ProtoGCN(
            in_channels=self.in_channels,
            embed_dim=self.embed_dim,
            seed=self.model_seed,
        )

    def validate_model(self, model: ProtoGCN) -> None:
        if self.legacy:
            raise ValueError(
                "Legacy move library cannot be scored reliably; retrain it with --override."
            )
        actual = (
            getattr(model, "in_channels", None),
            getattr(model, "embed_dim", None),
            getattr(model, "seed", None),
            getattr(model, "encoder_version", None),
        )
        expected = (
            self.in_channels,
            self.embed_dim,
            self.model_seed,
            self.encoder_version,
        )
        if actual != expected:
            raise ValueError(f"Encoder config mismatch: library={expected}, model={actual}")

    def add_move(
        self,
        name: str,
        sequence: np.ndarray,
        model: ProtoGCN,
        target_len: Optional[int] = None,
        description: str = "",
        source_fps: float = 30.0,
        source_duration_sec: Optional[float] = None,
        source_duration_beats: Optional[float] = None,
        match_threshold: Optional[float] = None,
    ) -> None:
        """Preprocess, embed and retain one labeled reference sequence."""
        if self.legacy:
            raise ValueError("Cannot append to a legacy library; retrain with --override.")
        self.validate_model(model)
        target_len = self.target_len if target_len is None else int(target_len)
        if target_len != self.target_len:
            raise ValueError(
                f"target_len {target_len} does not match library target_len {self.target_len}"
            )
        sample = preprocess_for_model(
            sequence, target_len=self.target_len, in_channels=self.in_channels
        )
        emb = model.embed(sample[None, ...])[0]
        duration = (
            float(source_duration_sec)
            if source_duration_sec is not None
            else len(sequence) / max(float(source_fps), 1e-6)
        )
        duration_beats = (
            np.asarray([], dtype=np.float32)
            if source_duration_beats is None
            else np.asarray([float(source_duration_beats)], dtype=np.float32)
        )

        if name in self.moves:
            move = self.moves[name]
            move.proto_embeddings = np.concatenate(
                [move.proto_embeddings, emb[None]], axis=0
            ).astype(np.float32)
            move.prototype_sequences = np.concatenate(
                [move.prototype_sequences, sample[None]], axis=0
            ).astype(np.float32)
            move.source_durations_sec = np.append(
                move.source_durations_sec, np.float32(duration)
            )
            if source_duration_beats is not None:
                move.source_durations_beats = np.append(
                    move.source_durations_beats, np.float32(source_duration_beats)
                )
            move.source_count += 1
            if description:
                move.description = description
            if match_threshold is not None:
                move.match_threshold = float(match_threshold)
        else:
            self.moves[name] = MoveTable(
                name=name,
                embed_dim=self.embed_dim,
                in_channels=self.in_channels,
                proto_embeddings=emb[None].astype(np.float32),
                source_count=1,
                description=description,
                target_len=self.target_len,
                model_seed=self.model_seed,
                encoder_version=self.encoder_version,
                prototype_sequences=sample[None].astype(np.float32),
                source_durations_sec=np.asarray([duration], dtype=np.float32),
                source_durations_beats=duration_beats,
                match_threshold=float(
                    DEFAULT_MATCH_THRESHOLD if match_threshold is None else match_threshold
                ),
            )

    def calibrate_match_threshold(
        self,
        name: str,
        negative_sequences: Sequence[np.ndarray],
        model: ProtoGCN,
        base_threshold: float = DEFAULT_MATCH_THRESHOLD,
        margin: float = 0.03,
    ) -> float:
        """Raise a move threshold above similarities observed on background clips."""
        move = self.moves[name]
        negative_scores = []
        for sequence in negative_sequences:
            if len(sequence) < 5:
                continue
            _, embeddings = embed_sequence_variants(
                sequence, model, self.target_len, self.in_channels
            )
            negative_scores.append(move.best_similarity(embeddings))
        if negative_scores:
            background_ceiling = float(np.quantile(negative_scores, 0.98))
            threshold = min(0.995, max(float(base_threshold), background_ceiling + margin))
        else:
            threshold = float(base_threshold)
        move.match_threshold = threshold
        return threshold

    def list_moves(self) -> List[str]:
        return list(self.moves.keys())

    def match(self, query: np.ndarray, strategy: str = "best") -> List[tuple[str, float]]:
        results = []
        for name, move in self.moves.items():
            score = (
                move.average_similarity(query)
                if strategy == "average"
                else move.best_similarity(query)
            )
            results.append((name, score))
        results.sort(key=lambda pair: pair[1], reverse=True)
        return results

    def save(self, directory: str) -> None:
        if self.legacy:
            raise ValueError("Refusing to save a legacy library as v2 without retraining.")
        os.makedirs(directory, exist_ok=True)
        manifest = {
            "format": "just_dance_like.move_library.v2",
            "format_version": self.format_version,
            "target_len": self.target_len,
            "in_channels": self.in_channels,
            "embed_dim": self.embed_dim,
            "model_seed": self.model_seed,
            "encoder_version": self.encoder_version,
        }
        with open(os.path.join(directory, self.MANIFEST), "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)

        active_files = {name + self.EXTENSION for name in self.moves}
        for filename in os.listdir(directory):
            if filename.endswith(self.EXTENSION) and filename not in active_files:
                os.remove(os.path.join(directory, filename))
        for name, move in self.moves.items():
            np.savez(
                os.path.join(directory, name + self.EXTENSION),
                embeddings=move.proto_embeddings.astype(np.float32),
                embed_dim=int(move.embed_dim),
                in_channels=int(move.in_channels),
                source_count=int(move.source_count),
                description=str(move.description),
                target_len=int(move.target_len),
                model_seed=int(move.model_seed),
                encoder_version=str(move.encoder_version),
                prototype_sequences=move.prototype_sequences.astype(np.float32),
                source_durations_sec=move.source_durations_sec.astype(np.float32),
                source_durations_beats=move.source_durations_beats.astype(np.float32),
                match_threshold=float(move.match_threshold),
            )

    def load(self, directory: str) -> None:
        self.moves.clear()
        if not os.path.exists(directory):
            return
        manifest_path = os.path.join(directory, self.MANIFEST)
        if os.path.exists(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            if int(manifest.get("format_version", 0)) != LIBRARY_FORMAT_VERSION:
                raise ValueError(f"Unsupported move library manifest: {manifest_path}")
            self.format_version = int(manifest["format_version"])
            self.target_len = int(manifest["target_len"])
            self.in_channels = int(manifest["in_channels"])
            self.embed_dim = int(manifest["embed_dim"])
            self.model_seed = int(manifest["model_seed"])
            self.encoder_version = str(manifest["encoder_version"])
            self.legacy = False
        else:
            self.legacy = any(
                filename.endswith(self.EXTENSION) for filename in os.listdir(directory)
            )

        for filename in sorted(os.listdir(directory)):
            if not filename.endswith(self.EXTENSION):
                continue
            name = filename[: -len(self.EXTENSION)]
            data = np.load(os.path.join(directory, filename), allow_pickle=True)
            embed_dim = int(data["embed_dim"])
            in_channels = int(data["in_channels"])
            target_len = int(data["target_len"]) if "target_len" in data.files else self.target_len
            model_seed = int(data["model_seed"]) if "model_seed" in data.files else self.model_seed
            encoder_version = (
                str(data["encoder_version"])
                if "encoder_version" in data.files
                else "legacy-random-v1"
            )
            if not self.legacy:
                file_config = (target_len, in_channels, embed_dim, model_seed, encoder_version)
                library_config = (
                    self.target_len,
                    self.in_channels,
                    self.embed_dim,
                    self.model_seed,
                    self.encoder_version,
                )
                if file_config != library_config:
                    raise ValueError(
                        f"Move file '{filename}' config {file_config} does not match "
                        f"library manifest {library_config}"
                    )
            sequences = (
                data["prototype_sequences"].astype(np.float32)
                if "prototype_sequences" in data.files
                else np.empty((0, target_len, 33, in_channels), dtype=np.float32)
            )
            durations = (
                data["source_durations_sec"].astype(np.float32)
                if "source_durations_sec" in data.files
                else np.empty((0,), dtype=np.float32)
            )
            durations_beats = (
                data["source_durations_beats"].astype(np.float32)
                if "source_durations_beats" in data.files
                else np.empty((0,), dtype=np.float32)
            )
            self.moves[name] = MoveTable(
                name=name,
                embed_dim=embed_dim,
                in_channels=in_channels,
                proto_embeddings=data["embeddings"].astype(np.float32),
                source_count=int(data["source_count"]),
                description=str(data["description"]) if "description" in data.files else "",
                target_len=target_len,
                model_seed=model_seed,
                encoder_version=encoder_version,
                prototype_sequences=sequences,
                source_durations_sec=durations,
                source_durations_beats=durations_beats,
                match_threshold=(
                    float(data["match_threshold"])
                    if "match_threshold" in data.files
                    else DEFAULT_MATCH_THRESHOLD
                ),
            )
        if self.legacy and self.moves:
            first = next(iter(self.moves.values()))
            self.embed_dim = first.embed_dim
            self.in_channels = first.in_channels


def load_move_library(directory: str) -> MoveLibrary:
    library = MoveLibrary()
    library.load(directory)
    return library


def build_move_table_from_reference_sequence(
    name: str,
    sequence: np.ndarray,
    model: ProtoGCN,
    target_len: int = DEFAULT_TARGET_LEN,
    description: str = "",
) -> MoveTable:
    library = MoveLibrary(
        target_len=target_len,
        in_channels=model.in_channels,
        embed_dim=model.embed_dim,
        model_seed=model.seed,
        encoder_version=model.encoder_version,
    )
    library.add_move(name, sequence, model, description=description)
    return library.moves[name]
