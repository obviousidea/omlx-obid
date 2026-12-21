"""Transactional cache of completed trellis searches. No live MLX state is pickled."""

import hashlib
import json
import sqlite3
import zlib
from contextlib import closing

import mlx.core as mx
import numpy as np

JOURNAL_NAME = ".oqh-batches.sqlite3"
# Bump when search semantics or the on-disk encoding change.
_VERSION = 1
_BATCH_TILES = 8192


class BatchJournal:
    @staticmethod
    def fingerprint(key, plan, shapes):
        identity = json.dumps(
            [_VERSION, key, plan, shapes],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        return hashlib.sha256(identity).hexdigest()

    def __init__(self, output, identity):
        self.identity = identity
        self.path = output / JOURNAL_NAME
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS owner (identity TEXT NOT NULL)")
            owner = db.execute("SELECT identity FROM owner").fetchall()
            if not owner:
                db.execute("INSERT INTO owner VALUES (?)", (self.identity,))
                db.execute(
                    "CREATE TABLE batches (key BLOB PRIMARY KEY, payload BLOB NOT NULL) WITHOUT ROWID"
                )
            elif owner != [(self.identity,)]:
                raise ValueError(
                    "oQh checkpoint fingerprint mismatch; use a different output directory"
                )

    def search(self, search, x, code, *, progress):
        """Replay exact inputs only; regrouping or changed LDLQ feedback is a safe miss."""
        results = []
        with closing(sqlite3.connect(self.path)) as db:
            for i in range(0, len(x), _BATCH_TILES):
                tiles = x[i : i + _BATCH_TILES]
                array = np.ascontiguousarray(tiles, dtype="<f4")
                digest = hashlib.sha256(code.encode() + b"\0")
                digest.update(memoryview(array).cast("B"))
                key = digest.digest()
                row = db.execute(
                    "SELECT payload FROM batches WHERE key=?", (key,)
                ).fetchone()
                if row is None:
                    states, fine = search(tiles, code)
                    pair = np.stack((states, fine)).astype("<u4", copy=False)
                    if pair.shape != (2, len(tiles), 64):
                        raise ValueError("oQh search returned unexpected batch shape")
                    with db:
                        db.execute(
                            "INSERT INTO batches VALUES (?, ?)",
                            (key, zlib.compress(pair.tobytes(), level=1)),
                        )
                else:
                    pair = np.frombuffer(zlib.decompress(row[0]), "<u4").reshape(
                        2, len(tiles), 64
                    )
                    states, fine = mx.array(pair[0]), mx.array(pair[1])
                results.append((states, fine))
                if progress is not None:
                    progress(i + len(tiles))
        return tuple(mx.concatenate(parts) for parts in zip(*results))
