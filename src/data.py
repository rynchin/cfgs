"""Generate and validate fixed-length PCFG corpus shards.

Each fold contains independent draws with replacement conditional on a stable
hash of the terminal string. Trees are never used to assign folds. Heldout KL
uses the full fixed-length grammar oracle, evaluated on unseen-fold prefixes.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

import grammar


SCHEMA = "cfgs.preorder.v1"
DEFAULT_SEED = 20261102
SPLITS = ("train", "val", "test")
FOLD_BUCKETS = {"train": (0, 1), "val": (2,), "test": (3,)}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def checksum(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_hashes():
    return {name: checksum(path) for name, path in
            (("data.py", __file__), ("grammar.py", grammar.__file__))}


def buckets(tokens):
    # Hash only terminal bytes: an ambiguous string always stays in one fold.
    return np.fromiter(
        (hashlib.blake2b(row.tobytes(), digest_size=1, person=b"cfgfold-v1").digest()[0] & 3
         for row in tokens), dtype=np.uint8, count=len(tokens)
    )


def rng_for(cell, split, shard, seed):
    stream = canonical([SCHEMA, cell, split, shard, seed]).encode()
    entropy = int.from_bytes(hashlib.sha256(stream).digest(), "big")
    return np.random.Generator(np.random.PCG64(entropy))


def shard_name(split, shard):
    return f"{split}-{shard:05d}.npz"


def metadata(cell, split, shard, rows, seed, model):
    return dict(schema=SCHEMA, cell=cell, split=split, shard=shard, rows=rows,
                seed=seed, length=grammar.LENGTH, vocab_size=grammar.VOCAB_SIZE,
                grammar=model.spec, source_sha256=source_hashes())


def commit_temp(path, write):
    # A concurrent producer can win, but an existing artifact is never replaced.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name,
                                     delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
            return True
        except FileExistsError:
            return False
    finally:
        tmp.unlink(missing_ok=True)


def validate_arrays(arrays, meta):
    n, length, vocab = meta["rows"], meta["length"], meta["vocab_size"]
    x, s, d = arrays["tokens"], arrays["spans"], arrays["depth"]
    if x.shape != (n, length) or x.dtype != np.uint8 or np.any(x >= vocab):
        raise ValueError("invalid token shape, dtype or terminal id")
    if s.shape != (n, length, length) or s.dtype != np.uint8 or np.any(s > 1):
        raise ValueError("invalid span matrix")
    if d.shape != (n,) or d.dtype != np.uint8:
        raise ValueError("invalid depth vector")
    if (np.any(s.sum(axis=2) != 1) or np.any(np.tril(s, -1)) or
            not s[:, 0, -1].all()):
        raise ValueError("expected one subtree per start, a root, and ordered endpoints")
    ends = s.argmax(axis=2)
    children = np.zeros_like(ends, dtype=np.uint8)
    for k in range(1, length):
        # A subtree starting inside an earlier one must also finish inside it.
        enclosing = ends[:, :k] >= k
        if np.any(enclosing & (ends[:, :k] < ends[:, k, None])):
            raise ValueError("crossing constituent intervals")
        parent = k - 1 - enclosing[:, ::-1].argmax(axis=1)
        children[np.arange(n), parent] += 1
    if np.any(children > 2):
        raise ValueError("a node exceeds the binary grammar arity")
    covered = np.ones_like(ends, dtype=np.int16)
    covered[:, 1:] -= s.sum(axis=1)[:, :-1].astype(np.int16)
    depth = covered.cumsum(axis=1).max(axis=1)
    if not np.array_equal(d, depth) or np.any(depth > meta["grammar"]["max_depth"]):
        raise ValueError("inconsistent sampled depth or grammar cap")
    if not np.isin(buckets(x), FOLD_BUCKETS[meta["split"]]).all():
        raise ValueError("content hash assigned outside shard fold")
    if meta["split"] == "train":
        return
    q, p, c = arrays["oracle"], arrays["posterior"], arrays["parse_count"]
    if q.shape != (n, length, vocab) or p.shape != s.shape or c.shape != (n,):
        raise ValueError("invalid heldout array shapes")
    if (not np.isfinite(q).all() or q.min() < 0 or q.max() > 1.000001
            or not np.allclose(q.sum(axis=-1), 1., atol=2e-6, rtol=0)):
        raise ValueError("invalid oracle distribution")
    if np.any(np.take_along_axis(q, x[..., None], axis=-1) <= 0):
        raise ValueError("oracle assigned zero mass to sampled next terminal")
    if (not np.isfinite(p).all() or p.min() < 0 or p.max() > 1.000001
            or np.any(np.tril(p, -1)) or not np.allclose(p[:, 0, -1], 1., atol=2e-6)
            or not np.allclose(p.sum(axis=-1), 1., atol=2e-6, rtol=0)):
        raise ValueError("invalid span posterior")
    if np.any(p[s.astype(bool)] <= 0):
        raise ValueError("sampled subtree absent from posterior")
    counts = [int(v) for v in c]
    if min(counts) < 1:
        raise ValueError("sample has no valid parse")
    unique = np.asarray([v == 1 for v in counts])
    if unique.any() and not np.allclose(p[unique], s[unique], atol=2e-6, rtol=0):
        raise ValueError("posterior for a unique parse disagrees with sampled tree")


def load_shard(path, meta):
    with np.load(path, allow_pickle=False) as z:
        if str(z["meta"].item()) != canonical(meta):
            raise ValueError(f"{path}: shard metadata disagrees with requested generation")
        arrays = {k: z[k] for k in z.files if k != "meta"}
    validate_arrays(arrays, meta)
    return arrays


def generate(out, cell, split, shard, rows, seed):
    if rows <= 0 or shard < 0:
        raise ValueError("rows must be positive and shard must be nonnegative")
    model = grammar.get_grammar(cell)
    meta = metadata(cell, split, shard, rows, seed, model)
    out.mkdir(parents=True, exist_ok=True)
    path = out / shard_name(split, shard)
    if not path.exists():
        rng = rng_for(cell, split, shard, seed)
        length = meta["length"]
        x = np.empty((rows, length), dtype=np.uint8)
        s = np.empty((rows, length, length), dtype=np.uint8)
        d = np.empty(rows, dtype=np.uint8)
        offset = 0
        while offset < rows:
            expected = (rows - offset) * 4 // len(FOLD_BUCKETS[split])
            draw = min(2048, max(32, expected))
            tokens, spans, depths = model.sample(rng, draw)
            keep = np.flatnonzero(np.isin(buckets(tokens), FOLD_BUCKETS[split]))
            keep = keep[:rows - offset]
            dest = slice(offset, offset + len(keep))
            x[dest], s[dest], d[dest] = tokens[keep], spans[keep], depths[keep]
            offset += len(keep)
        arrays = dict(tokens=x, spans=s, depth=d)
        if split != "train":
            oracle, posterior, counts = [], [], []
            for row in x:
                q, p, count = model.oracle(row)
                oracle.append(q)
                posterior.append(p)
                counts.append(str(count))
            arrays.update(oracle=np.asarray(oracle, dtype=np.float32),
                          posterior=np.asarray(posterior, dtype=np.float32),
                          parse_count=np.asarray(counts))
        validate_arrays(arrays, meta)
        commit_temp(path, lambda f: np.savez_compressed(f, meta=canonical(meta), **arrays))
    load_shard(path, meta)
    print(path, flush=True)


def finalize(out, cell, n_train, n_eval, train_rows, eval_rows, seed):
    model = grammar.get_grammar(cell)
    manifest = dict(schema=SCHEMA, cell=cell, seed=seed, length=grammar.LENGTH,
                    vocab_size=grammar.VOCAB_SIZE, grammar=model.spec,
                    source_sha256=source_hashes(), shards=[], splits={},
                    split_policy="Draw with replacement, conditioned on terminal-string BLAKE2b fold "
                                "(train 2/4 buckets, val and test 1/4 each). Multiplicities preserved. "
                                "KL targets the unsplit grammar conditioned on length and depth cap.",
                    span_policy="Inclusive preorder subtree endpoints; includes leaf singletons and root.")
    expected = set()
    all_seen = set()
    for split in SPLITS:
        n_shards, per_shard = (n_train, train_rows) if split == "train" else (n_eval, eval_rows)
        if min(n_shards, per_shard) < 1:
            raise ValueError("every split must have a positive shard and row count")
        seen = set()
        rows = n_shards * per_shard
        depth_hist = np.zeros(grammar.LENGTH + 1, dtype=np.int64)
        token_hist = np.zeros(grammar.VOCAB_SIZE, dtype=np.int64)
        ambiguous = fractional = max_parses = 0
        oracle_entropy_sum = 0.
        for shard in range(n_shards):
            name = shard_name(split, shard)
            expected.add(name)
            path = out / name
            a = load_shard(path, metadata(cell, split, shard, per_shard, seed, model))
            manifest["shards"].append(dict(split=split, path=name, rows=per_shard, sha256=checksum(path),
                                           bytes=path.stat().st_size))
            seen.update(x.tobytes() for x in a["tokens"])
            depth_hist += np.bincount(a["depth"], minlength=len(depth_hist))
            token_hist += np.bincount(a["tokens"].ravel(), minlength=len(token_hist))
            if split != "train":
                counts = [int(x) for x in a["parse_count"]]
                ambiguous += sum(x > 1 for x in counts)
                max_parses = max(max_parses, max(counts))
                p = a["posterior"]
                fractional += int(np.any((p > 1e-6) & (p < 1-1e-6), axis=(1,2)).sum())
                positive = a["oracle"][a["oracle"] > 0].astype(np.float64)
                oracle_entropy_sum -= np.dot(positive, np.log(positive))
        if all_seen & seen:
            raise ValueError("terminal string appears in more than one split")
        all_seen.update(seen)
        if len(seen) < rows * 0.5:
            raise ValueError(f"{split}: fewer than 50% distinct strings ({len(seen)}/{rows})")
        if split == "train" and np.any(token_hist == 0):
            raise ValueError("training set does not cover the terminal vocabulary")
        summary = dict(rows=rows, unique_strings=len(seen), depth_histogram=depth_hist.tolist(),
                       token_histogram=token_hist.tolist())
        if split != "train":
            summary.update(ambiguous_rows=ambiguous, fractional_posterior_rows=fractional,
                           max_parse_count=str(max_parses),
                           mean_oracle_entropy_nats=oracle_entropy_sum / (rows * grammar.LENGTH))
        manifest["splits"][split] = summary
    found = {f.name for f in out.glob("*.npz")}
    if expected != found:
        raise ValueError(f"unexpected shards: {sorted(found - expected)}")
    encoded = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path = out / "manifest.json"
    if not commit_temp(path, lambda f: f.write(encoded)) and path.read_bytes() != encoded:
        raise ValueError("published manifest differs from supplied dataset")
    print(canonical(dict(cell=cell, splits=manifest["splits"])), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="command")
    write = sub.add_parser("generate")
    seal = sub.add_parser("finalize")
    for p in (write, seal):
        p.add_argument("--out", required=True, type=Path)
        p.add_argument("--cell", choices=grammar.CELL_IDS, required=True)
        p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    write.add_argument("--split", choices=SPLITS, required=True)
    write.add_argument("--shard", type=int, required=True)
    write.add_argument("--rows", type=int, required=True)
    seal.add_argument("--train-shards", type=int, required=True)
    seal.add_argument("--train-rows", type=int, required=True, help="rows per train shard")
    seal.add_argument("--eval-shards", type=int, required=True)
    seal.add_argument("--eval-rows", type=int, required=True, help="rows per val or test shard")
    a = parser.parse_args()
    if a.command == "generate":
        generate(a.out, a.cell, a.split, a.shard, a.rows, a.seed)
    else:
        finalize(a.out, a.cell, a.train_shards, a.eval_shards, a.train_rows, a.eval_rows, a.seed)


if __name__ == "__main__":
    main()
