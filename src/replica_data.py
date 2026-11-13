"""Generate an immutable paired-replica corpus and structural evaluation panels."""
import argparse
import errno
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

import grammar
import struct_oracle
import replica_grammar
from data import checksum


SCHEMA = 'cfgs.replica-corpus.v1'
SEED = 263521
PANEL_ROWS = {'fit':2048, 'val':384, 'test':1024}


def rng_for(g, split):
    # Common random draws in the two emission arms pair the latent indexed trees.
    key = f"{SCHEMA}/{SEED}/{g.spec['replica']}/{g.length}/{split}"
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest(), 'big')
    return np.random.Generator(np.random.PCG64(seed))


def sample_rows(g, rng, n):
    tokens = np.empty((n,g.length), dtype=np.uint8)
    depth = np.empty(n, dtype=np.uint8)
    for i in range(0,n,1024):
        size = min(1024,n-i)
        x, _, height = g.sample(rng,size)
        tokens[i:i+size], depth[i:i+size] = x, height
    return tokens, depth


def fresh_rows(g, split, n, excluded):
    rng = rng_for(g,split)
    seen, keys, depths = set(), [], []
    rejected = dict.fromkeys([*excluded,'within_split'], 0)
    while len(keys)<n:
        tokens, height = sample_rows(g,rng,n-len(keys))
        for x, h in zip(tokens,height):
            key = x.tobytes()
            conflict = next((s for s,v in excluded.items() if key in v),None)
            if conflict is not None:
                rejected[conflict] += 1
            elif key in seen:
                rejected['within_split'] += 1
            else:
                seen.add(key)
                keys.append(x)
                depths.append(h)
    return np.stack(keys), np.array(depths, dtype=np.uint8), rejected


def source_hashes():
    return {Path(src).name:checksum(src) for src in
            (__file__, replica_grammar.__file__, grammar.__file__, struct_oracle.__file__)}


def split_info(path, tokens, depths, counts):
    result = dict(rows=len(tokens), unique_strings=len({r.tobytes() for r in tokens}),
                  bytes=path.stat().st_size, sha256=checksum(path),
                  tokens_sha256=hashlib.sha256(tokens.tobytes()).hexdigest(),
                  mean_depth=float(depths.mean()), depth_histogram=
                  np.bincount(depths,minlength=replica_grammar.DEPTH+1).tolist())
    if counts is not None:
        result.update(ambiguous_rows=int((counts>1).sum()), max_parse_count=int(counts.max()))
    return result


def generate(study,cell):
    g = replica_grammar.get_grammar(cell)
    totals = dict(train=2097152//g.length, **PANEL_ROWS)
    sources = source_hashes()
    common = dict(schema=SCHEMA,cell=cell,length=g.length,vocab_size=16,seed=SEED,grammar=g.spec,
                  rule_table_sha256=g.rule_table_sha256,latent_table_sha256=g.latent_table_sha256,
                  rows=totals,source_sha256=sources)
    out = study/'data'/cell
    if out.is_dir():
        existing = json.loads((out/'manifest.json').read_text())
        if any(existing.get(k)!=v for k,v in common.items()):
            raise ValueError(f'Conflicting published corpus {out}')
        for s in totals:
            if checksum(out/f'{s}.npz')!=existing['splits'][s]['sha256']:
                raise ValueError(f'Published split hash mismatch: {s}')
        return
    pmf = replica_grammar.position_unigrams(g)
    partner = replica_grammar.get_grammar(cell[:-1]+str(1-int(cell[-1])))
    error = float(np.max(np.abs(pmf-replica_grammar.position_unigrams(partner))))
    if (error > 2e-12 or not np.isfinite(pmf).all() or pmf.min()<0
            or not np.allclose(pmf.sum(-1),1.,rtol=0,atol=2e-12)):
        raise ValueError(f'Invalid or unmatched position unigrams: {error}')
    x, depth = sample_rows(g,rng_for(g,'train'),totals['train'])
    position_freq = np.stack([np.bincount(column,minlength=16) for column in x.T])/len(x)
    standardized = np.abs(position_freq-pmf)/(np.sqrt(pmf*(1-pmf)/len(x)) + 1./len(x))
    if standardized.max()>9 or (position_freq[pmf==0]>0).any():
        raise ValueError(f'Sample vs analytical position marginals: {standardized.max()}')
    unique, ix = np.unique(x, axis=0, return_index=True)
    if len(unique)<.95*len(x) or depth.max()>g.depth:
        raise ValueError(f'Train diversity/depth check failed for {cell}')
    fit_idx = ix[rng_for(g,'fit').choice(len(ix),size=totals['fit'],replace=False)]
    selected = dict(train=(x,depth),fit=(x[fit_idx],depth[fit_idx]))
    exclusions = dict(train={row.tobytes() for row in unique})
    rejections = {}
    for s in ('val','test'):
        xs, ds, rejections[s] = fresh_rows(g,s,totals[s],exclusions)
        selected[s] = xs,ds
        exclusions[s] = {row.tobytes() for row in xs}
    manifest = dict(**common,position_unigrams=pmf.tolist(),paired_position_pmf_max_error=error,
                    train_positional_empirical=position_freq.tolist(),
                    max_empirical_unigram_z=float(standardized.max()),rejections=rejections,splits={},
                    sampling='Independent train/fit/val/test RNG streams shared between emitter arms within replica length; fit subset of distinct train strings; val/test exclude prior splits and duplicates.')
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=out.parent,prefix='.'+cell+'-'))
    try:
        for s,(tokens,ds) in selected.items():
            if s=='train':
                arrays=dict(tokens=tokens)
            else:
                arrays=struct_oracle._labels(g,tokens)
                arrays['oracle']=arrays['joint'].sum(axis=2)
                counts=arrays['parse_count']
                if (not np.isfinite(arrays['oracle']).all() or
                        not np.allclose(arrays['oracle'].sum(axis=-1),1.,atol=2e-6,rtol=0)):
                    raise ValueError('Non-normalized target')
                if not g.spec['overlap'] and np.any(counts!=1):
                    raise ValueError('Multiple parses in a state-resolvable grammar')
                if g.spec['overlap'] and not np.any(counts>1):
                    raise ValueError(f'No structural ambiguity in {cell}/{s}')
            path=stage/f'{s}.npz'
            np.savez_compressed(path, **arrays)
            manifest['splits'][s]=split_info(path,tokens,ds,arrays.get('parse_count'))
            print(f"{cell} {s}: {path.stat().st_size:,} bytes, {len(tokens):,} strings",flush=True)
            del arrays
        (stage/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True,
                                                       allow_nan=False)+'\n')
        try:
            stage.rename(out)
        except OSError as err:
            if err.errno not in (errno.ENOTEMPTY,errno.EEXIST):
                raise
            if json.loads((out/'manifest.json').read_text())!=manifest:
                raise ValueError(f'Concurrent corpus differs: {out}')
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--study',type=Path,required=True)
    ap.add_argument('--cell',choices=replica_grammar.CELL_IDS,required=True)
    args=ap.parse_args()
    generate(args.study,args.cell)
