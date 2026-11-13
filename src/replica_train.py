"""Train paired-context NTP models and evaluate each at both lengths without updates."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import torch

import ablate
import train
from data import checksum as digest


VARIANT = 'rms-qk-rope-swiglu'
LENGTHS = (16, 32)
VOCAB = 16
STEPS = 2048
TERMINALS_PER_STEP = 4096


def cell_parts(cell):
    m = re.fullmatch(r'r([0-5])-l(16|32)-a([01])', cell)
    if not m:
        raise ValueError(f'Invalid cell {cell}')
    return tuple(map(int, m.groups()))


def manifest_for(study, cell):
    path = study/'data'/cell/'manifest.json'
    manifest = json.loads(path.read_bytes())
    _, length, _ = cell_parts(cell)
    if (manifest['cell'], manifest['length']) != (cell, length):
        raise ValueError('Replica dataset manifest differs from requested cell')
    return manifest, digest(path)


def build_model(seed, target_length, width=512, heads=8):
    if target_length not in LENGTHS:
        raise ValueError(f'Unsupported transfer length {target_length}')
    torch.manual_seed(seed)
    # Construct at a common length to avoid consuming different numbers of random
    # draws for the discarded absolute-position parameter. Only RoPE tables resize.
    model = ablate.Transformer(VOCAB, 16, ablate.VARIANTS[VARIANT], width=width, heads=heads)
    if target_length != 16:
        for block in model.blocks:
            block.rotary = ablate.Rotary(target_length + 1, width // heads)
    return model


def config_for(cell, seed, manifest, manifest_sha, init_sha):
    if seed not in range(5):
        raise ValueError(f'Invalid seed {seed}')
    _, length, _ = cell_parts(cell)
    return dict(schema='cfgs.replica_train.v1', cell=cell, seed=seed, arch='tf4', variant=VARIANT,
                width=512, heads=8, depth=4, length=length, steps=STEPS,
                batch_size=TERMINALS_PER_STEP//length, lr=3e-4, train_examples=2097152//length,
                manifest_sha256=manifest_sha, train_shard_sha256=manifest['splits']['train']['sha256'],
                rule_table_sha256=manifest['rule_table_sha256'], latent_table_sha256=manifest['latent_table_sha256'],
                initial_weights_sha256=init_sha, replica_train_sha256=digest(Path(__file__)),
                trainer_sha256=digest(Path(train.__file__)), architecture_sha256=digest(Path(ablate.__file__)))


def load_trained(study, cell, seed, target_length, device, random=False):
    """Restore the final weights or paired initialization at the requested RoPE table length."""
    study = Path(study)
    model_dir = study/'models'/cell/f'seed{seed}'
    manifest, manifest_sha = manifest_for(study, cell)
    net = build_model(seed, target_length)
    init_sha = ablate.initial_hash(net)
    config_path = model_dir/'config.json'
    cfg = json.loads(config_path.read_bytes())
    if cfg != config_for(cell, seed, manifest, manifest_sha, init_sha):
        raise ValueError(f'Checkpoint/config/initialization provenance mismatch for {model_dir}')
    identity = dict(cell=cell, seed=seed, length=cfg['length'], target_length=target_length, random=bool(random),
                    config_sha256=digest(config_path), manifest_sha256=manifest_sha,
                    initial_weights_sha256=init_sha, source=str(model_dir.relative_to(study)))
    if not random:
        path = model_dir/'checkpoint.pt'
        checkpoint_sha = digest(path)
        metrics_path = model_dir/'metrics.json'
        if metrics_path.exists() and json.loads(metrics_path.read_bytes())['checkpoint_sha256'] != checkpoint_sha:
            raise ValueError('Checkpoint digest differs from published model metrics')
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        if ckpt['config'] != cfg or ckpt['step'] != STEPS:
            raise ValueError('Incomplete or mismatched checkpoint')
        net.load_state_dict(ckpt['model'], strict=True)
        identity['checkpoint_sha256'] = checkpoint_sha
    return net.to(device).eval(), identity


def read_split(study, cell, manifest, split, labelled):
    path = study/'data'/cell/f'{split}.npz'
    if digest(path) != manifest['splits'][split]['sha256']:
        raise ValueError(f'{path}: split digest mismatch')
    keys = ('tokens', 'oracle', 'parse_count') if labelled else ('tokens',)
    with np.load(path, allow_pickle=False) as z:
        out = {k:z[k] for k in keys}
    x = out['tokens']
    if (x.ndim != 2 or x.shape[1] != manifest['length'] or not len(x) or x.dtype != np.uint8
            or x.max() >= VOCAB or np.any(x[:,0] > 3)):
        raise ValueError(f'{path}: invalid wrapper or token array')
    if labelled:
        p = out['oracle']
        if (p.shape != (*x.shape, VOCAB) or not np.isfinite(p).all() or p.min() < 0
                or not np.allclose(p.sum(-1), 1., rtol=0, atol=2e-6)
                or out['parse_count'].shape != (len(x),) or np.min(out['parse_count']) < 1):
            raise ValueError(f'{path}: invalid oracle or count array')
    return out


def scored_arrays(logits, tokens, oracle):
    """Compare both model terminal distributions with the same fixed-length grammar."""
    logits = logits.double()
    if logits.shape != (len(tokens), tokens.shape[1]+1, VOCAB+1):
        raise ValueError('Unexpected LM logit dimensions')
    full = logits.log_softmax(-1)
    lp = full[:, :-1, :VOCAB]
    terminal = logits[:, :-1, :VOCAB].log_softmax(-1)
    entropy = -(torch.xlogy(oracle, oracle)).sum(-1)
    scores = {}
    for suffix, q in [('', lp), ('_terminal', terminal)]:
        scores['kl'+suffix] = -(oracle*q).sum(-1) - entropy
        scores['nll'+suffix] = -q.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    scores.update(oracle_entropy=entropy, eos_nll=-full[:, -1, VOCAB],
                  early_eos_prob=full[:, :-1, VOCAB].exp(),
                  stop_penalty=-torch.logsumexp(lp, dim=-1))
    return {k:v.detach().cpu().numpy() for k,v in scores.items()}


@torch.inference_mode()
def evaluate(net, sample, device):
    parts = {}
    for start in range(0, len(sample['tokens']), 128):
        x = torch.as_tensor(sample['tokens'][start:start+128], device=device, dtype=torch.long)
        p = torch.as_tensor(sample['oracle'][start:start+128], device=device, dtype=torch.float64)
        with train.mixed_precision(device, net.arch):
            logits = net(x).float()
        for k,v in scored_arrays(logits, x, p).items():
            parts.setdefault(k, []).append(v)
    arrays = {k:np.concatenate(v) for k,v in parts.items()}
    if (any(not np.isfinite(v).all() for v in arrays.values()) or np.min(arrays['kl']) < -1e-5
            or np.min(arrays['kl_terminal']) < -1e-5
            or not np.allclose(arrays['kl']-arrays['kl_terminal'], arrays['stop_penalty'], atol=5e-6, rtol=1e-6)):
        raise ValueError('Invalid KL / stop-penalty decomposition')
    values = {k:v for k,v in arrays.items() if v.ndim == 2}
    summary = dict(examples=len(sample['tokens']), eos_nll=float(arrays['eos_nll'].mean()),
                   all={k:float(v.mean()) for k,v in values.items()},
                   body={k:float(v[:,1:].mean()) for k,v in values.items()},
                   by_position={k:v.mean(0).tolist() for k,v in values.items()})
    arrays.update(tokens=sample['tokens'], parse_count=sample['parse_count'])
    return summary, arrays


def run(study, cell, seed, device):
    rep, length, ambiguity = cell_parts(cell)
    directory = study/'models'/cell/f'seed{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest, manifest_sha = manifest_for(study, cell)
        net = build_model(seed, length)
        cfg = config_for(cell, seed, manifest, manifest_sha, ablate.initial_hash(net))
        path = directory/'config.json'
        if path.exists() and json.loads(path.read_text()) != cfg:
            raise ValueError(f'Conflicting config {path}')
        train.write_json(path, cfg)
        dest, receipt = directory/'scores.npz', directory/'metrics.json'
        if receipt.exists():
            previous = json.loads(receipt.read_text())
            if (previous['config'] != cfg or digest(dest) != previous['scores_sha256']
                    or digest(directory/'checkpoint.pt') != previous['checkpoint_sha256']):
                raise ValueError('Finished model files differ from their receipt')
            for target, identity in previous['target_datasets'].items():
                if manifest_for(study, identity['cell'])[1] != identity['manifest_sha256']:
                    raise ValueError(f'Transfer target manifest differs for {target}')
            return
        tokens = read_split(study, cell, manifest, 'train', labelled=False)['tokens']
        if tokens.shape != (cfg['train_examples'], length):
            raise ValueError('Mismatched training exposure')
        args = SimpleNamespace(out=directory,arch='tf4',steps=STEPS,seed=seed,batch_size=cfg['batch_size'],
                               lr=cfg['lr'],save_every=512)
        torch.set_float32_matmul_precision('high')
        history, elapsed = train.train_model(args,net.to(device),tokens,cfg,device)
        del net, tokens
        checkpoint_sha = digest(directory/'checkpoint.pt')
        scores, evaluations, targets = {}, {}, {}
        for target_length in LENGTHS:
            name = f'l{target_length}'
            target_cell = f'r{rep}-{name}-a{ambiguity}'
            target, target_sha = manifest_for(study, target_cell)
            if (target['rule_table_sha256'],target['latent_table_sha256']) != (cfg['rule_table_sha256'],cfg['latent_table_sha256']):
                raise ValueError(f'Transfer changed the grammar: {target_cell}')
            net, identity = load_trained(study,cell,seed,target_length,device)
            if identity['checkpoint_sha256'] != checkpoint_sha:
                raise ValueError('Weights changed during evaluation')
            targets[name] = dict(cell=target_cell,manifest_sha256=target_sha,
                                 split_sha256={k:target['splits'][k]['sha256'] for k in ('val','test')})
            evaluations[name] = {}
            for split in ('val','test'):
                sample = read_split(study, target_cell, target, split, labelled=True)
                summary, arrays = evaluate(net,sample,device)
                evaluations[name][split] = summary
                scores.update({f'{split}_{name}_{k}':v for k,v in arrays.items()})
            del net
        parameters = sum(p.numel() for p in build_model(seed,length).parameters())
        train.atomic(dest, lambda f:np.savez_compressed(f, **scores))
        updates = STEPS*cfg['batch_size']
        result = dict(config=cfg, checkpoint_sha256=checkpoint_sha, scores_sha256=digest(dest),
                      target_datasets=targets, evaluations=evaluations, parameters=parameters,
                      terminal_targets=updates*length, eos_targets=updates,
                      nonheader_targets=updates*(length-1), passes=updates/cfg['train_examples'],
                      history=history, train_seconds=elapsed,
                      device=torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
                      torch_version=str(torch.__version__),
                      units='KL and NLL in nats. Body excludes token 0 (state header). Terminal-normalized KL/NLL use the model conditional on next token being a terminal. Full KL includes premature EOS mass; EOS NLL is the separate final boundary.',
                      transfer='Same strict-loaded learned tensors, RoPE table rebuilt deterministically for target length. No explicit length input or update at evaluation.')
        train.write_json(receipt,result)
        print(cell, seed, {k:v['test']['body']['kl'] for k,v in evaluations.items()}, flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',required=True,type=Path)
    parser.add_argument('--cell',required=True)
    parser.add_argument('--seed',required=True,type=int,choices=range(5))
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    a=parser.parse_args()
    run(a.study,a.cell,a.seed,torch.device(a.device))
