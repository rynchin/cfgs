"""Train terminal-only language models and probe frozen, causal token states."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).reshape(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.ff_norm(x))


class LanguageModel(nn.Module):
    def __init__(self, vocab, length, arch, width=512, heads=8):
        super().__init__()
        self.vocab = vocab
        self.arch = arch
        # The boundary ID is BOS on input and EOS on output.
        self.embed = nn.Embedding(vocab + 1, width)
        self.position = nn.Parameter(torch.zeros(length + 1, width)) if arch != 'lstm' else None
        depth = 6 if arch == 'tf6' else 4
        self.blocks = nn.ModuleList([nn.LSTM(width, width, batch_first=True) if arch == 'lstm'
                                     else Block(width, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab + 1)
        nn.init.normal_(self.embed.weight, std=0.02)
        if self.position is not None:
            nn.init.normal_(self.position, std=0.02)

    def forward(self, tokens, return_states=False):
        x = self.embed(F.pad(tokens, (1, 0), value=self.vocab))
        if self.position is not None:
            x = x + self.position
        states = [x[:, 1:]] if return_states else None
        for block in self.blocks:
            x = block(x)[0] if self.arch == 'lstm' else block(x)
            if return_states:
                states.append(x[:, 1:])
        logits = self.head(self.norm(x))
        return (logits, torch.stack(states)) if return_states else logits


def read_tokens(data, manifest, split):
    paths = []
    for entry in manifest['shards']:
        if entry['split'] != split:
            continue
        path = data / entry['path']
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != entry['sha256']:
                raise ValueError(f'Shard checksum failed for {path}')
        paths.append(path)
    if not paths:
        raise ValueError(f'Missing {split} shards in {data}')
    parts = []
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            parts.append(shard['tokens'])
    return paths, np.concatenate(parts), [len(part) for part in parts]


def read_heldout(data, manifest, split):
    paths, tokens, _ = read_tokens(data, manifest, split)
    pieces = {key: [] for key in ('oracle', 'posterior', 'parse_count')}
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            for key in pieces:
                pieces[key].append(shard[key])
    return dict(tokens=tokens, **{k: np.concatenate(v) for k, v in pieces.items()})


def probe_train_sample(paths, lengths, tokens, n):
    # Use the same deterministic train-only subset for all architectures and seeds.
    ix = np.sort(np.random.default_rng(12019).choice(len(tokens), min(n, len(tokens)), replace=False))
    offset = 0
    spans = []
    for path, size in zip(paths, lengths):
        local = ix[(ix >= offset) & (ix < offset + size)] - offset
        if len(local):
            with np.load(path, allow_pickle=False) as shard:
                spans.append(shard['spans'][local])
        offset += size
    return dict(tokens=tokens[ix], spans=np.concatenate(spans))


class ShuffledBatches:
    """Map absolute sample draws to deterministic complete permutations, including on resume."""
    def __init__(self, tokens, seed):
        self.tokens = tokens
        self.seed = seed
        self.epoch = -1

    def batch(self, start, count):
        parts = []
        while count:
            epoch, offset = divmod(start, len(self.tokens))
            if epoch != self.epoch:
                rng = torch.Generator().manual_seed(self.seed + epoch)
                self.order = torch.randperm(len(self.tokens), generator=rng).to(self.tokens.device)
                self.epoch = epoch
            size = min(count, len(self.tokens) - offset)
            parts.append(self.order[offset:offset + size])
            start += size
            count -= size
        return self.tokens[torch.cat(parts)].long()


def atomic(path, writer):
    tmp = path.with_suffix(path.suffix + '.partial')
    with open(tmp, 'wb') as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path, obj):
    atomic(path, lambda f: f.write((json.dumps(obj, indent=2, allow_nan=False) + '\n').encode()))


def mixed_precision(device, arch):
    # cuDNN's fp32 LSTM also runs on older CUDA stacks lacking BF16 RNN kernels.
    if device.type == 'cuda' and arch != 'lstm' and torch.cuda.is_bf16_supported():
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def lr_at(step, steps, peak):
    warm = max(1, min(100, round(0.05 * steps)))
    if step <= warm:
        return peak * step / warm
    phase = (step - warm) / max(1, steps - warm)
    return peak * (0.1 + 0.9 * (1 + math.cos(math.pi * phase)) / 2)


def train_model(args, model, train_tokens, config, device):
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.1), dict(params=no_decay, weight_decay=0)],
                            lr=args.lr, betas=(0.9, 0.95), fused=device.type == 'cuda')
    batches = ShuffledBatches(torch.from_numpy(train_tokens).to(device), args.seed + 18137)
    path = args.out / 'checkpoint.pt'
    previous, history, elapsed = 0, [], 0.0
    if path.exists():
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        if ckpt['config'] != config:
            raise ValueError('Checkpoint configuration differs')
        model.load_state_dict(ckpt['model'])
        opt.load_state_dict(ckpt['optimizer'])
        previous, history, elapsed = ckpt['step'], ckpt['history'], ckpt['train_seconds']
        torch.set_rng_state(ckpt['cpu_rng'])
        if device.type == 'cuda' and ckpt['cuda_rng'] is not None:
            torch.cuda.set_rng_state(ckpt['cuda_rng'], device)
        del ckpt
        print(f'Resumed {path} at step {previous}', flush=True)
    model.train()
    clock = time.monotonic()
    losses = []
    for step in range(previous + 1, args.steps + 1):
        tokens = batches.batch((step - 1) * args.batch_size, args.batch_size)
        for group in opt.param_groups:
            group['lr'] = lr_at(step, args.steps, args.lr)
        opt.zero_grad(set_to_none=True)
        with mixed_precision(device, args.arch):
            logits = model(tokens)
            targets = F.pad(tokens, (0, 1), value=model.vocab)
            loss = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.detach())
        if step == args.steps or step % args.save_every == 0:
            mean_loss = torch.stack(losses).mean().item()
            if not math.isfinite(mean_loss):
                raise FloatingPointError(f'Nonfinite training loss at step {step}')
            losses.clear()
            elapsed += time.monotonic() - clock
            record = dict(step=step, ntp_loss=mean_loss, lr=opt.param_groups[0]['lr'], train_seconds=elapsed)
            history.append(record)
            print(json.dumps(record), flush=True)
            payload = dict(config=config, step=step, model=model.state_dict(), optimizer=opt.state_dict(),
                           cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                           train_seconds=elapsed, history=history)
            atomic(path, lambda f: torch.save(payload, f))
            clock = time.monotonic()
    return history, elapsed


@torch.no_grad()
def score_lm(model, sample, device, batch_size):
    model.eval()
    by_pos = {k: [] for k in ('token_nll', 'oracle_entropy', 'oracle_kl')}
    eos_nll = []
    for off in range(0, len(sample['tokens']), batch_size):
        sl = slice(off, off + batch_size)
        tokens = torch.as_tensor(sample['tokens'][sl], dtype=torch.long, device=device)
        p = torch.as_tensor(sample['oracle'][sl], dtype=torch.float32, device=device)
        with mixed_precision(device, model.arch):
            lp = model(tokens).float().log_softmax(-1)
        terminal_lp = lp[:, :-1, :model.vocab]
        h = -torch.xlogy(p, p).sum(-1)
        by_pos['token_nll'].append(-terminal_lp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1).cpu().numpy())
        by_pos['oracle_entropy'].append(h.cpu().numpy())
        by_pos['oracle_kl'].append((-(p * terminal_lp).sum(-1) - h).cpu().numpy())
        eos_nll.append(-lp[:, -1, model.vocab].cpu().numpy())
    by_pos = {k: np.concatenate(v).astype(np.float64) for k, v in by_pos.items()}
    kl = by_pos['oracle_kl']
    if not all(np.isfinite(v).all() for v in by_pos.values()) or kl.min() < -1e-4:
        raise ValueError('Nonfinite language-model scores or invalid oracle KL')
    groups = {}
    ambiguous = sample['parse_count'].astype(str) != '1'
    for name, keep in (('all', np.ones(len(kl), dtype=bool)), ('unambiguous', ~ambiguous), ('ambiguous', ambiguous)):
        if keep.any():
            groups[name] = {k: float(v[keep].mean()) for k, v in by_pos.items()}
            groups[name]['examples'] = int(keep.sum())
    return dict(groups=groups, by_position={k: v.mean(0).tolist() for k, v in by_pos.items()},
                eos_nll=float(np.concatenate(eos_nll).mean()))


@torch.no_grad()
def frozen_states(model, tokens, device, batch_size):
    model.eval()
    rows = []
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    for off in range(0, len(tokens), batch_size):
        batch = torch.as_tensor(tokens[off:off + batch_size], device=device, dtype=torch.long)
        with mixed_precision(device, model.arch):
            _, states = model(batch, return_states=True)
        rows.append(states.to(dtype))
    return torch.cat(rows, dim=1)


class SpanProbes(nn.Module):
    """Separate linear logistic probes on the two causal endpoint states of each span."""
    def __init__(self, layers, width, device):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(layers, width, 2, device=device))
        self.bias = nn.Parameter(torch.zeros(layers, 1, device=device))

    def forward(self, features, mask):
        layers, batch, length, width = features.shape
        endpoints = torch.bmm(features.float().reshape(layers, -1, width), self.weights)
        endpoints = endpoints.reshape(layers, batch, length, 2)
        logits = endpoints[..., 0].unsqueeze(-1) + endpoints[..., 1].unsqueeze(-2)
        return logits[..., mask] + self.bias[:, None]


def prf(tp, predictions, gold):
    precision = tp / max(predictions, 1e-12)
    recall = tp / max(gold, 1e-12)
    f1 = 2 * tp / max(predictions + gold, 1e-12)
    return dict(precision=float(precision), recall=float(recall), f1=float(f1),
                tp=float(tp), predicted=int(predictions), gold=float(gold))


def span_scores(probabilities, gold, threshold):
    # Ratio of expected corpus-level counts under the posterior over parse trees.
    selected = probabilities >= threshold
    return prf(gold[selected].sum(dtype=np.float64), selected.sum(), gold.sum(dtype=np.float64))


def fit_probes(args, model, train, heldout, device):
    sets = dict(train=train, **heldout)
    features = {key: frozen_states(model, sample['tokens'], device, args.eval_batch_size) for key, sample in sets.items()}
    layers, n, length, width = features['train'].shape
    mask = torch.ones(length, length, dtype=torch.bool, device=device).triu(1)
    mask[0, -1] = False
    probes = SpanProbes(layers, width, device)
    gold = torch.as_tensor(train['spans'], dtype=torch.float32, device=device)[:, mask]
    # Standardize using training tokens only. This also puts embedding and residual layers on similar scales.
    sigma, mean = torch.std_mean(features['train'].float(), dim=(1, 2), correction=0, keepdim=True)
    for name, states in features.items():
        features[name] = ((states.float() - mean) / sigma.clamp_min(1e-4)).to(states.dtype)
    opt = torch.optim.Adam(probes.parameters(), lr=0.004)
    generator = torch.Generator().manual_seed(24382)
    for _ in range(args.probe_epochs):
        for ix in torch.randperm(n, generator=generator).to(device).split(args.probe_batch_size):
            opt.zero_grad(set_to_none=True)
            logits = probes(features['train'][:, ix], mask)
            target = gold[ix].unsqueeze(0).expand_as(logits)
            F.binary_cross_entropy_with_logits(logits, target).backward()
            opt.step()
    thresholds = []
    results = []
    with torch.no_grad():
        probs = {key: torch.cat([probes(batch, mask).sigmoid().cpu() for batch in feat.split(args.eval_batch_size, dim=1)], 1).numpy()
                 for key, feat in features.items() if key != 'train'}
    gold_by_split = {key: sample['posterior'][:, mask.cpu().numpy()] for key, sample in heldout.items()}
    for layer in range(layers):
        val_gold = gold_by_split['val']
        grid = np.linspace(0., 1., 51)
        f1 = [span_scores(probs['val'][layer], val_gold, t)['f1'] for t in grid]
        threshold = float(grid[int(np.argmax(f1))])
        thresholds.append(threshold)
        record = dict(layer=layer, threshold=threshold)
        for key in heldout:
            pred, true = probs[key][layer], gold_by_split[key]
            record[key] = span_scores(pred, true, threshold)
            amb = heldout[key]['parse_count'].astype(str) != '1'
            for group, keep in (('ambiguous', amb), ('unambiguous', ~amb)):
                if keep.any():
                    record[key + '_' + group] = span_scores(pred[keep], true[keep], threshold)
        results.append(record)
    atomic(args.out / 'probes.pt', lambda f: torch.save(dict(weights=probes.state_dict(), mean=mean.cpu(),
                                                           std=sigma.cpu(), thresholds=thresholds), f))
    return results


def run(args):
    if min(args.steps, args.batch_size, args.save_every, args.probe_examples, args.probe_epochs,
           args.eval_batch_size, args.probe_batch_size) < 1 or args.lr <= 0 or args.seed < 0:
        raise ValueError('Training arguments must be positive and the seed nonnegative')
    manifest_bytes = (args.data / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    config = dict(arch=args.arch, seed=args.seed, steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                  probe_examples=args.probe_examples, probe_epochs=args.probe_epochs, probe_batch_size=args.probe_batch_size,
                  width=512, heads=8 if args.arch != 'lstm' else None, depth=6 if args.arch == 'tf6' else 4,
                  manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                  trainer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path = args.out / 'config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError(f'Conflicting config in {args.out}')
    write_json(path, config)
    if (args.out / 'metrics.json').is_file():
        if not all((args.out / name).is_file() for name in ('checkpoint.pt', 'probes.pt')):
            raise FileNotFoundError('A completed run is missing a checkpoint')
        print(f'Already complete: {args.out}', flush=True)
        return
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    paths, tokens, lengths = read_tokens(args.data, manifest, 'train')
    vocab = int(manifest['vocab_size'])
    if tokens.ndim != 2 or not len(tokens) or tokens.min() < 0 or tokens.max() >= vocab:
        raise ValueError('Invalid terminal data')
    model = LanguageModel(vocab, tokens.shape[1], args.arch).to(device)
    print(f'{args.arch} seed={args.seed} device={device} train={tokens.shape} steps={args.steps}', flush=True)
    history, seconds = train_model(args, model, tokens, config, device)
    heldout = {k: read_heldout(args.data, manifest, k) for k in ('val', 'test')}
    scores = {k: score_lm(model, sample, device, args.eval_batch_size) for k, sample in heldout.items()}
    train = probe_train_sample(paths, lengths, tokens, args.probe_examples)
    probe_scores = fit_probes(args, model, train, heldout, device)
    draws = args.steps * args.batch_size
    result = dict(config=config, parameters=sum(p.numel() for p in model.parameters()), torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device), train_seconds=seconds,
                  train_examples=len(tokens), shuffled_passes=draws / len(tokens), terminal_tokens_seen=draws * tokens.shape[1],
                  boundary_targets_seen=draws, training_history=history, language_model=scores,
                  probe_training_examples=len(train['tokens']), probes=probe_scores)
    write_json(args.out / 'metrics.json', result)
    print(json.dumps({k: v['groups']['all'] for k, v in scores.items()}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arch', choices=('tf4', 'tf6', 'lstm'), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--save-every', type=int, default=100)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--probe-examples', type=int, default=4096)
    parser.add_argument('--probe-epochs', type=int, default=8)
    parser.add_argument('--probe-batch-size', type=int, default=128)
    parser.add_argument('--eval-batch-size', type=int, default=128)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / '.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
