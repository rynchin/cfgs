"""Train controlled four-layer Transformer variants with the pcfg16-v1 fitting and scoring engine."""
import argparse
import fcntl
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import train


@dataclass(frozen=True)
class Architecture:
    norm: str = 'layer'
    norm_placement: str = 'pre'
    qk_norm: bool = False
    qk_scale: str = 'sqrt'
    position: str = 'learned'
    ffn: str = 'gelu'
    linear_init: str = 'default'


CONTROL = Architecture()
VARIANTS = {
    'control': CONTROL,
    'rmsnorm': replace(CONTROL, norm='rms'),
    'postln': replace(CONTROL, norm_placement='post'),
    'qknorm': replace(CONTROL, qk_norm=True),
    'divd': replace(CONTROL, qk_scale='dim'),
    'qknorm-divd': replace(CONTROL, qk_norm=True, qk_scale='dim'),
    'init02': replace(CONTROL, linear_init='init02'),
    'rope': replace(CONTROL, position='rope'),
    'swiglu': replace(CONTROL, ffn='swiglu'),
    'rms-qk-rope-swiglu': Architecture(norm='rms', qk_norm=True, position='rope', ffn='swiglu'),
}


def hidden_width(width, ffn):
    # Match the original two 4d FFN matrices with three SwiGLU matrices.
    return round((8 * width / 3) / 8) * 8 if ffn == 'swiglu' else 4 * width


class SwiGLU(nn.Module):
    def __init__(self, width):
        super().__init__()
        hidden = hidden_width(width, 'swiglu')
        self.gate_value = nn.Linear(width, 2 * hidden)
        self.out = nn.Linear(hidden, width)

    def forward(self, x):
        gate, value = self.gate_value(x).chunk(2, -1)
        return self.out(F.silu(gate) * value)


class Rotary(nn.Module):
    def __init__(self, positions, head_dim):
        super().__init__()
        if head_dim % 2:
            raise ValueError('RoPE needs even head_dim')
        inv_freq = 10000.0 ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        angle = torch.arange(positions, dtype=torch.float32)[:, None] * inv_freq
        self.register_buffer('cos', angle.cos(), persistent=False)
        self.register_buffer('sin', angle.sin(), persistent=False)

    def forward(self, x):
        t = x.shape[-2]
        c, s = self.cos[:t].to(x.dtype), self.sin[:t].to(x.dtype)
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * c - odd * s, even * s + odd * c), dim=-1).flatten(-2)


# Use the activation dtype for the gain and an explicit fp32 epsilon
# across supported activation types.
QK_EPS = 2.0 ** -23


class HeadRMS(nn.RMSNorm):
    def forward(self, x):
        return F.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps)


class VariantBlock(nn.Module):
    def __init__(self, block, spec, positions):
        super().__init__()
        self.heads = block.heads
        self.pre = spec.norm_placement == 'pre'
        width = block.out.in_features
        head_dim = width // self.heads
        self.attn_norm = block.attn_norm if spec.norm == 'layer' else nn.RMSNorm(width, eps=1e-5)
        self.qkv = block.qkv
        self.out = block.out
        self.ff_norm = block.ff_norm if spec.norm == 'layer' else nn.RMSNorm(width, eps=1e-5)
        self.ff = block.ff if spec.ffn == 'gelu' else SwiGLU(width)
        # Apply RMS along each individual head vector. Gain is shared across heads.
        self.q_norm = HeadRMS(head_dim, eps=QK_EPS) if spec.qk_norm else None
        self.k_norm = HeadRMS(head_dim, eps=QK_EPS) if spec.qk_norm else None
        self.scale = 1.0 / head_dim if spec.qk_scale == 'dim' else None
        self.rotary = Rotary(positions, head_dim) if spec.position == 'rope' else None

    def project(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.rotary is not None:
            q, k = self.rotary(q), self.rotary(k)
        return q, k, v

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.project(self.attn_norm(x) if self.pre else x)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        if self.pre:
            return x + self.ff(self.ff_norm(x))
        x = self.attn_norm(x)
        return self.ff_norm(x + self.ff(x))


class Transformer(train.LanguageModel):
    def __init__(self, vocab, length, spec, width=512, heads=8):
        # Initialize the original model first so every retained parameter matches by seed.
        super().__init__(vocab, length, 'tf4', width=width, heads=heads)
        self.blocks = nn.ModuleList([VariantBlock(block, spec, length + 1) for block in self.blocks])
        if spec.position == 'rope':
            self.position = None
        if spec.linear_init == 'init02':
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.trunc_normal_(module.weight, std=0.02)
                    nn.init.zeros_(module.bias)


def initial_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def attention_stats(model, tokens, device):
    """Describe the legal attention distribution on the first 128 manifest-ordered train examples."""
    sample = tokens[:128]
    rows = []
    # All diagnostics average heads, strings and non-singleton query positions equally.
    # Forward projections follow training autocast; reductions and explicit logits are fp32.
    def observe(block, inputs):
        x = inputs[0]
        q, k, _ = block.project(block.attn_norm(x) if block.pre else x)
        with torch.autocast(device.type, enabled=False):
            scale = block.scale if block.scale is not None else 1.0 / math.sqrt(q.shape[-1])
            # The explicit channel reduction avoids TF32 matmul when computing logit statistics.
            scores = (q.float().unsqueeze(-2) * k.float().unsqueeze(-3)).sum(-1) * scale
            t = scores.shape[-1]
            legal = torch.ones((t, t), dtype=torch.bool, device=device).tril()
            count = torch.arange(1, t + 1, dtype=torch.float32, device=device)
            center = scores.masked_fill(~legal, 0).sum(-1) / count
            var = ((scores - center.unsqueeze(-1)).square().masked_fill(~legal, 0).sum(-1) / count)
            weights = scores.masked_fill(~legal, -torch.inf).softmax(-1)
            ent = -torch.xlogy(weights, weights).sum(-1)[..., 1:]
            rows.append(dict(layer=len(rows) + 1, centered_logit_rms=var[..., 1:].sqrt().mean().item(),
                             entropy_nats=ent.mean().item(),
                             entropy_fraction_of_uniform=(ent / count[1:].log()).mean().item()))

    was_training = model.training
    model.eval()
    handles = [block.register_forward_pre_hook(observe) for block in model.blocks]
    try:
        x = torch.as_tensor(sample, dtype=torch.long, device=device)
        with train.mixed_precision(device, model.arch):
            model(x)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    return dict(examples=len(sample), tokens_sha256=hashlib.sha256(sample.tobytes()).hexdigest(),
                positions_per_example=sample.shape[1], heads=model.blocks[0].heads, layers=rows)


def run(args):
    if min(args.steps, args.batch_size, args.save_every, args.probe_examples, args.probe_epochs,
           args.eval_batch_size, args.probe_batch_size) < 1 or args.lr <= 0 or args.seed < 0:
        raise ValueError('Training arguments must be positive and the seed nonnegative')
    spec = VARIANTS[args.variant]
    spec = replace(spec, **{k: getattr(args, k) for k in asdict(spec) if getattr(args, k) is not None})
    manifest_bytes = (args.data / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    model = Transformer(manifest['vocab_size'], manifest['length'], spec)
    width = model.embed.embedding_dim
    config = dict(arch='tf4', variant=args.variant, architecture=asdict(spec), seed=args.seed, steps=args.steps,
                  batch_size=args.batch_size, lr=args.lr, probe_examples=args.probe_examples, probe_epochs=args.probe_epochs,
                  probe_batch_size=args.probe_batch_size, width=width, depth=len(model.blocks), heads=model.blocks[0].heads,
                  ffn_hidden=hidden_width(width, spec.ffn), residual_norm_eps=1e-5,
                  qk_norm_eps=QK_EPS if spec.qk_norm else None,
                  qk_gain='learned_per_channel_shared_across_heads' if spec.qk_norm else None,
                  rope_base=10000 if spec.position == 'rope' else None, initial_weights_sha256=initial_hash(model),
                  manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                  trainer_sha256=hashlib.sha256(Path(train.__file__).read_bytes()).hexdigest(),
                  ablation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path = args.out / 'config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError(f'Conflicting config in {args.out}')
    train.write_json(path, config)
    divergence = args.out / 'diverged.json'
    if divergence.is_file():
        receipt = json.loads(divergence.read_text())
        if receipt['config'] != config or receipt['kind'] != 'nonfinite_training_loss' or (args.out / 'metrics.json').exists():
            raise ValueError('Invalid divergence receipt')
        print(f'Previously diverged at step {receipt["step"]}', flush=True)
        return
    if (args.out / 'metrics.json').is_file():
        if not all((args.out / name).is_file() for name in ('checkpoint.pt', 'probes.pt')):
            raise FileNotFoundError('A completed run is missing a checkpoint')
        print(f'Already complete: {args.out}', flush=True)
        return

    device = torch.device(args.device)
    model.to(device)
    paths, tokens, lengths = train.read_tokens(args.data, manifest, 'train')
    if tokens.shape[1:] != (manifest['length'],) or not len(tokens) or tokens.min() < 0 or tokens.max() >= model.vocab:
        raise ValueError('Invalid terminal data')
    print(f'{args.variant} lr={args.lr:g} seed={args.seed} device={device} steps={args.steps}', flush=True)
    attention = dict(initial=attention_stats(model, tokens, device))
    try:
        history, seconds = train.train_model(args, model, tokens, config, device)
    except FloatingPointError as err:
        match = re.fullmatch(r'Nonfinite training loss at step (\d+)', str(err))
        if match is None:
            raise
        receipt = dict(status='diverged', kind='nonfinite_training_loss', step=int(match.group(1)),
                       error=str(err), config=config, attention_diagnostics=attention)
        train.write_json(divergence, receipt)
        print(str(err), flush=True)
        return
    attention['final'] = attention_stats(model, tokens, device)
    heldout = {k: train.read_heldout(args.data, manifest, k) for k in ('val', 'test')}
    scores = {k: train.score_lm(model, sample, device, args.eval_batch_size) for k, sample in heldout.items()}
    probe_train = train.probe_train_sample(paths, lengths, tokens, args.probe_examples)
    probes = train.fit_probes(args, model, probe_train, heldout, device)
    draws = args.steps * args.batch_size
    result = dict(config=config, parameters=sum(p.numel() for p in model.parameters()), torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device), train_seconds=seconds,
                  train_examples=len(tokens), shuffled_passes=draws / len(tokens), terminal_tokens_seen=draws * tokens.shape[1],
                  boundary_targets_seen=draws, training_history=history, language_model=scores,
                  probe_training_examples=len(probe_train['tokens']), probes=probes, attention_diagnostics=attention)
    train.write_json(args.out / 'metrics.json', result)
    print(json.dumps({k: v['groups']['all'] for k, v in scores.items()}), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=VARIANTS, required=True)
    p.add_argument('--norm', choices=('layer', 'rms'))
    p.add_argument('--norm-placement', choices=('pre', 'post'))
    p.add_argument('--qk-norm', action=argparse.BooleanOptionalAction)
    p.add_argument('--qk-scale', choices=('sqrt', 'dim'))
    p.add_argument('--linear-init', choices=('default', 'init02'))
    p.add_argument('--position', choices=('learned', 'rope'))
    p.add_argument('--ffn', choices=('gelu', 'swiglu'))
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--steps', type=int, default=2048)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--probe-examples', type=int, default=4096)
    p.add_argument('--probe-epochs', type=int, default=8)
    p.add_argument('--probe-batch-size', type=int, default=128)
    p.add_argument('--eval-batch-size', type=int, default=128)
    p.set_defaults(arch='tf4')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / '.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
