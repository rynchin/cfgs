"""Fit a balanced mixture of short/long NTP examples, with or without a length cue."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import ablate
import replica_train as specialist
import train
from data import checksum as digest


class LengthBOS(nn.Embedding):
    def __init__(self, original, cued):
        # Both arms receive identically initialized and shaped parameters, including
        # the second BOS. The training targets always use the same EOS class.
        weight = torch.cat((original.weight.detach(), original.weight[-1:].detach())).clone()
        super().__init__(weight.shape[0], weight.shape[1], _weight=weight)
        self.cued = cued

    def forward(self, indices):
        if self.cued and indices.shape[1] == 33:
            indices = indices.masked_fill(indices == specialist.VOCAB, specialist.VOCAB + 1)
        return super().forward(indices)


def build_model(seed, mode, width=512, heads=8):
    if mode not in ('blind','cued'):
        raise ValueError(mode)
    net = specialist.build_model(seed, 32, width, heads)
    net.embed = LengthBOS(net.embed, cued=mode=='cued')
    return net


def batch_ix(step):
    if step < 1:
        raise ValueError(step)
    length = 16 if step % 2 else 32
    size = specialist.TERMINALS_PER_STEP // length
    return length, (step - 1) // 2 * size, size


def fit(model, data, directory, cfg, device):
    # The optimizer clock is shared by both lengths; each length's sample order
    # matches the corresponding specialist's shuffled complete passes.
    decayed = [p for p in model.parameters() if p.ndim>=2]
    other = [p for p in model.parameters() if p.ndim<2]
    opt = torch.optim.AdamW([dict(params=decayed,weight_decay=0.1), dict(params=other,weight_decay=0)],
                            lr=cfg['lr'],betas=(.9,.95),fused=(device.type=='cuda'))
    feeds = {n:train.ShuffledBatches(torch.from_numpy(x).to(device),cfg['seed']+18137) for n,x in data.items()}
    path = directory/'checkpoint.pt'
    step0, history, elapsed = 0, [], 0.
    if path.exists():
        ckpt = torch.load(path,map_location='cpu',weights_only=False)
        if ckpt['config'] != cfg or not 0 <= ckpt['step'] <= cfg['steps']:
            raise ValueError('Incomplete/incompatible mixed-length checkpoint')
        model.load_state_dict(ckpt['model'],strict=True)
        opt.load_state_dict(ckpt['optimizer'])
        step0,history,elapsed=ckpt['step'],ckpt['history'],ckpt['train_seconds']
        torch.set_rng_state(ckpt['cpu_rng'])
        if device.type=='cuda' and ckpt['cuda_rng'] is not None:
            torch.cuda.set_rng_state(ckpt['cuda_rng'],device)
        del ckpt
        print(f'Resumed {path} at {step0}',flush=True)
    model.train()
    losses={16:[],32:[]}
    started=time.monotonic()
    for step in range(step0+1,cfg['steps']+1):
        length,start,size=batch_ix(step)
        tokens=feeds[length].batch(start,size)
        for group in opt.param_groups:
            group['lr']=train.lr_at(step,cfg['steps'],cfg['lr'])
        opt.zero_grad(set_to_none=True)
        with train.mixed_precision(device,'tf4'):
            logits=model(tokens)
            target=F.pad(tokens,(0,1),value=specialist.VOCAB)
            loss=F.cross_entropy(logits.flatten(0,1).float(),target.flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        losses[length].append(loss.detach())
        if step==cfg['steps'] or step % cfg['save_every']==0:
            means={f'l{n}_loss':torch.stack(v).mean().item() for n,v in losses.items() if v}
            if not all(math.isfinite(v) for v in means.values()):
                raise FloatingPointError(f'Nonfinite NTP loss at step {step}')
            losses={16:[],32:[]}
            elapsed+=time.monotonic()-started
            history.append(dict(step=step,train_seconds=elapsed,lr=opt.param_groups[0]['lr'],**means))
            print(json.dumps(history[-1]),flush=True)
            ckpt=dict(config=cfg,step=step,model=model.state_dict(),optimizer=opt.state_dict(),
                      cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None,
                      train_seconds=elapsed,history=history)
            train.atomic(path,lambda f:torch.save(ckpt,f))
            started=time.monotonic()
    return history,elapsed


@torch.inference_mode()
def evaluate(net, sample, device):
    # Save all log probabilities so the shared-prefix Bayesian oracle (including its
    # uncertain STOP action at length 16) can be evaluated without rerunning a model.
    net.eval()
    parts={}
    for i in range(0,len(sample['tokens']),128):
        x=torch.as_tensor(sample['tokens'][i:i+128],dtype=torch.long,device=device)
        p=torch.as_tensor(sample['oracle'][i:i+128],dtype=torch.float64,device=device)
        with train.mixed_precision(device,'tf4'):
            logits=net(x).float()
        scores=specialist.scored_arrays(logits,x,p)
        scores['logp']=logits.log_softmax(-1).cpu().numpy()
        for k,v in scores.items():
            parts.setdefault(k,[]).append(v)
    arrays={k:np.concatenate(v) for k,v in parts.items()}
    metrics={k:v for k,v in arrays.items() if v.ndim==2}
    if (any(not np.isfinite(v).all() for v in arrays.values()) or min(arrays['kl'].min(),arrays['kl_terminal'].min()) < -1e-5
            or not np.allclose(arrays['kl']-arrays['kl_terminal'],arrays['stop_penalty'],atol=5e-6,rtol=1e-6)):
        raise ValueError('Invalid mixed-length evaluation')
    summary=dict(examples=len(sample['tokens']),eos_nll=float(arrays['eos_nll'].mean()),
                 all={k:float(v.mean()) for k,v in metrics.items()},
                 body={k:float(v[:,1:].mean()) for k,v in metrics.items()},
                 by_position={k:v.mean(0).tolist() for k,v in metrics.items()})
    arrays.update(tokens=sample['tokens'],parse_count=sample['parse_count'])
    return summary,arrays


def run(study, replica, overlap, seed, mode, device):
    cells={n:f'r{replica}-l{n}-a{overlap}' for n in specialist.LENGTHS}
    panels={n:specialist.manifest_for(study,c) for n,c in cells.items()}
    m16,m32=[m for m,_ in panels.values()]
    if (m16['rule_table_sha256'],m16['latent_table_sha256'])!=(m32['rule_table_sha256'],m32['latent_table_sha256']):
        raise ValueError('Mixed lengths must share identical rules')
    directory=study/'mix'/f'r{replica}-a{overlap}'/f'{mode}-seed{seed}'
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        net=build_model(seed,mode)
        targets={f'l{n}':dict(cell=cells[n],manifest_sha256=msha,
                              split_sha256={s:m['splits'][s]['sha256'] for s in ('train','val','test')})
                 for n,(m,msha) in panels.items()}
        cfg=dict(schema='cfgs.replica_mix.v1',replica=replica,overlap=overlap,seed=seed,mode=mode,
                 arch='tf4',variant=specialist.VARIANT,width=512,depth=4,heads=8,lr=3e-4,steps=4096,
                 save_every=512,batch_size_by_length={'l16':256,'l32':128},order='16,32, alternating',
                 rule_table_sha256=m16['rule_table_sha256'],latent_table_sha256=m16['latent_table_sha256'],
                 target_datasets=targets,initial_weights_sha256=ablate.initial_hash(net),mix_sha256=digest(Path(__file__)),
                 specialist_sha256=digest(Path(specialist.__file__)),trainer_sha256=digest(Path(train.__file__)),
                 architecture_sha256=digest(Path(ablate.__file__)))
        path=directory/'config.json'
        if path.exists() and json.loads(path.read_bytes())!=cfg:
            raise ValueError(f'Conflicting config {path}')
        train.write_json(path,cfg)
        out,receipt=directory/'scores.npz',directory/'metrics.json'
        if receipt.exists():
            old=json.loads(receipt.read_bytes())
            if old['config']!=cfg or old['checkpoint_sha256']!=digest(directory/'checkpoint.pt') or old['scores_sha256']!=digest(out):
                raise ValueError(f'Conflicting final receipt at {directory}')
            return
        data={n:specialist.read_split(study,cells[n],m,'train',labelled=False)['tokens'] for n,(m,_) in panels.items()}
        for n,x in data.items():
            if x.shape!=(2097152//n,n):
                raise ValueError('Mixed-length exposure mismatch')
        torch.set_float32_matmul_precision('high')
        history,elapsed=fit(net.to(device),data,directory,cfg,device)
        scores,evaluations={},{}
        for n,(m,_) in panels.items():
            key=f'l{n}'
            evaluations[key]={}
            for split in ('val','test'):
                sample=specialist.read_split(study,cells[n],m,split,labelled=True)
                summary,arrays=evaluate(net,sample,device)
                evaluations[key][split]=summary
                scores.update({f'{split}_{key}_{k}':v for k,v in arrays.items()})
        train.atomic(out,lambda f:np.savez_compressed(f,**scores))
        result=dict(config=cfg,target_datasets=targets,evaluations=evaluations,
                    checkpoint_sha256=digest(directory/'checkpoint.pt'),scores_sha256=digest(out),
                    terminal_targets=cfg['steps']*specialist.TERMINALS_PER_STEP,
                    eos_targets=(cfg['steps']//2)*(256+128),examples_by_length={'l16':2048*256,'l32':2048*128},
                    passes_by_length={'l16':4,'l32':4},parameters=sum(p.numel() for p in net.parameters()),
                    history=history,train_seconds=elapsed,
                    device=torch.cuda.get_device_name(device) if device.type=='cuda' else str(device),
                    torch_version=str(torch.__version__),
                    units='Length-specific oracle. Body excludes first root-state token. kl_terminal conditions model output on terminal. The logp arrays include all length+1 teacher-forced predictions in all 17 output classes, including final EOS.')
        train.write_json(receipt,result)
        print(replica,overlap,mode,seed,{k:s['test']['body']['kl'] for k,s in evaluations.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--replica',type=int,choices=range(6),required=True)
    p.add_argument('--overlap',type=int,choices=(0,1),required=True)
    p.add_argument('--seed',type=int,choices=range(5),required=True)
    p.add_argument('--mode',choices=('blind','cued'),required=True)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args=p.parse_args()
    run(args.study,args.replica,args.overlap,args.seed,args.mode,torch.device(args.device))
