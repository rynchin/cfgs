"""Replicate the depth versus fresh-string comparison on independent length-32 grammars."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import ablate
import grammar
import replica_grammar
import replica_train as specialist
import train
from data import checksum as digest


ARMS=('deep8','repeat4','fresh4')
ROWS=65536
DATA_SEED=1085711902


def cell_info(cell):
    replica,length,overlap=specialist.cell_parts(cell)
    if length!=32:
        raise ValueError('The scaling experiment is defined at length 32')
    return replica,overlap


def hash_array(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


def extra_rng(replica):
    label=f'cfgs.replica_scale_data.v1:{DATA_SEED}:{replica}:32'
    return np.random.default_rng(int.from_bytes(hashlib.sha256(label.encode()).digest(),'big'))


def original_keys(study,cell,manifest):
    keys={}
    for split in ('train','fit','val','test'):
        info=manifest['splits'][split]
        path=study/'data'/cell/f'{split}.npz'
        if digest(path)!=info['sha256']:
            raise ValueError(f'Changed {cell} {split} shard')
        with np.load(path,allow_pickle=False) as z:
            tokens=z['tokens']
        if hash_array(tokens)!=info['tokens_sha256']:
            raise ValueError(f'Changed {cell} {split} token order')
        keys[split]={v.tobytes() for v in tokens}
    if keys['val'] & keys['train'] or keys['test'] & (keys['train']|keys['val']) or not keys['fit']<=keys['train']:
        raise ValueError('Unexpected original split membership')
    return keys


def paired_extra(gs,replica,keys,rows):
    if len(gs)!=2 or len(keys)!=2:
        raise ValueError('Expected one matched unique/overlap grammar pair')
    rng=[extra_rng(replica),extra_rng(replica)]
    x=[[],[]]
    added=[set(),set()]
    rejected={f'a{a}_{s}':0 for a in (0,1) for s in ('train','fit','val','test','within_extra')}
    shape_hash=hashlib.sha256()
    draws=0
    ids=[]
    while len(ids)<rows:
        size=min(512,rows-len(ids))
        samples=[g.sample(stream,size) for g,stream in zip(gs,rng)]
        if not (np.array_equal(samples[0][1],samples[1][1]) and np.array_equal(samples[0][2],samples[1][2])):
            raise ValueError('Matching rule variates produced different latent trees')
        accepted=[]
        for i in range(size):
            values=[sample[0][i].tobytes() for sample in samples]
            conflict=False
            for a in (0,1):
                for split,prior in keys[a].items():
                    if values[a] in prior:
                        rejected[f'a{a}_{split}']+=1
                        conflict=True
                if values[a] in added[a]:
                    rejected[f'a{a}_within_extra']+=1
                    conflict=True
            if not conflict:
                ids.append(draws+i)
                accepted.append(i)
                for a in (0,1):
                    added[a].add(values[a])
        for a in (0,1):
            x[a].append(samples[a][0][accepted])
        shape_hash.update(samples[0][1][accepted].tobytes())
        draws+=size
    return [np.concatenate(p) for p in x],np.array(ids,dtype=np.int64),shape_hash.hexdigest(),draws,rejected


def make_data(study,cell):
    replica,arity=cell_info(cell)
    cells=[f'r{replica}-l32-a{a}' for a in (0,1)]
    originals=[specialist.manifest_for(study,c) for c in cells]
    gs=[replica_grammar.get_grammar(c) for c in cells]
    for g,(manifest,_) in zip(gs,originals):
        if manifest['grammar']!=g.spec:
            raise ValueError('Generator differs from original grammar')
    if gs[0].latent_table_sha256!=gs[1].latent_table_sha256:
        raise ValueError('Latent transitions differ across the pair')
    directory=study/'scale-data'/cell
    directory.mkdir(parents=True,exist_ok=True)
    output=directory/'extra.npz'
    receipt=directory/'manifest.json'
    common=dict(schema='cfgs.replica_scale_data.v1',cell=cell,rows=ROWS,train_examples=2*ROWS,seed=DATA_SEED,
                original_manifest_sha256=originals[arity][1],paired_originals={c:m[1] for c,m in zip(cells,originals)},
                rule_table_sha256=gs[arity].rule_table_sha256,latent_table_sha256=gs[arity].latent_table_sha256,
                source_sha256={Path(m).name:digest(Path(m)) for m in (__file__,replica_grammar.__file__,grammar.__file__)})
    if receipt.exists():
        meta=json.loads(receipt.read_text())
        if any(meta.get(k)!=v for k,v in common.items()) or meta['extra_sha256']!=digest(output):
            raise ValueError('Conflicting expanded data receipt')
        return
    keys=[original_keys(study,c,m[0]) for c,m in zip(cells,originals)]
    paired,ids,shape_sha,draws,rejected=paired_extra(gs,replica,keys,ROWS)
    fresh=paired[arity]
    distinct=len(keys[arity]['train'])+len(np.unique(fresh,axis=0))
    if distinct < .95*2*ROWS or fresh.shape!=(ROWS,32) or fresh.dtype!=np.uint8 or np.any(fresh[:,0]>3):
        raise ValueError('Expanded corpus size, support or diversity failed')
    train.atomic(output,lambda f:np.savez_compressed(f,tokens=fresh,draw_ids=ids))
    meta=dict(**common,extra_sha256=digest(output),extra_tokens_sha256=hash_array(fresh),draw_ids_sha256=hash_array(ids),
              latent_shapes_sha256=shape_sha,draws=draws,rejected_draws=draws-ROWS,rejections=rejected,
              all_train_unique=distinct,split_policy='One additional IID stream for the grammar pair; both arity arms retain the same latent draws. Reject if either string repeats or overlaps that grammar’s original train, fit, val or test.')
    train.write_json(receipt,meta)
    print(cell,distinct,meta['rejected_draws'],flush=True)


def build_model(arm,seed,width=512,heads=8):
    if arm not in ARMS:
        raise ValueError(arm)
    model=specialist.build_model(seed,32,width=width,heads=heads)
    shared=ablate.initial_hash(model)
    if arm=='deep8':
        spec=ablate.VARIANTS[specialist.VARIANT]
        model.blocks.extend([ablate.VariantBlock(train.Block(width,heads),spec,33) for _ in range(4)])
    return model,shared


def settings(study,cell,arm,seed):
    replica,overlap=cell_info(cell)
    if arm not in ARMS or seed not in range(3):
        raise ValueError('Invalid scaling arm or training seed')
    manifest,manifest_sha=specialist.manifest_for(study,cell)
    tok=specialist.read_split(study,cell,manifest,'train',False)['tokens']
    if tok.shape!=(ROWS,32):
        raise ValueError('Incorrect base training corpus')
    extra_sha=None
    if arm=='fresh4':
        folder=study/'scale-data'/cell
        extra_sha=digest(folder/'manifest.json')
        info=json.loads((folder/'manifest.json').read_bytes())
        if (info['cell']!=cell or info['original_manifest_sha256']!=manifest_sha or info['rows']!=ROWS or
                info['source_sha256'].get('replica_scale.py')!=digest(Path(__file__)) or
                info['extra_sha256']!=digest(folder/'extra.npz') or info['rule_table_sha256']!=manifest['rule_table_sha256']):
            raise ValueError('Expanded-data identity mismatch')
        with np.load(folder/'extra.npz',allow_pickle=False) as z:
            more,ids=z['tokens'],z['draw_ids']
        if (more.shape!=tok.shape or more.dtype!=tok.dtype or more.max()>=16 or np.any(more[:,0]>3)
                or hash_array(more)!=info['extra_tokens_sha256'] or hash_array(ids)!=info['draw_ids_sha256']):
            raise ValueError('Expanded token budget or shard checksum failed')
        tok=np.concatenate([tok,more])
    model,init4=build_model(arm,seed)
    cfg=dict(schema='cfgs.replica_scale_train.v1',cell=cell,replica=replica,overlap=overlap,arm=arm,seed=seed,
             arch='tf4',variant=specialist.VARIANT,width=512,heads=8,depth=len(model.blocks),length=32,
             lr=3e-4,steps=2048 if arm=='deep8' else 4096,batch_size=128,train_examples=len(tok),
             original_manifest_sha256=manifest_sha,extra_manifest_sha256=extra_sha,rule_table_sha256=manifest['rule_table_sha256'],
             latent_table_sha256=manifest['latent_table_sha256'],data_tokens_sha256=hash_array(tok),
             initial_weights_sha256=ablate.initial_hash(model),base4_initial_weights_sha256=init4,
             trainer_sha256=digest(Path(train.__file__)),scale_sha256=digest(Path(__file__)),
             specialist_sha256=digest(Path(specialist.__file__)),architecture_sha256=digest(Path(ablate.__file__)))
    return tok,manifest,model,cfg


def load_scale(study,cell,arm,seed,device,random=False):
    study=Path(study)
    _,_,model,cfg=settings(study,cell,arm,seed)
    folder=study/'scale-models'/cell/f'{arm}-seed{seed}'
    cfg_path=folder/'config.json'
    if json.loads(cfg_path.read_text())!=cfg:
        raise ValueError(f'Conflicting scale source {folder}')
    identity=dict(cell=cell,arm=arm,seed=seed,length=32,random=bool(random),source=str(folder.relative_to(study)),
                  config_sha256=digest(cfg_path),manifest_sha256=cfg['original_manifest_sha256'],extra_manifest_sha256=cfg['extra_manifest_sha256'],
                  initial_weights_sha256=cfg['initial_weights_sha256'],base4_initial_weights_sha256=cfg['base4_initial_weights_sha256'])
    if not random:
        path=folder/'checkpoint.pt'
        sha=digest(path)
        rec=json.loads((folder/'metrics.json').read_bytes())
        if rec['config']!=cfg or rec['checkpoint_sha256']!=sha:
            raise ValueError('Scale checkpoint failed its terminal receipt')
        ckpt=torch.load(path,map_location='cpu',weights_only=False)
        if ckpt['config']!=cfg or ckpt['step']!=cfg['steps']:
            raise ValueError('Incomplete scale checkpoint')
        model.load_state_dict(ckpt['model'],strict=True)
        identity['checkpoint_sha256']=sha
    return model.to(device).eval(),identity


def fit(study,cell,arm,seed,device):
    folder=study/'scale-models'/cell/f'{arm}-seed{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    tok,manifest,net,cfg=settings(study,cell,arm,seed)
    cfg_path=folder/'config.json'
    if cfg_path.exists() and json.loads(cfg_path.read_text())!=cfg:
        raise ValueError(f'Existing config disagrees {cfg_path}')
    train.write_json(cfg_path,cfg)
    receipt,scores=folder/'metrics.json',folder/'scores.npz'
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['config']!=cfg or old['checkpoint_sha256']!=digest(folder/'checkpoint.pt') or old['scores_sha256']!=digest(scores):
            raise ValueError('Invalid scaling terminal receipt')
        return
    args=SimpleNamespace(out=folder,arch='tf4',seed=seed,steps=cfg['steps'],batch_size=cfg['batch_size'],
                         save_every=512,lr=cfg['lr'])
    torch.set_float32_matmul_precision('high')
    net.to(device)
    history,elapsed=train.train_model(args,net,tok,cfg,device)
    net.eval()
    arrays,results={},{}
    for split in ('val','test'):
        sample=specialist.read_split(study,cell,manifest,split,labelled=True)
        rec,perrow=specialist.evaluate(net,sample,device)
        results[split]=rec
        arrays.update({f'{split}_l32_{k}':v for k,v in perrow.items()})
    train.atomic(scores,lambda f:np.savez_compressed(f,**arrays))
    draws=cfg['steps']*cfg['batch_size']
    visits=draws*(cfg['length']+1)*cfg['depth']
    if visits!=69206016:
        raise ValueError('Unequal Transformer-block exposure')
    train.write_json(receipt,dict(config=cfg,history=history,train_seconds=elapsed,parameters=sum(p.numel() for p in net.parameters()),
                   checkpoint_sha256=digest(folder/'checkpoint.pt'),scores_sha256=digest(scores),evaluations={'l32':results},
                   terminal_targets=draws*32,eos_targets=draws,block_token_visits=visits,passes=draws/len(tok),
                   device=torch.cuda.get_device_name(device) if device.type=='cuda' else str(device),
                   torch_version=str(torch.__version__)))
    print(cell,arm,seed,visits,results['test']['body']['kl'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    for action in ('data','train'):
        ap=sub.add_parser(action)
        ap.add_argument('--study',type=Path,required=True)
        ap.add_argument('--cell',required=True)
        if action=='train':
            ap.add_argument('--seed',type=int,choices=range(3),required=True)
            ap.add_argument('--arm',choices=ARMS,required=True)
            ap.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args=p.parse_args()
    locks=args.study/'locks'
    locks.mkdir(parents=True,exist_ok=True)
    name=f'replica-scale-{args.action}-{args.cell}-{getattr(args,"arm","")}-{getattr(args,"seed","")}'
    with (locks/(name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action=='data':
            make_data(args.study,args.cell)
        else:
            fit(args.study,args.cell,args.arm,args.seed,torch.device(args.device))
