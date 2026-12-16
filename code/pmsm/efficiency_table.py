# -*- coding: utf-8 -*-
"""Lightweight table: comparison with representative neural network baselines. Params/FLOPs/MACs (no GPU needed); with --latency, measure CPU+GPU latency in the same session."""
import os, sys, time, argparse
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np, torch
import matplotlib; matplotlib.use('Agg')
from torch.utils.flop_counter import FlopCounterMode
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import ablation_study as abl
import baselines as bl
base=abl.base; L=base.CHUNK_LEN; DT=base.PHYSICAL_DT
torch.set_flush_denormal(True)
OUT=os.path.join(HERE,'figure_data'); os.makedirs(OUT,exist_ok=True)

def build():
    pc=abl.phys_cfg(13); cfg=abl.VARIANT_CONFIGS['pitf_no_uncertainty']
    pitf=abl.AblationTransformer(enc_in_dim=13,env_in_dim=10,hidden_dim=base.HIDDEN_DIM,output_dim=3,
        phys_head_dim=pc['phys_head_dim'],temp_head_dim=pc['temp_head_dim'],
        physics_source=cfg['source'],physics_inject=cfg['inject'],n_phys=13,dec_ffn=pc['dec_ffn'],
        min_bounds=pc['min_bounds'],max_bounds=pc['max_bounds'])
    return {
        'PI-TF (ours)': ('seq', pitf),
        'Transformer': ('seq', bl.PlainTransformer(hidden=base.HIDDEN_DIM,out=3)),
        'LSTM': ('seq', bl.RNNNet('lstm',feat_dim=10,hidden=base.HIDDEN_DIM)),
        'GRU': ('seq', bl.RNNNet('gru',feat_dim=10,hidden=base.HIDDEN_DIM)),
        'MLP': ('pt', bl.MLPNet(feat_dim=10,hidden=base.HIDDEN_DIM,out=3)),
    }

def flops_params(kind,m):
    m=m.to('cpu').eval()
    if kind=='seq':
        enc=torch.randn(1,L,10); ti=torch.randn(1,1,3); fn=lambda: m(enc,enc,ti)
    else:
        x=torch.randn(1,10); fn=lambda: m(x)
    fc=FlopCounterMode(display=False)
    with fc, torch.no_grad(): fn()
    fl=int(fc.get_total_flops()); pr=sum(p.numel() for p in m.parameters() if p.requires_grad)
    return pr, fl, fl//2   # MACs≈FLOPs/2

def bench(kind,m,dev,warm=200,it=600):
    m=m.to(dev).eval()
    if kind=='seq':
        enc=torch.randn(1,L,10,device=dev); ti=torch.randn(1,1,3,device=dev); fn=lambda: m(enc,enc,ti)
    else:
        x=torch.randn(1,10,device=dev); fn=lambda: m(x)
    with torch.no_grad():
        for _ in range(warm): fn()
        if dev=='cuda': torch.cuda.synchronize()
        ts=[]
        for _ in range(it):
            if dev=='cuda': torch.cuda.synchronize()
            t0=time.perf_counter(); fn()
            if dev=='cuda': torch.cuda.synchronize()
            ts.append((time.perf_counter()-t0)*1e3)
    return float(np.median(ts))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--latency',action='store_true'); a=ap.parse_args()
    models=build(); rows=[]
    with torch.no_grad():
        _y=torch.randn(256,256)
        for _ in range(200): _y@_y
    for name,(kind,m) in models.items():
        pr,fl,mac=flops_params(kind,m.to('cpu'))
        r=dict(Model=name,Params=pr,FLOPs=fl,MACs=mac)
        if a.latency:
            r['Lat_cpu_ms']=bench(kind,m,'cpu')
            r['Lat_gpu_ms']=bench(kind,m,'cuda') if torch.cuda.is_available() else float('nan')
            r['Realtime_factor']=r['Lat_gpu_ms']/(DT*1e3) if r['Lat_gpu_ms']==r['Lat_gpu_ms'] else float('nan')
        rows.append(r)
    import pandas as pd
    fn='efficiency_final.csv' if a.latency else 'efficiency_params_flops.csv'
    pd.DataFrame(rows).to_csv(os.path.join(OUT,fn),index=False)
    print('saved',fn); print(pd.DataFrame(rows).round(3).to_string(index=False))

if __name__=='__main__': main()
