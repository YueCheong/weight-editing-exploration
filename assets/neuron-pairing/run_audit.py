#!/usr/bin/env python3
"""Held-out activation and single-neuron intervention audit for experiment 3.

Run beside the original semantic_weight_editing/common.py on the experiment host.
No fitting, gradients, or checkpoint modifications. Figures use actual fields.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from common import (SEED, HIDDEN_LAYERS, load_state, weight_map,
                    canonicalize_positive_scaling, apply_hidden_permutation,
                    hidden_activations, align_activation_signatures, make_model,
                    make_grid, evaluate_logits, mesh_from_logits,
                    deterministic_surface_points, write_json, write_csv)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def correlation(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    a, b = a-a.mean(0), b-b.mean(0)
    na, nb = np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0)
    out = (a.T @ b) / np.maximum(na[:, None]*nb[None, :], 1e-30)
    out[(na < 1e-6*np.sqrt(len(a))), :] = np.nan
    out[:, (nb < 1e-6*np.sqrt(len(b)))] = np.nan
    return np.clip(out, -1, 1)


def cosine(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    na, nb = np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0)
    out = (a.T @ b) / np.maximum(na[:, None]*nb[None, :], 1e-30)
    out[na < 1e-7*np.sqrt(len(a)), :] = np.nan
    out[:, nb < 1e-7*np.sqrt(len(b))] = np.nan
    return np.clip(out, -1, 1)


@torch.inference_mode()
def fields(state, coords, device, layer=None, indices=None, factor=.5):
    """Evaluate post-ReLU activations, and exact finite interventions if requested."""
    # Finite differences can cancel large occupancy logits; evaluate in float64.
    model = make_model(state, device).double()
    logits, acts, effects = [], [[], [], []], []
    for start in range(0, len(coords), 2048):
        x = model.embedder.embed(coords[start:start+2048].to(device=device,dtype=torch.float64))
        hs = []
        for lin in model.layers[:-1]:
            x = torch.relu(lin(x))
            hs.append(x)
        base = model.layers[-1](x).squeeze(-1)
        logits.append(base.cpu().numpy())
        for l in HIDDEN_LAYERS:
            acts[l].append(hs[l].cpu().numpy())
        if layer is not None:
            chunks = []
            for off in range(0, len(indices), 8):
                ids = list(indices[off:off+8])
                altered = hs[layer].unsqueeze(0).repeat(len(ids), 1, 1)
                for j, idx in enumerate(ids):
                    altered[j, :, idx] *= factor
                for lin in model.layers[layer+1:-1]:
                    altered = torch.relu(lin(altered))
                value = model.layers[-1](altered).squeeze(-1)
                chunks.append((value-base[None, :]).T.cpu().numpy())
            effects.append(np.concatenate(chunks, axis=1))
    return (np.concatenate(logits), [np.concatenate(a) for a in acts],
            np.concatenate(effects) if effects else None)


def align_with_record(a, b, coords, device):
    result, records = b, []
    ref = hidden_activations(a, coords, device)
    for layer in HIDDEN_LAYERS:
        candidate = hidden_activations(result, coords, device)[layer]
        # Exactly reproduce common.align_activation_signatures, including dead units.
        ra = (ref[layer]-ref[layer].mean(0, keepdims=True))/np.maximum(ref[layer].std(0, keepdims=True), 1e-6)
        rb = (candidate-candidate.mean(0, keepdims=True))/np.maximum(candidate.std(0, keepdims=True), 1e-6)
        sim = ra.T @ rb / len(ra)
        rows, cols = linear_sum_assignment(-sim)
        perm = cols[np.argsort(rows)]
        records.append(perm)
        result = apply_hidden_permutation(result, layer, perm)
    return result, records


def mean(x):
    a = np.asarray(x)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float('nan')


def null_stats(matrix, permutations):
    scores = np.asarray([mean(matrix[np.arange(128), p]) for p in permutations])
    return dict(mean=mean(scores), low=float(np.nanquantile(scores, .025)),
                high=float(np.nanquantile(scores, .975)))


def projection(v, res, signed=False):
    cube = np.asarray(v).reshape(res, res, res)
    if signed:
        iy = np.argmax(np.abs(cube), axis=1)
        return np.take_along_axis(cube, iy[:, None, :], axis=1)[:, 0, :].T
    return cube.max(axis=1).T


def outline(ax, logits, res):
    mask = projection((logits > 0).astype(float), res)
    if mask.min() < mask.max():
        ax.contour(np.linspace(-.5, .5, res), np.linspace(-.5, .5, res), mask,
                   levels=[.5], colors=['#202632'], linewidths=.75)


def plot_examples(out, pair, layer, selected, perms, random_ids, grids, res, statistics):
    a0, aa, ae, b0, ba, be = grids
    for kind in ('response', 'intervention'):
        fig, axes = plt.subplots(3, 3, figsize=(12, 10.2), dpi=145)
        for row, idx in enumerate(selected):
            j = int(perms[idx]); r = int(random_ids[idx])
            if kind == 'response':
                values = [aa[layer][:, idx], ba[layer][:, j], ba[layer][:, r]]
                maps = [projection(v, res) for v in values]
                vmax = max(float(np.max(v)) for v in maps) or 1
                vmin, cmap = 0, 'magma'
            else:
                values = [ae[:, row], be[:, row], be[:, row+3]]
                maps = [projection(v, res, signed=True) for v in values]
                vmax = max(float(np.max(np.abs(v))) for v in maps) or 1
                vmin, cmap = -vmax, 'RdBu_r'
            rowlabel = ['Low', 'Median', 'High'][row]
            scores = statistics[idx]
            names = ['A neuron %d'%idx, 'Matched B neuron %d'%j, 'Random B neuron %d'%r]
            for col in range(3):
                ax = axes[row, col]
                im = ax.imshow(maps[col], origin='lower', extent=(-.5,.5,-.5,.5),
                               cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
                outline(ax, a0 if col == 0 else b0, res)
                ax.set_title(names[col], fontsize=11)
                ax.set_xlabel('x (wing span)')
                if col == 0:
                    ax.set_ylabel('%s response match\nz (length)'%rowlabel)
                if col > 0:
                    metric = ('response_r' if kind == 'response' else 'effect_cosine')
                    value = scores[metric if col == 1 else 'random_'+metric]
                    ax.text(.02,.02,'%s = %.3f'%('r' if kind=='response' else 'signed cosine', value),
                            transform=ax.transAxes, fontsize=10, color='black',
                            bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
            fig.colorbar(im, ax=list(axes[row]), fraction=.025, pad=.02,
                         label='canonical activation' if kind=='response' else 'change in occupancy logit')
        title = ('Activation response' if kind=='response' else 'Effect of halving one neuron')
        fig.suptitle('Pair %d | hidden layer %d | %s'%(pair+1,layer,title),fontsize=17,y=.99)
        note = ('Top view: maximum activation along y. Black outline: original occupied shape.' if kind=='response' else
                'Top view: signed change with largest magnitude along y. Red: more occupied; blue: less occupied.')
        fig.text(.5,.035,note,ha='center',fontsize=10)
        fig.text(.5,.015,'Rows: held-out near-surface response ranks (low / median / high). Scores use 3D points, not this projection.',ha='center',fontsize=9)
        fig.subplots_adjust(left=.07,right=.87,bottom=.09,top=.93,hspace=.34,wspace=.35)
        fig.savefig(out/('pair%d_layer%d_%s.png'%(pair+1,layer,kind)),facecolor='white')
        plt.close(fig)


def run(args):
    started=time.time(); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    (out/'figures').mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    source=Path(args.source_manifest)
    old=json.loads(source.read_text()); weights=weight_map(Path(args.weights_dir))
    train=torch.from_numpy(np.random.default_rng(SEED).uniform(-.5,.5,(2048,3)).astype('float32'))
    rng=np.random.default_rng(20261204)
    uniform=torch.from_numpy(rng.uniform(-.5,.5,(4096,3)).astype('float32'))
    random_perms=[rng.permutation(128) for _ in range(100)]
    grid=make_grid(40)
    allrows=[]; groups=[]; examples=[]; preservation=[]; inputs=[]; controls=[]
    for pair, ids in enumerate(old['pairs']):
        print('PAIR',pair+1,ids,flush=True)
        paths=[weights[ids[k]] for k in ('a','b')]
        originals=[load_state(p) for p in paths]
        a,b=[canonicalize_positive_scaling(s) for s in originals]
        aligned,perms=align_with_record(a,b,train,args.device)
        official=align_activation_signatures(a,b,train,args.device)
        assert all(torch.equal(aligned[k],official[k]) for k in aligned), 'matching implementation mismatch'
        # Known-equivalence control: permute A, then recover activation correspondence.
        shuffled=a
        for l in HIDDEN_LAYERS:
            shuffled=apply_hidden_permutation(shuffled,l,rng.permutation(128))
        recovered,_=align_with_record(a,shuffled,train,args.device)
        ac=hidden_activations(a,uniform,args.device); rc=hidden_activations(recovered,uniform,args.device)
        for l in HIDDEN_LAYERS:
            controls.append(dict(pair=pair+1,layer=l,heldout_r=mean(np.diag(correlation(ac[l],rc[l])))))
        base=[evaluate_logits(s,grid,args.device,8192) for s in (a,b)]
        surfaces=[]
        for endpoint in range(2):
            mesh=mesh_from_logits(base[endpoint],40)
            assert mesh is not None
            points=deterministic_surface_points(mesh,2048,20261204+pair*2+endpoint)
            points=np.clip(points+rng.normal(0,.01,points.shape),-.5,.5).astype('float32')
            surfaces.append(points)
        surface=torch.from_numpy(np.concatenate(surfaces))
        coords=torch.cat((uniform,surface))
        original_out=[evaluate_logits(s,coords,args.device,8192) for s in originals]
        aout,aha,_=fields(a,coords,args.device)
        bout,bha,_=fields(b,coords,args.device)
        aligned_out=evaluate_logits(aligned,coords,args.device,8192)
        for name,orig,new in [('A scaled',original_out[0],aout),('B aligned',original_out[1],aligned_out)]:
            preservation.append(dict(pair=pair+1,endpoint=name,max_abs_logit=float(np.max(np.abs(orig-new))),
                                     sign_error_rate=float(np.mean((orig>0)!=(new>0)))))
        traina=hidden_activations(a,train,args.device); trainb=hidden_activations(b,train,args.device)
        arrays=dict(coords=coords.numpy(),fit_coords=train.numpy(),a_logits=aout,b_logits=bout)
        pair_examples=[]
        for layer in HIDDEN_LAYERS:
            print('  layer',layer,'all 128 single-neuron interventions',flush=True)
            _,_,ae=fields(a,coords,args.device,layer,list(range(128)))
            _,_,be=fields(b,coords,args.device,layer,list(range(128)))
            arrays['a_activation_%d'%layer]=aha[layer]; arrays['b_activation_%d'%layer]=bha[layer]
            arrays['a_effect_%d'%layer]=ae; arrays['b_effect_%d'%layer]=be
            arrays['permutation_%d'%layer]=perms[layer]
            traincorr=correlation(traina[layer],trainb[layer])
            matrices={}
            for name,sl in [('uniform',slice(0,4096)),('surface',slice(4096,None))]:
                mats=dict(response_r=correlation(aha[layer][sl],bha[layer][sl]),
                          effect_cosine=cosine(ae[sl],be[sl]),
                          effect_abs_cosine=cosine(np.abs(ae[sl]),np.abs(be[sl])))
                matrices[name]=mats
                rr=np.arange(128); pp=perms[layer]
                row=dict(pair=pair+1,layer=layer,domain=name,fit_r=mean(traincorr[rr,pp]))
                for metric, mat in mats.items():
                    matched=mat[rr,pp]
                    row[metric]=mean(matched)
                    row[metric+'_valid']=int(np.isfinite(matched).sum())
                    row[metric+'_identity']=mean(np.diag(mat))
                    null=null_stats(mat,random_perms)
                    for k,v in null.items(): row[metric+'_random_'+k]=v
                valid=np.isfinite(mats['response_r'][rr,pp])&np.isfinite(mats['effect_cosine'][rr,pp])
                row['both_ge_08']=int(((mats['response_r'][rr,pp]>=.8)&(mats['effect_cosine'][rr,pp]>=.8)&valid).sum())
                row['both_valid']=int(valid.sum())
                row['opposite_effect']=int((mats['effect_cosine'][rr,pp]<0).sum())
                groups.append(row)
                for i,j in enumerate(pp):
                    record=dict(pair=pair+1,layer=layer,domain=name,a_neuron=i,b_neuron=int(j),fit_r=float(traincorr[i,j]),
                                a_response_std=float(aha[layer][sl,i].std()),b_response_std=float(bha[layer][sl,j].std()),
                                a_effect_rms=float(np.sqrt(np.mean(ae[sl,i]**2))),b_effect_rms=float(np.sqrt(np.mean(be[sl,j]**2))))
                    for metric,mat in mats.items(): record[metric]=float(mat[i,j])
                    allrows.append(record)
            # Deterministic low / median / high response examples, requiring measurable responses/effects.
            sm=matrices['surface']; pp=perms[layer]; rr=np.arange(128)
            valid=np.isfinite(sm['response_r'][rr,pp])&np.isfinite(sm['effect_cosine'][rr,pp])
            order=np.where(valid)[0]; order=order[np.argsort(sm['response_r'][order,pp[order]],kind='stable')]
            assert len(order)>=3
            selected=[int(order[0]),int(order[len(order)//2]),int(order[-1])]
            random_ids=random_perms[0].copy()
            statistics={}
            for idx in selected:
                j=int(pp[idx]); r=int(random_ids[idx])
                statistics[idx]={metric:float(mat[idx,j]) for metric,mat in sm.items()}
                statistics[idx].update({'random_'+metric:float(mat[idx,r]) for metric,mat in sm.items()})
                pair_examples.append(dict(pair=pair+1,layer=layer,a_neuron=idx,b_neuron=j,random_b_neuron=r,**statistics[idx]))
            ag,ah,ag_effect=fields(a,grid,args.device,layer,selected)
            bids=[int(pp[i]) for i in selected]+[int(random_ids[i]) for i in selected]
            bg,bh,bg_effect=fields(b,grid,args.device,layer,bids)
            plot_examples(out/'figures',pair,layer,selected,pp,random_ids,
                          (ag,ah,ag_effect,bg,bh,bg_effect),40,statistics)
            # Direct perturbation implementation audit against changing outgoing weights.
            idx=selected[1]
            changed={k:v.clone() for k,v in a.items()}
            changed['layers.%d.weight'%(layer+1)][:,idx]*=.5
            direct=fields(changed,coords[:512],args.device)[0]-aout[:512]
            maxerr=float(np.max(np.abs(direct-ae[:512,idx])))
            assert maxerr<1e-7, maxerr
            controls.append(dict(pair=pair+1,layer=layer,intervention_implementation_max_error=maxerr))
        np.savez_compressed(out/('pair%d_raw.npz'%(pair+1)),**arrays)
        examples.extend(pair_examples)
        inputs.extend([dict(pair=pair+1,endpoint=k,path=str(p),sha256=sha(p)) for k,p in zip(('a','b'),paths)])
        write_csv(out/'neuron_metrics.csv',allrows)
        write_json(out/'group_metrics.json',groups)
        print('PAIR COMPLETE',pair+1,'elapsed',round(time.time()-started,1),flush=True)
    summary={}
    for name in ('uniform','surface'):
        gs=[r for r in groups if r['domain']==name]
        summary[name]={k:mean([r[k] for r in gs]) for k in ('response_r','effect_cosine','effect_abs_cosine','response_r_random_mean','effect_cosine_random_mean','effect_abs_cosine_random_mean')}
        for k in ('both_ge_08','both_valid','opposite_effect','response_r_valid','effect_cosine_valid'):
            summary[name][k]=sum(r[k] for r in gs)
    write_json(out/'summary.json',dict(summary=summary,groups=groups,examples=examples,preservation=preservation,controls=controls,
                                     elapsed_seconds=time.time()-started))
    write_json(out/'manifest.json',dict(date='2026-12-04',pairs=old['pairs'],inputs=inputs,
        fit_seed=SEED,fit_points=2048,audit_seed=20261204,uniform_points=4096,
        surface_points=4096,surface_definition='2048 points per endpoint on 40^3 mesh, Gaussian sigma=.01, clipped to [-.5,.5]',
        attenuation_factor=.5,hidden_layers=[0,1,2],neurons_per_layer=128,random_permutations=100,
        intervention_precision='float64; original matching reproduced in float32',
        informative_response_std_min=1e-6,informative_effect_rms_min=1e-7,
        descriptive_threshold=.8,threshold_is_not_semantic_ground_truth=True,
        visual_selection='min/median/max near-surface response correlation among pairs with measurable response and intervention',
        original_manifest_sha256=sha(source),script_sha256=sha(__file__),common_sha256=sha(Path(__file__).parent/'common.py'),
        python_version=__import__('sys').version,torch_version=torch.__version__,numpy_version=np.__version__,
        device=args.device,gpu=torch.cuda.get_device_name(args.device) if args.device.startswith('cuda') else None,
        training_steps=0,backward_calls=0))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--weights-dir',required=True)
    p.add_argument('--source-manifest',required=True)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--device',default='cuda:3')
    run(p.parse_args())
