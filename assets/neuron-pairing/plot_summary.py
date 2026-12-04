#!/usr/bin/env python3
import json
import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=Path(sys.argv[1]); s=json.loads((p/'summary.json').read_text())
rows=list(csv.DictReader((p/'neuron_metrics.csv').open()))
fig,axes=plt.subplots(1,3,figsize=(15,4.8),dpi=155)
for ax,key,title in zip(axes[:2],['response_r','effect_cosine'],['Response similarity','Intervention similarity (signed)']):
    matrix=np.full((3,4),np.nan)
    for g in s['groups']:
        if g['domain']=='surface': matrix[g['layer'],g['pair']-1]=g[key]
    im=ax.imshow(matrix,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto')
    ax.set_xticks(range(4)); ax.set_xticklabels(['Pair %d'%i for i in range(1,5)])
    ax.set_yticks(range(3)); ax.set_yticklabels(['Hidden 0','Hidden 1','Hidden 2'])
    ax.set_title(title,fontweight='bold',fontsize=12)
    for l in range(3):
        for i in range(4):ax.text(i,l,'%.3f'%matrix[l,i],ha='center',va='center',fontsize=13)
    fig.colorbar(im,ax=ax,shrink=.8)
for l,color in enumerate(['#2878b5','#d6782b','#7356a5']):
    rs=[r for r in rows if r['domain']=='surface' and int(r['layer'])==l]
    xy=np.array([[float(r['response_r']),float(r['effect_cosine'])] for r in rs])
    xy=xy[np.isfinite(xy).all(axis=1)]
    axes[2].scatter(xy[:,0],xy[:,1],s=10,alpha=.45,color=color,label='Hidden %d'%l)
axes[2].axhline(0,color='#aaaaaa',lw=.7)
axes[2].axvline(.8,color='#777777',ls='--',lw=.8)
axes[2].axhline(.8,color='#777777',ls='--',lw=.8)
axes[2].set(xlim=(-1,1),ylim=(-1,1),xlabel='Held-out activation correlation',ylabel='Signed intervention cosine')
axes[2].set_title('Do similar responses imply similar effects?',fontweight='bold',fontsize=11)
axes[2].legend(fontsize=8,loc='lower left')
fig.suptitle('Neuron pairing audit | unseen points near both shapes | 4 network pairs',fontsize=16,fontweight='bold')
fig.text(.5,.035,'Each heatmap cell: mean over informative neuron pairs. Each dot: one measurable pair (649 total).',ha='center',fontsize=10)
fig.text(.5,.005,'Dashed 0.8 thresholds are descriptive, not a semantic correctness test. Unresponsive pairs are excluded, not marked correct.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.07,1,.93))
fig.savefig(p/'figures'/'audit_summary.png',facecolor='white')
plt.close(fig)
