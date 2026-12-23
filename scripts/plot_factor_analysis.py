"""Plot already-audited factor results in a separate analysis environment."""
import argparse
import json
import math
from pathlib import Path


def plot(directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report=json.loads((directory/'factor_analysis.json').read_text())
    labels={'loop_dynamic':'Dynamic reduction loop','tile_n64':'N tile: 128 → 64',
            'tile_k32':'K tile: 64 → 32','warps4':'Warps: 8 → 4','stages3':'Stages: 2 → 3',
            'index_factored':'Factored index expression','tiles_n64_k32':'N + K tile changes',
            'full_candidate':'Full archived candidate'}
    fig,axis=plt.subplots(figsize=(9,5.2))
    bounds=[]
    for index,row in enumerate(report['variants']):
        y=len(report['variants'])-1-index;mean=row['geomean']
        if mean is None:
            axis.text(1.02,y,'unavailable',transform=axis.get_yaxis_transform(),va='center');continue
        interval=row['log_t_interval_95']
        color='#176b69' if mean>1.02 else '#af3b34' if mean<1/1.02 else '#666666'
        if interval:
            lo,hi=interval;bounds.extend(interval)
            axis.errorbar(mean,y,xerr=[[mean-lo],[hi-mean]],fmt='o',color=color,capsize=3,markersize=6)
        else:axis.plot(mean,y,'o',color=color)
        bounds.append(mean)
        samples=row['sessions'];positions=[y+(i-(len(samples)-1)/2)*.08 for i in range(len(samples))]
        axis.scatter([s['ratio'] for s in samples],positions,s=13,color=color,alpha=.6)
        axis.text(1.02,y,f'{mean:.3f}× ({row["valid"]}/3)',transform=axis.get_yaxis_transform(),va='center',fontsize=9)
    axis.set_yticks(range(len(report['variants'])))
    axis.set_yticklabels([labels.get(row['variant'],row['variant']) for row in reversed(report['variants'])])
    axis.axvline(1,color='#444444',linestyle='--',linewidth=1);axis.set_xscale('log')
    if bounds:axis.set_xlim(10**math.floor(math.log10(min(bounds))),10**math.ceil(math.log10(max(bounds))))
    axis.set_xlabel('Parent latency / variant latency (higher is faster)')
    axis.set_title('Task 66: isolated code interventions',loc='left',fontweight='bold');axis.grid(axis='x',alpha=.2)
    fig.text(.02,.015,'Three planned fresh-process paired sessions per variant; exploratory log-t intervals. IEEE FP32, NVIDIA A30.\nExact implementation effects only; not memory causality or a full factorial design.',fontsize=8)
    fig.tight_layout(rect=(0,.085,.88,1))
    fig.savefig(directory/'factor_effects.png',dpi=180)
    fig.savefig(directory/'factor_effects.svg');plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--analysis-dir',type=Path,required=True)
    plot(parser.parse_args().analysis_dir)
