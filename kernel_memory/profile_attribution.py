"""Full launch inventory; never infer a whole program from the last CSV row."""
import math
import numbers
import pandas as pd
from pathlib import Path

RESERVED='__profile_attribution__'
DURATION='gpu__time_duration.sum'


def load_launches(path):
    path=Path(path)
    lines=path.read_text().splitlines()
    header=next(i for i,line in enumerate(lines) if line.lstrip().startswith(('"ID",','ID,')))
    frame=pd.read_csv(path,skiprows=header,low_memory=False)
    # NCU's first record contains units. IDs are numeric in actual launch rows.
    frame=frame[pd.to_numeric(frame['ID'],errors='coerce').notna()].copy()
    for name in frame.columns:
        if name not in ('Kernel Name','Process Name','Host Name'):
            numeric=pd.to_numeric(frame[name].astype(str).str.replace(',','',regex=False),errors='coerce')
            if numeric.notna().any():frame[name]=numeric
    return frame


def attribute(frame,*,capture_complete,dominance=.8):
    """Preserve every launch; multi-kernel mixtures require duration evidence.

    A dominant kernel's state is a conditional component state, never a claim
    that the whole program is single-kernel. Unknown durations block selection.
    """
    launches=[]
    for _,row in frame.iterrows():
        values={k:float(v) for k,v in row.items() if k not in ('ID','Kernel Name') and isinstance(v,numbers.Real) and math.isfinite(v)}
        launches.append({'id':int(row['ID']),'kernel':str(row['Kernel Name']),'metrics':values})
    names=sorted({r['kernel'] for r in launches});durations={n:0. for n in names};known=bool(launches)
    for r in launches:
        duration=r['metrics'].get(DURATION)
        if duration is None or duration<=0:known=False
        else:durations[r['kernel']]+=duration
    total=sum(durations.values());dominant=max(durations,key=durations.get) if total and known else None
    fraction=durations[dominant]/total if dominant else None
    selected=dominant if capture_complete and dominant and fraction>=dominance else None
    # No duration or incomplete range means no retrieval eligibility, even if
    # parsing happened to produce only a single row.
    metadata={'version':'launch-attribution-v1','capture_complete':bool(capture_complete),
              'status':'dominant_component_observed' if selected else 'unattributed',
              'kernel_names':names,'launch_count':len(launches),'duration_known':known,
              'duration_by_kernel':durations,'selected_kernel':selected,
              'selected_duration_fraction':fraction,'dominance_threshold':dominance,
              'launches':launches,'scope':'one steady-state invocation; component metrics are not end-to-end timing'}
    metrics={}
    for name in names:
        group=[r for r in launches if r['kernel']==name]
        # Duration-weight component counters only; retain raw launches to audit.
        keys=set.intersection(*(set(r['metrics']) for r in group))
        weight=sum(r['metrics'].get(DURATION,0) for r in group)
        metrics[name]={k:sum(r['metrics'][k]*r['metrics'].get(DURATION,0) for r in group)/weight for k in keys} if weight else dict(group[-1]['metrics'])
    metrics[RESERVED]=metadata
    return metrics


def selected_metrics(metrics):
    meta=metrics.get(RESERVED) or {}
    if meta.get('capture_complete') and meta.get('status')=='dominant_component_observed':
        return metrics.get(meta.get('selected_kernel'),{})
    return {}
