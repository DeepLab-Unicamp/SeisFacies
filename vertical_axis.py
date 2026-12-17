"""Explicit physical vertical coordinates; no time/depth conversion is performed.
Depth SEG-Y uses different project conventions. Confirm origin and spacing in UI.
"""
from __future__ import annotations
import re
import numpy as np


def decode_text_header(raw: bytes) -> str:
    texts=[raw.decode(c,errors='replace') for c in ('ascii','cp500','cp037')]
    return max(texts,key=lambda s:sum(32<=ord(c)<=126 for c in s)+5*len(re.findall(r'C\s?\d\d',s)))


def resolve_vertical_axis(ns, raw_interval, raw_delay=0, samples=None,
                          text_header='', domain='auto', origin_override=None,
                          step_override=None, depth_interval_mode='auto'):
    """Manual origin is ABSOLUTE source sample-zero coordinate, NOT an added shift.

    Auto depth dt interpretation is only a suggestion: raw<1000 -> native;
    raw>=1000 -> raw/1000 (legacy numeric convention). Explicit override is preferred.
    Depth origin is read from numeric DELRT by project convention, not a universal
    statement that the temporal DELRT field has metric units in the SEG-Y standard.
    """
    if int(ns)!=ns or ns<1:raise ValueError('Número de amostras inválido.')
    ns=int(ns)
    if domain not in ('auto','depth','time','unknown'):raise ValueError('Domínio inválido.')
    text=str(text_header).upper()
    if domain=='auto':
        dh=bool(re.search(r'\bPSDM\b|DEPTH\s*(DOMAIN|MIGRAT)|DOMAIN\s*[:=]\s*DEPTH',text))
        th=bool(re.search(r'\bPSTM\b|\bTWT\b|TIME\s*DOMAIN',text))
        domain='depth' if dh and not th else ('time' if th and not dh else 'unknown')
    a=None
    if samples is not None:
        a=np.asarray(samples,dtype=np.float64).reshape(-1)
        if len(a)<ns or not np.isfinite(a[:ns]).all() or (ns>1 and not np.all(np.diff(a[:ns])>0)):a=None
    if domain=='depth':
        if depth_interval_mode not in ('auto','native','legacy_x1000'):raise ValueError('Convenção de dz inválida.')
        mode=depth_interval_mode
        if mode=='auto':mode='legacy_x1000' if raw_interval>=1000 else 'native'
        sd=float(raw_interval)/(1000 if mode=='legacy_x1000' else 1)
        so=float(raw_delay)
    else:
        mode='legacy_x1000';sd=float(raw_interval)/1000
        if a is not None and ns>1:sd=float(np.median(np.diff(a[:ns])))
        so=float(a[0]) if a is not None else float(raw_delay)
    z0=float(origin_override) if origin_override is not None else so
    dz=float(step_override) if step_override is not None else sd
    if not np.isfinite(z0) or not np.isfinite(dz) or dz<=0:
        raise ValueError('Origem deve ser finita e incremento positivo. Informe os valores reais do projeto.')
    axis=z0+np.arange(ns,dtype=np.float64)*dz
    if ns>1 and not np.all(np.diff(axis)>0):raise ValueError('Eixo não representável com precisão suficiente.')
    unit='m' if domain=='depth' else ('ms' if domain=='time' else 'units')
    label='Depth (m)' if domain=='depth' else ('TWT (ms)' if domain=='time' else 'Vertical coordinate')
    meta=dict(vertical_domain=domain,vertical_unit=unit,vertical_label=label,
              raw_interval=int(raw_interval),delay0=float(raw_delay),vertical_start=z0,
              vertical_end=float(axis[-1]),vertical_step=dz,source_vertical_start=z0,
              source_vertical_step=dz,origin_overridden=origin_override is not None,
              step_overridden=step_override is not None,depth_interval_mode=depth_interval_mode,
              interval_interpretation=mode,suggested_origin=so,suggested_step=sd,text_header_hint=domain)
    return axis,meta


def validate_axis(axis,ns=None):
    a=np.asarray(axis,dtype=np.float64)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all():raise ValueError('Eixo inválido.')
    if ns is not None and len(a)!=int(ns):raise ValueError('Tamanho do eixo não corresponde ao volume.')
    if len(a)>1:
        dz=float(a[1]-a[0])
        if dz<=0 or not np.allclose(np.diff(a),dz,rtol=1e-7,atol=1e-7):
            raise ValueError('É necessário incremento regular e positivo.')
    return a
