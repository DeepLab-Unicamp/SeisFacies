"""Safe SEG-Y export/repair with explicit origin and categorical encoding.

Supported: fixed-length traces, 240-byte headers, classic SEG-Y rev0/1 and rev2
layouts without extended trace fields/trailers. Big/little endian. Unsupported
layouts fail explicitly rather than silently rewriting geometry. The depth use
of numeric DELRT is an explicit project interchange convention, not a universal
SEG-Y rule. Import the file as Depth/m with the physical dz in the QC sidecar.
"""
from __future__ import annotations
from pathlib import Path
import csv
import json
import os
import struct
import tempfile
import numpy as np
from vertical_axis import decode_text_header,validate_axis

FORMAT_BYTES={1:4,2:4,3:2,5:4,6:8,7:3,8:1,9:8,10:4,11:2,12:8,15:3,16:1}
ALLOWED_BINARY=set(range(16,18))|set(range(20,22))|set(range(24,26))|set(range(302,304))


def inspect_layout(path):
    """Read raw fixed-trace layout independently of segyio and of physical Z units."""
    path=Path(path);size=path.stat().st_size
    with path.open('rb') as f:prefix=f.read(3600)
    if len(prefix)!=3600:raise ValueError('Arquivo menor que 3600 bytes; não é um SEG-Y completo.')
    bh=prefix[3200:];matches=[]
    for en in ('>','<'):
        u16=lambda o:struct.unpack_from(en+'H',bh,o)[0]
        i16=lambda o:struct.unpack_from(en+'h',bh,o)[0]
        ns,dt,fmt,ext,rev=u16(20),u16(16),u16(24),i16(304),u16(300)
        if ns<1 or dt<1 or fmt not in FORMAT_BYTES or ext<0 or rev>0x0201:continue
        # Extended rates/counts and trace headers need a more complete rev2 parser.
        if rev>=0x0200 and (any(bh[60:96]) or any(bh[306:332])):continue
        start=3600+3200*ext;ts=240+ns*FORMAT_BYTES[fmt]
        if size<=start or (size-start)%ts:continue
        with path.open('rb') as f:f.seek(start);th=f.read(240)
        nt,dtth=struct.unpack_from(en+'HH',th,114)
        if nt not in (0,ns) or dtth not in (0,dt):continue
        matches.append(dict(path=str(path.resolve()),size=size,endian=en,ns=ns,
                            raw_interval=dt,format=fmt,ext_headers=ext,revision=rev,
                            data_start=start,trace_size=ts,trace_count=(size-start)//ts,
                            first_delay=struct.unpack_from(en+'h',th,108)[0],text=decode_text_header(prefix[:3200])))
    if len(matches)!=1:
        raise ValueError('Layout SEG-Y ambíguo/não suportado. Exige traços de tamanho fixo e headers de 240 bytes com contagens coerentes. Nenhuma saída foi gravada.')
    return matches[0]


def decode_trace(raw,fmt,en):
    dtypes={2:'i4',3:'i2',5:'f4',6:'f8',8:'i1',9:'i8',10:'u4',11:'u2',12:'u8',16:'u1'}
    if fmt in dtypes:return np.frombuffer(raw,dtype=en+dtypes[fmt]).astype(np.float64)
    if fmt==1:
        u=np.frombuffer(raw,dtype=en+'u4').astype(np.uint32)
        return np.where(u>>31,-1.,1.)*(u&0x00ffffff).astype(float)/(1<<24)*np.power(16.,((u>>24)&0x7f).astype(np.int32)-64)
    raise ValueError(f'Formato {fmt} não suportado pelo reparador.')


def encode_classes(values,nclasses,input_encoding='legacy'):
    """Return a copy. Legacy -1/NaN->0, 0..K-1->1..K. Never infer coding from range."""
    if int(nclasses)!=nclasses or not 1<=nclasses<=65535:raise ValueError('Número de classes inválido.')
    a=np.asarray(values);finite=np.isfinite(a)
    if np.isinf(a).any():raise ValueError('Há classes infinitas; resultado inválido.')
    if np.any(finite&(a!=np.rint(a))):raise ValueError('Classes devem ser inteiras. Não arredondar rótulos interpolados.')
    if input_encoding=='legacy':
        if np.any(finite&((a < -1)|(a >= nclasses))):raise ValueError(f'Esperado -1 ou classes 0..{nclasses-1}. Confira a codificação de entrada e K.')
        out=np.zeros(a.shape,dtype=np.float32);valid=finite&(a>=0);out[valid]=a[valid]+1
    elif input_encoding=='one_based':
        if np.any(finite&((a<0)|(a>nclasses))):raise ValueError(f'Esperado 0 ou classes 1..{nclasses}.')
        out=np.where(finite,a,0).astype(np.float32)
    else:raise ValueError('Codificação de entrada desconhecida.')
    return out


def _sampling_words(z0,dz,domain,source_dt,encoding='preserve'):
    if domain not in ('depth','time'):raise ValueError('Confirme domínio Depth/m ou Time/ms.')
    if not np.isfinite(z0) or abs(z0-round(z0))>1e-7 or not -32768<=z0<=32767:
        raise ValueError('Nesta convenção, a origem deve ser inteira entre -32768 e 32767. Nenhum truncamento foi feito.')
    if not np.isfinite(dz) or dz<=0:raise ValueError('Incremento deve ser positivo.')
    if domain=='time':scale,mode=1000.,'legacy_x1000'
    elif encoding=='preserve':
        if np.isclose(source_dt,dz,rtol=0,atol=1e-7):scale,mode=1.,'native'
        elif np.isclose(source_dt/1000.,dz,rtol=0,atol=1e-7):scale,mode=1000.,'legacy_x1000'
        else:raise ValueError('dz não corresponde ao header, nem a raw/1000. Escolha explicitamente a convenção de incremento de saída.')
    elif encoding=='native':scale,mode=1.,'native'
    elif encoding=='legacy_x1000':scale,mode=1000.,'legacy_x1000'
    else:raise ValueError('Convenção de incremento desconhecida.')
    raw=dz*scale
    if abs(raw-round(raw))>1e-7 or not 1<=raw<=65535:raise ValueError('O incremento não cabe exatamente no header com esta convenção; nada foi truncado.')
    return int(round(z0)),int(round(raw)),mode


def _check_source_header(th,m):
    ns,dt=struct.unpack_from(m['endian']+'HH',th,114)
    delay=struct.unpack_from(m['endian']+'h',th,108)[0]
    scalar=struct.unpack_from(m['endian']+'h',th,214)[0]
    if ns not in (0,m['ns']) or dt not in (0,m['raw_interval']):raise ValueError('Amostragem variável/incoerente entre traços.')
    if delay!=m['first_delay']:raise ValueError('Traços com origens verticais diferentes; não é seguro impor uma única origem ao cubo.')
    if scalar not in (0,1):raise ValueError('Scalar temporal diferente de 0/1. Exige tratamento explícito antes de corrigir origem.')


def _write_verify(output,source,tids,get_trace,z0,dz,domain,encoding,nclasses=None,
                  iline_byte=189,xline_byte=193,on_progress=None,description='',window=None):
    """Write to temporary file; reread ALL headers/values before publishing output."""
    meta=inspect_layout(source);srcpath=Path(source).resolve();out=Path(output).resolve()
    if out==srcpath or (out.exists() and os.path.samefile(srcpath,out)):raise ValueError('A entrada não pode ser sobrescrita.')
    if out.exists():raise FileExistsError(f'A saída já existe: {out}. Escolha outro nome.')
    for suffix in ('.qc.json','.classes.csv','.classes_by_inline.csv'):
        if Path(str(out)+suffix).exists():raise FileExistsError('Já existe relatório para esse nome de saída; escolha um nome novo.')
    tids=np.asarray(tids,dtype=np.int64)
    if tids.ndim!=1 or not len(tids) or np.any(np.diff(tids)<=0) or tids[0]<0 or tids[-1]>=meta['trace_count']:
        raise ValueError('Mapa de traços inválido: índices devem ser únicos, crescentes e dentro da entrada.')
    for b in (iline_byte,xline_byte):
        if not 1<=int(b)<=237:raise ValueError('Byte IL/XL inválido.')
    delay,dt,mode=_sampling_words(z0,dz,domain,meta['raw_interval'],encoding)
    en=meta['endian'];out.parent.mkdir(parents=True,exist_ok=True)
    with open(source,'rb') as f:original_prefix=f.read(meta['data_start'])
    prefix=bytearray(original_prefix)
    for off,value in [(3216,dt),(3220,meta['ns']),(3224,5),(3502,1)]:struct.pack_into(en+'H',prefix,off,value)
    fd,tmp=tempfile.mkstemp(prefix=out.name+'.partial_',dir=out.parent);os.close(fd)
    def tick(p,msg):
        if on_progress:on_progress(p,msg)
    counts=np.zeros(nclasses+1 if nclasses is not None else 0,dtype=np.int64)
    per_il={};vf=vl=vmin=vmax=None;changed=0
    try:
        with open(source,'rb',buffering=4*1024*1024) as src,open(tmp,'wb',buffering=16*1024*1024) as dst:
            dst.write(prefix)
            for j,tid in enumerate(tids):
                src.seek(meta['data_start']+int(tid)*meta['trace_size']);th=src.read(240)
                if len(th)!=240:raise IOError('Trace header incompleto.')
                _check_source_header(th,meta)
                new=bytearray(th);struct.pack_into(en+'h',new,108,delay);struct.pack_into(en+'HH',new,114,meta['ns'],dt)
                changed+=int(bytes(new)!=th)
                arr=np.asarray(get_trace(j,int(tid)),dtype=np.float32)
                if arr.shape!=(meta['ns'],):raise ValueError('Tamanho do traço de saída incompatível.')
                if nclasses is not None:
                    encode_classes(arr,nclasses,'one_based')
                    if not np.isfinite(arr).all():raise ValueError('Rótulos exportados devem ser finitos.')
                dst.write(new);dst.write(arr.astype(en+'f4',copy=False).tobytes())
                if j%512==0:tick(60*(j+1)/len(tids),'Gravando cópia SEG-Y…')
        cm=inspect_layout(tmp)
        if (cm['ns'],cm['raw_interval'],cm['first_delay'],cm['trace_count'],cm['format'])!=(meta['ns'],dt,delay,len(tids),5):
            raise ValueError('QC falhou: origem/amostragem/contagem gravada não corresponde ao esperado.')
        end=cm['first_delay']+(cm['ns']-1)*cm['raw_interval']/(1000 if mode=='legacy_x1000' else 1)
        expected_end=float(z0)+(meta['ns']-1)*float(dz)
        if not np.isclose(end,expected_end,rtol=0,atol=1e-6):raise ValueError('QC falhou: coordenada final divergente.')
        with open(source,'rb',buffering=4*1024*1024) as src,open(tmp,'rb',buffering=16*1024*1024) as dst:
            pp=dst.read(cm['data_start'])
            for k,(a,b) in enumerate(zip(original_prefix,pp)):
                if a!=b and not (3200<=k<3600 and k-3200 in ALLOWED_BINARY):raise ValueError(f'QC: alteração não autorizada no cabeçalho, byte {k+1}.')
            for j,tid in enumerate(tids):
                th=dst.read(240);raw=dst.read(4*meta['ns'])
                src.seek(meta['data_start']+int(tid)*meta['trace_size']);oth=src.read(240)
                if len(raw)!=4*meta['ns']:raise IOError('QC: saída truncada.')
                if th[:108]!=oth[:108] or th[110:114]!=oth[110:114] or th[118:]!=oth[118:]:
                    raise ValueError(f'QC: bytes não verticais do traço {tid} foram alterados.')
                if struct.unpack_from(en+'h',th,108)[0]!=delay or struct.unpack_from(en+'HH',th,114)!=(meta['ns'],dt):
                    raise ValueError('QC: origem/incremento divergente entre traços.')
                arr=np.frombuffer(raw,dtype=en+'f4')
                if not np.array_equal(arr,np.asarray(get_trace(j,int(tid)),dtype=np.float32),equal_nan=True):
                    raise ValueError(f'QC: valores do traço {tid} não correspondem ao resultado esperado.')
                finite=arr[np.isfinite(arr)]
                if len(finite):
                    amin,amax=float(finite.min()),float(finite.max())
                    vmin=amin if vmin is None else min(vmin,amin);vmax=amax if vmax is None else max(vmax,amax)
                if nclasses is not None:
                    cc=np.bincount(arr.astype(np.int32),minlength=nclasses+1);counts+=cc
                    il=struct.unpack_from(en+'i',th,int(iline_byte)-1)[0]
                    if il not in per_il:per_il[il]=np.zeros(nclasses+1,dtype=np.int64)
                    per_il[il]+=cc
                    valid=np.flatnonzero(arr>0)
                    if len(valid):
                        vf=int(valid[0]) if vf is None else min(vf,int(valid[0]));vl=int(valid[-1]) if vl is None else max(vl,int(valid[-1]))
                if j%512==0:tick(60+40*(j+1)/len(tids),'QC: relendo cabeçalhos e amostras…')
        r=dict(version='2.4',status='PASS',source=str(srcpath),output=str(out),description=description,
               domain=domain,unit='m' if domain=='depth' else 'ms',vertical_start=float(z0),
               vertical_end=expected_end,vertical_step=float(dz),sample_count=meta['ns'],trace_count=len(tids),
               sample_format=5,byte_order='big' if en=='>' else 'little',interval_encoding=mode,raw_interval=dt,
               first_sample_header_value=delay,nclasses=nclasses,
               class_encoding='0=unclassified;1..K=classes' if nclasses is not None else None,
               class_counts=counts.tolist() if nclasses is not None else None,minimum=vmin,maximum=vmax,
               classified_vertical_min=None if vf is None else float(z0+vf*dz),
               classified_vertical_max=None if vl is None else float(z0+vl*dz),loaded_sample_window=window,
               trace_headers_changed=changed,
               checks=['all samples match expected result','all trace headers checked','nonvertical bytes unchanged',
                       'textual headers unchanged','physical origin/spacing/end verified'],
               allowed_header_changes=['binary interval/ns/format/fixed flag','trace DELRT numeric origin 109–110, ns 115–116, interval 117–118'],
               caveat='Depth/m and physical dz must be specified at import. Numeric depth origin in DELRT is a project convention; visualization in HRS/Petrel is not tested by this QC.')
        with open(tmp+'.qc.json','w',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2,allow_nan=False)
        if nclasses is not None:
            with open(tmp+'.classes.csv','w',newline='',encoding='utf-8-sig') as f:
                w=csv.writer(f);w.writerow(['export_value','internal_label','meaning','samples'])
                w.writerow([0,-1,'nao_classificado',counts[0]])
                for c in range(1,nclasses+1):w.writerow([c,c-1,f'classe_{c}',counts[c]])
            with open(tmp+'.classes_by_inline.csv','w',newline='',encoding='utf-8-sig') as f:
                w=csv.writer(f);w.writerow(['inline']+[f'value_{c}' for c in range(nclasses+1)])
                for il in sorted(per_il):w.writerow([il]+per_il[il].tolist())
        if out.exists():raise FileExistsError('Outro processo criou a saída enquanto a exportação era executada.')
        os.replace(tmp,out)
        for suffix in ('.qc.json','.classes.csv','.classes_by_inline.csv'):
            if os.path.exists(tmp+suffix):os.replace(tmp+suffix,str(out)+suffix)
        tick(100,'SEG-Y gravado e QC concluído.')
        return r
    except Exception:
        for suffix in ('','.qc.json','.classes.csv','.classes_by_inline.csv'):
            try:os.remove(tmp+suffix)
            except FileNotFoundError:pass
        raise


def export_result(output,volume,source,trace_index_grid,vertical_axis,read_meta,
                  is_classes=False,nclasses=None,interval_encoding='preserve',
                  iline_byte=189,xline_byte=193,on_progress=None):
    """Insert loaded window in full source vertical extent; original trace order."""
    vol=np.asarray(volume) # No full-volume float32 conversion of labels.
    if vol.ndim!=3:raise ValueError('Volume deve ser 3D.')
    a=validate_axis(vertical_axis,vol.shape[2]);m=inspect_layout(source)
    s0=int(read_meta.get('sample_start_idx',0));z0=float(read_meta['source_vertical_start']);dz=float(read_meta['source_vertical_step'])
    if s0<0 or s0+vol.shape[2]>m['ns']:raise ValueError('Recorte vertical fora do arquivo de origem.')
    expected=z0+(s0+np.arange(vol.shape[2]))*dz
    if not np.allclose(a,expected,rtol=0,atol=1e-6):raise ValueError('Exportação bloqueada: eixo do resultado diverge da origem/incremento confirmados. Não altere somente a legenda.')
    idx=np.asarray(trace_index_grid)
    if idx.shape!=vol.shape[:2] or not np.issubdtype(idx.dtype,np.integer):raise ValueError('Mapa de traços incompatível.')
    flat=np.flatnonzero(idx.ravel()>=0);ids=idx.ravel()[flat];order=np.argsort(ids);ids=ids[order];flat=flat[order]
    if is_classes and nclasses is None:raise ValueError('Informe K para volumes de classes.')
    def get_trace(j,tid):
        i,k=np.unravel_index(flat[j],idx.shape)
        out=np.full(m['ns'],0 if is_classes else np.nan,dtype=np.float32)
        out[s0:s0+vol.shape[2]]=encode_classes(vol[i,k],nclasses) if is_classes else vol[i,k]
        return out
    return _write_verify(output,source,ids,get_trace,z0,dz,read_meta['vertical_domain'],interval_encoding,
                         nclasses=nclasses if is_classes else None,iline_byte=iline_byte,xline_byte=xline_byte,
                         on_progress=on_progress,description='SeisFacies result',window=[s0,s0+vol.shape[2]])


def repair_existing_classes(source,output,z0,dz,nclasses=6,input_encoding='legacy',
                            interval_encoding='preserve',iline_byte=189,xline_byte=193,on_progress=None):
    """Repair georeference and label coding, no reclassification or resampling."""
    m=inspect_layout(source)
    if m['format'] not in (1,2,3,5,6,8,9,10,11,12,16):raise ValueError('Formato de amostras não suportado para reparo.')
    with open(source,'rb',buffering=4*1024*1024) as f:
        def get_trace(j,tid):
            f.seek(m['data_start']+tid*m['trace_size']+240)
            raw=f.read(m['ns']*FORMAT_BYTES[m['format']])
            return encode_classes(decode_trace(raw,m['format'],m['endian']),nclasses,input_encoding)
        return _write_verify(output,source,np.arange(m['trace_count'],dtype=np.int64),get_trace,
                             float(z0),float(dz),'depth',interval_encoding,nclasses,iline_byte,xline_byte,
                             on_progress,description='Repair existing classes; '+input_encoding)
