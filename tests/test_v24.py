from __future__ import annotations
import ast
import hashlib
from pathlib import Path
import struct
import types
import os
import numpy as np
import pytest
from segy_export_v24 import inspect_layout,export_result,repair_existing_classes,encode_classes
from vertical_axis import resolve_vertical_axis,decode_text_header
ROOT=Path(__file__).resolve().parents[1]


def make_fixture(path,endian='>',dt=2000,delay=0,ns=801,fmt=5,ext=0,text_encoding='ascii',custom=False):
    """Independent fixture construction, NOT production export code."""
    ni,nx=3,5;i,j,k=np.indices((ni,nx,ns))
    labels=((i*2+j+k//17)%6).astype(np.float32);labels[:,:,11:15]=-1
    ilbyte,xlbyte=(9,21) if custom else (189,193)
    txt=''.join((f'C{q:02d} PSDM TEST; origin may be supplied by project' if q==1 else f'C{q:02d}').ljust(80) for q in range(1,41)).encode(text_encoding)
    bh=bytearray(400);struct.pack_into(endian+'HHHHH',bh,16,dt,dt,ns,ns,fmt)
    struct.pack_into(endian+'HHh',bh,300,0x0100,1,ext);ths=[]
    with open(path,'wb') as f:
        f.write(txt);f.write(bh)
        for n in range(ext):f.write(f'EXTENDED HEADER {n}'.ljust(3200).encode('ascii'))
        for ii in range(ni):
            for jj in range(nx):
                th=bytearray(240);struct.pack_into(endian+'i',th,0,ii*nx+jj+1)
                struct.pack_into(endian+'h',th,28,1);struct.pack_into(endian+'h',th,70,-100)
                struct.pack_into(endian+'i',th,180,78000000+ii*2500)
                struct.pack_into(endian+'i',th,184,875000000+jj*1250)
                struct.pack_into(endian+'i',th,ilbyte-1,3149+ii)
                struct.pack_into(endian+'i',th,xlbyte-1,6500+jj)
                struct.pack_into(endian+'h',th,108,delay);struct.pack_into(endian+'HH',th,114,ns,dt)
                th[224:240]=b'PRESERVE_MY_BYTES'[:16]
                f.write(th);ths.append(bytes(th));vals=labels[ii,jj]
                if fmt==5:raw=vals.astype(endian+'f4').tobytes()
                elif fmt==2:raw=vals.astype(endian+'i4').tobytes()
                elif fmt==1:
                    words=[0 if x==0 else ((0x80000000 if x<0 else 0)|(65<<24)|int(abs(x)*(1<<20))) for x in vals]
                    raw=np.asarray(words,dtype=endian+'u4').tobytes()
                else:raise ValueError
                f.write(raw)
    return labels,np.arange(ni*nx,dtype=np.int64).reshape(ni,nx),ths


def independent_read(path,endian='>'):
    """Second binary parser in tests, independent of production inspector/axis."""
    with open(path,'rb') as f:
        txt=f.read(3200);bh=f.read(400);ns=struct.unpack_from(endian+'H',bh,20)[0]
        ext=struct.unpack_from(endian+'h',bh,304)[0];f.read(3200*ext);hs=[];a=[]
        while True:
            h=f.read(240)
            if not h:break
            assert len(h)==240;v=np.frombuffer(f.read(4*ns),dtype=endian+'f4').copy();assert len(v)==ns
            hs.append(h);a.append(v)
    return txt,bh,hs,np.array(a)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rm(s0=0,domain='depth',z0=4000,dz=2):
    return dict(sample_start_idx=s0,source_vertical_start=z0,source_vertical_step=dz,vertical_domain=domain)


@pytest.mark.parametrize('endian',['>','<'])
@pytest.mark.parametrize('dt,mode',[(2000,'legacy_x1000'),(2,'native')])
def test_missing_origin_repair_and_classes(tmp_path,endian,dt,mode):
    src=tmp_path/'s.sgy';out=tmp_path/'o.sgy';lab,idx,hs=make_fixture(src,endian=endian,dt=dt)
    before=sha(src);r=repair_existing_classes(src,out,4000,2,6)
    assert sha(src)==before;txt,bh,hh,a=independent_read(out,endian)
    np.testing.assert_array_equal(a.reshape(lab.shape),np.where(lab<0,0,lab+1))
    assert r['vertical_start']==4000 and r['vertical_end']==5600 and r['interval_encoding']==mode
    assert r['classified_vertical_max']==5600 and set(np.unique(a))==set(range(7))
    for old,new in zip(hs,hh):
        assert struct.unpack_from(endian+'h',new,108)[0]==4000
        assert old[:108]==new[:108] and old[110:]==new[110:]
    assert txt==src.read_bytes()[:3200] and sum(r['class_counts'])==lab.size
    assert Path(str(out)+'.qc.json').exists()
    assert '3150' in Path(str(out)+'.classes_by_inline.csv').read_text(encoding='utf-8-sig')


@pytest.mark.parametrize('fmt',[1,2,5])
def test_supported_source_sample_formats(tmp_path,fmt):
    src=tmp_path/'s.sgy';out=tmp_path/'o.sgy';lab,_,_=make_fixture(src,fmt=fmt)
    repair_existing_classes(src,out,4000,2,6)
    np.testing.assert_array_equal(independent_read(out)[3].reshape(lab.shape),np.where(lab<0,0,lab+1))


def test_no_double_vertical_offset(tmp_path):
    s=tmp_path/'s.sgy';o=tmp_path/'o.sgy';_,_,hs=make_fixture(s,delay=4000)
    r=repair_existing_classes(s,o,4000,2,6)
    assert r['trace_headers_changed']==0 and independent_read(o)[2]==hs


def test_explicit_already_one_based_input(tmp_path):
    a=tmp_path/'a.sgy';b=tmp_path/'b.sgy';c=tmp_path/'c.sgy';make_fixture(a)
    repair_existing_classes(a,b,4000,2,6);repair_existing_classes(b,c,4000,2,6,'one_based')
    assert sha(b)==sha(c)
    with pytest.raises(ValueError):repair_existing_classes(b,tmp_path/'wrong.sgy',4000,2,6,'legacy')


def test_spatial_vertical_crops_and_absent_bin(tmp_path):
    s=tmp_path/'s.sgy';o=tmp_path/'o.sgy';lab,idx,hs=make_fixture(s)
    subidx=idx[[0,2]][:,[1,4]].copy();subidx[1,0]=-1
    sub=lab[[0,2]][:,[1,4],100:401];z=4000+np.arange(100,401)*2
    r=export_result(o,sub,s,subidx,z,rm(100),True,6)
    _,_,hh,data=independent_read(o)
    assert data.shape==(3,801) and np.all(data[:,:100]==0) and np.all(data[:,401:]==0)
    assert r['vertical_end']==5600 and r['classified_vertical_min']==4200 and r['classified_vertical_max']==4800
    for j,tid in enumerate([1,4,14]):
        np.testing.assert_array_equal(data[j,100:401],encode_classes(lab.reshape(15,801)[tid,100:401],6))
        assert hh[j][:108]==hs[tid][:108] and hh[j][110:]==hs[tid][110:]


def test_diverging_axis_blocked(tmp_path):
    s=tmp_path/'s.sgy';o=tmp_path/'o.sgy';lab,idx,_=make_fixture(s)
    with pytest.raises(ValueError,match='eixo do resultado diverge'):export_result(o,lab,s,idx,np.arange(801)*2,rm(),True,6)
    assert not o.exists()


def test_duplicate_trace_index_blocked(tmp_path):
    s=tmp_path/'s.sgy';o=tmp_path/'o.sgy';lab,idx,_=make_fixture(s);idx[0,0]=idx[0,1]
    with pytest.raises(ValueError):export_result(o,lab,s,idx,4000+np.arange(801)*2,rm(),True,6)
    assert not o.exists()


def test_source_and_existing_output_protected(tmp_path):
    s=tmp_path/'s.sgy';make_fixture(s);before=sha(s)
    with pytest.raises(ValueError):repair_existing_classes(s,s,4000,2,6)
    assert sha(s)==before
    o=tmp_path/'o.sgy';o.write_bytes(b'KEEP')
    with pytest.raises(FileExistsError):repair_existing_classes(s,o,4000,2,6)
    assert o.read_bytes()==b'KEEP'


@pytest.mark.parametrize('z0,dz,mode',[(4000.25,2,'preserve'),(40000,2,'preserve'),(4000,0,'preserve'),(4000,3,'preserve'),(4000,.5,'native')])
def test_unrepresentable_sampling_fails(tmp_path,z0,dz,mode):
    s=tmp_path/'s.sgy';o=tmp_path/'o.sgy';make_fixture(s)
    with pytest.raises(ValueError):repair_existing_classes(s,o,z0,dz,6,interval_encoding=mode)
    assert not o.exists()


def test_fractional_step_legacy(tmp_path):
    s=tmp_path/'s.sgy';o=tmp_path/'o.sgy';make_fixture(s,dt=500)
    r=repair_existing_classes(s,o,4000,.5,6);assert r['vertical_end']==4400 and r['raw_interval']==500


@pytest.mark.parametrize('bad',[-2,6,1.25,np.inf])
def test_invalid_classes_fail_atomically(tmp_path,bad):
    s=tmp_path/'s.sgy';o=tmp_path/'o.sgy';lab,idx,_=make_fixture(s);lab[-1,-1,-1]=bad
    with pytest.raises(ValueError):export_result(o,lab,s,idx,4000+np.arange(801)*2,rm(),True,6)
    assert not o.exists() and not list(tmp_path.glob('*.partial_*'))


def test_nan_minus_one_not_lost_class_zero():
    a=np.array([-1,np.nan,0,1,5],np.float32)
    np.testing.assert_array_equal(encode_classes(a,6),[0,0,1,2,6]);assert a[2]==0


def test_all_unclassified_volume(tmp_path):
    s=tmp_path/'s.sgy';o=tmp_path/'o.sgy';lab,idx,_=make_fixture(s);lab[:]=-1
    r=export_result(o,lab,s,idx,4000+np.arange(801)*2,rm(),True,6)
    assert r['classified_vertical_min'] is None and r['class_counts'][0]==lab.size


def test_continuous_time_volume_not_renumbered(tmp_path):
    s=tmp_path/'s.sgy';o=tmp_path/'o.sgy';lab,idx,_=make_fixture(s,delay=1000);v=lab*.12345
    r=export_result(o,v,s,idx,1000+np.arange(801)*2,rm(domain='time',z0=1000))
    np.testing.assert_array_equal(independent_read(o)[3].reshape(v.shape),v)
    assert r['unit']=='ms' and r['class_encoding'] is None


@pytest.mark.parametrize('encoding',['ascii','cp500'])
def test_text_extended_and_custom_headers(tmp_path,encoding):
    s=tmp_path/'s.sgy';o=tmp_path/'o.sgy';make_fixture(s,text_encoding=encoding,ext=1,custom=True)
    repair_existing_classes(s,o,4000,2,6,iline_byte=9,xline_byte=21)
    assert s.read_bytes()[:3200]==o.read_bytes()[:3200]
    assert s.read_bytes()[3600:6800]==o.read_bytes()[3600:6800]
    assert 'PSDM' in inspect_layout(o)['text']
    assert '3150' in Path(str(o)+'.classes_by_inline.csv').read_text(encoding='utf-8-sig')


def test_variable_origin_rejected(tmp_path):
    s=tmp_path/'s.sgy';o=tmp_path/'o.sgy';make_fixture(s)
    with s.open('r+b') as f:f.seek(3600+(240+801*4)*14+108);f.write(struct.pack('>h',12))
    with pytest.raises(ValueError,match='origens verticais diferentes'):repair_existing_classes(s,o,4000,2,6)
    assert not o.exists()


def test_temporal_scalar_rejected(tmp_path):
    s=tmp_path/'s.sgy';o=tmp_path/'o.sgy';make_fixture(s)
    with s.open('r+b') as f:f.seek(3600+214);f.write(struct.pack('>h',-10))
    with pytest.raises(ValueError,match='Scalar temporal'):repair_existing_classes(s,o,4000,2,6)
    assert not o.exists()


@pytest.mark.parametrize('raw,mode',[(2,'native'),(2000,'legacy_x1000')])
def test_depth_axis_not_using_time_scaling(raw,mode):
    a,m=resolve_vertical_axis(801,raw,0,np.arange(801)*raw/1000,'PSDM','depth',4000,2)
    assert a[0]==4000 and a[-1]==5600 and m['origin_overridden']
    b,_=resolve_vertical_axis(801,raw,4000,4000+np.arange(801)*raw/1000,'PSDM','depth',depth_interval_mode=mode)
    np.testing.assert_array_equal(a,b)


def test_auto_domain_not_confusing_xy_units():
    a,m=resolve_vertical_axis(11,4000,1500,1500+np.arange(11)*4,'TWT; UTM IN METERS')
    assert m['vertical_domain']=='time' and a[0]==1500 and a[-1]==1540
    _,m=resolve_vertical_axis(11,4000,0,None,'UTM IN METERS');assert m['vertical_domain']=='unknown'


def extract_app_functions():
    """Production functions with an EXPLICIT mock reader, not real segyio."""
    tree=ast.parse((ROOT/'seismic_facies_app_v2_6.py').read_text())
    names={'_decode_text_header_for_domain','_vertical_axis_from_open_segy','scan_volume_extents','read_segy_3d_with_headers_progress'}
    sub=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
    env={'np':np,'os':os,'decode_text_header':decode_text_header,'resolve_vertical_axis':resolve_vertical_axis}
    TF=types.SimpleNamespace(INLINE_3D=189,CROSSLINE_3D=193,CDP_X=181,CDP_Y=185,DelayRecordingTime=109,SourceGroupScalar=71)
    BF=types.SimpleNamespace(Interval=3217,Samples=3221)
    class File:
        def __init__(self,path):
            _,bh,hs,d=independent_read(path)
            self.bin={3217:struct.unpack_from('>H',bh,16)[0],3221:d.shape[1]}
            self.trace=d;self.tracecount=len(d)
            self.header=[{k:struct.unpack_from('>h' if k in (71,109) else '>i',h,k-1)[0] for k in vars(TF).values()} for h in hs]
            self.samples=self.header[0][109]+np.arange(d.shape[1])*self.bin[3217]/1000
            self.text=[Path(path).read_bytes()[:3200]]
        def attributes(self,k):return np.array([h[k] for h in self.header])
        def mmap(self):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
    env['segyio']=types.SimpleNamespace(TraceField=TF,BinField=BF,tools=types.SimpleNamespace(collect=np.asarray),open=lambda path,*a,**kw:File(path))
    env['ALL_TRACE_FIELDS']=vars(TF);exec(compile(sub,'production_reader_ast','exec'),env)
    return env


def test_production_reader_manual_origin_crop(tmp_path):
    s=tmp_path/'s.sgy';lab,_,_=make_fixture(s);e=extract_app_functions()
    ext=e['scan_volume_extents'](s,'INLINE_3D','CROSSLINE_3D',vertical_domain='depth',origin_override=4000,step_override=2)
    assert ext['t0_ms']==4000 and ext['tmax_ms']==5600
    c,il,xl,z,x,y,grid,meta=e['read_segy_3d_with_headers_progress'](s,vertical_domain='depth',origin_override=4000,step_override=2,tmin_ms=4200,tmax_ms=4800)
    np.testing.assert_array_equal(c,lab[:,:,100:401]);assert z[0]==4200 and z[-1]==4800
    assert meta['source_vertical_start']==4000 and meta['sample_start_idx']==100
    assert x[0,0]==780000 and y[0,0]==8750000 and grid[1,1]==6


def test_production_reader_empty_crop_rejected(tmp_path):
    s=tmp_path/'s.sgy';make_fixture(s);e=extract_app_functions()
    with pytest.raises(ValueError):e['read_segy_3d_with_headers_progress'](s,vertical_domain='depth',origin_override=4000,step_override=2,tmin_ms=6000)


def test_reader_export_end_to_end(tmp_path):
    s=tmp_path/'s.sgy';o=tmp_path/'o.sgy';lab,_,_=make_fixture(s);e=extract_app_functions()
    c,il,xl,z,x,y,grid,meta=e['read_segy_3d_with_headers_progress'](s,vertical_domain='depth',origin_override=4000,step_override=2)
    export_result(o,c,s,grid,z,meta,True,6)
    back=e['read_segy_3d_with_headers_progress'](o,vertical_domain='depth')
    assert back[3][0]==4000 and back[3][-1]==5600
    np.testing.assert_array_equal(back[0],encode_classes(lab,6))


def test_compile_all_production():
    for n in ['vertical_axis.py','segy_export_v24.py','seismic_facies_app_v2_6.py','repair_ui.py','reparar_segy_classes.py']:
        compile((ROOT/n).read_text(),n,'exec')
