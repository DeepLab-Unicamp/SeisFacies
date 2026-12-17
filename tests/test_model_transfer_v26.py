"""Tests for A->B transfer. Real scikit-learn estimators, no Streamlit needed."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from model_transfer import (make_model_package,save_model_package,load_model_package,
    validate_target,apply_saved_model,normalized_attribute_parameters,model_summary)


def fields(seed,shape=(8,11,12),location=0):
    rng=np.random.default_rng(seed)
    z,y,x=np.indices(shape,dtype=np.float32)
    return {"RMS Amplitude": (0.25*x+0.3*y+2.0*np.sin(z/3)+rng.normal(0,.25,shape)+location).astype(np.float32),
            "Semblance": np.clip(.1+.7*(np.sin(x/5)**2)+.2*np.cos(z/7)+rng.normal(0,.04,shape),0,1).astype(np.float32)}

PARAMS={"RMS Amplitude":{"win":16},"Semblance":{"twin":12,"win_il":3,"win_xl":3}}
NAMES=["RMS Amplitude","Semblance"]

def training(kind='kmeans',seed=0):
    attrs=fields(11)
    XA=np.stack([attrs[n].ravel() for n in NAMES],axis=1)
    scal=StandardScaler().fit(XA)
    Z=scal.transform(XA)
    if kind=='kmeans':mod=MiniBatchKMeans(n_clusters=3,n_init=5,random_state=seed,batch_size=256).fit(Z)
    else:mod=GaussianMixture(n_components=3,random_state=seed,reg_covar=1e-5).fit(Z)
    p=make_model_package(mod,scal,NAMES,PARAMS,vertical_domain='depth',vertical_unit='m',vertical_step=2.0,
                          train_scaled=Z,training_area={'inline_min':3000,'inline_max':3007,'xline_min':6500,'xline_max':6510})
    return p, attrs


@pytest.mark.parametrize('kind',['kmeans','gmm'])
def test_roundtrip_joblib_predict_exact_and_preserve_scaler(kind,tmp_path):
    pack,A=training(kind)
    p=tmp_path/'area_A_model.joblib'
    save_model_package(p,pack)
    re=load_model_package(p)
    assert p.is_file() and re['feature_names']==NAMES
    B=fields(22,shape=(4,7,9),location=.55)
    qc=validate_target(re,B,PARAMS,vertical_domain='depth',vertical_unit='m',vertical_step=2)
    assert qc['ok'],qc
    result=apply_saved_model(re,B,chunk_il=2,batch_size=13,output_dir=tmp_path/'out')
    full=np.stack([B[n].ravel() for n in NAMES],axis=1)
    expected=pack['model'].predict(pack['scaler'].transform(full)).reshape(B[NAMES[0]].shape)
    np.testing.assert_array_equal(result['labels'],expected)
    assert result['valid_count']==expected.size
    assert sum(result['class_counts'])==expected.size
    assert np.all(result['labels']>=0)
    assert result['quality'].shape==expected.shape
    assert np.array_equal(pack['scaler'].mean_,re['scaler'].mean_)
    assert model_summary(re)['features_in_order']==NAMES
    # Diagnostic must remain numerical and finite on observed voxels.
    assert np.isfinite(result['quality']).all()
    if kind=='gmm':
        assert np.isfinite(result['maxprob']).all()
        assert (result['maxprob'] >= 1/3-1e-5).all()
        assert (result['maxprob'] <= 1+1e-5).all()
        assert np.all((result['entropy']>=0)&(result['entropy']<=1+1e-5))
    else:
        assert result['maxprob'] is None and result['entropy'] is None


@pytest.mark.parametrize('kind',['kmeans','gmm'])
def test_B_never_fits_model_or_scaler(kind,monkeypatch):
    pack,_=training(kind)
    def no_fit(*a,**kw):raise AssertionError('refit forbidden in region B')
    monkeypatch.setattr(pack['scaler'],'fit',no_fit)
    monkeypatch.setattr(pack['scaler'],'partial_fit',no_fit)
    monkeypatch.setattr(pack['model'],'fit',no_fit)
    b=fields(9,shape=(5,6,5))
    result=apply_saved_model(pack,b,chunk_il=2,batch_size=5)
    assert result['valid_count']==150


def test_nan_mask_invalid_and_export_convention(tmp_path):
    pack,_=training()
    b=fields(44,shape=(3,4,5))
    b['Semblance'][0,0,0]=np.nan
    mask=np.ones((3,4,5),dtype=bool)
    mask[2,:,:]=False
    r=apply_saved_model(pack,b,mask=mask,chunk_il=1,batch_size=7,output_dir=tmp_path)
    assert r['labels'][0,0,0]==-1 and (r['labels'][2]==-1).all()
    assert np.isnan(r['quality'][2]).all()
    assert r['valid_count']==39
    # Display/export convention: invalid -> 0, A cluster j -> j+1.
    exported=np.where(r['labels']<0,0,r['labels']+1)
    assert exported[0,0,0]==0 and exported.max()<=3


def test_QC_rejects_nonidentical_features_parameter_or_spacing():
    pack,_=training()
    b=fields(22)
    def qc(B,pr,domain='depth',unit='m',step=2.0):
        return validate_target(pack,B,pr,vertical_domain=domain,vertical_unit=unit,vertical_step=step)
    assert not qc({'RMS Amplitude':b['RMS Amplitude']},PARAMS)['ok']
    assert any('ausentes' in e for e in qc({'RMS Amplitude':b['RMS Amplitude']},PARAMS)['errors'])
    assert not qc(b,{'RMS Amplitude':{'win':32},'Semblance':PARAMS['Semblance']})['ok']
    assert not qc(b,PARAMS,step=4.0)['ok']
    assert not qc(b,PARAMS,domain='time')['ok']
    assert not qc(b,PARAMS,unit='ms')['ok']
    assert not qc(b,{'RMS Amplitude':PARAMS['RMS Amplitude']})['ok']
    bbad=dict(b);bbad['Semblance']=bbad['Semblance'][:-1]
    assert not qc(bbad,PARAMS)['ok']


def test_area_B_can_have_different_xyz_extent_and_shape():
    pack,_=training()
    b=fields(12,shape=(3,8,4),location=5)
    assert validate_target(pack,b,PARAMS,vertical_domain='depth',vertical_unit='m',vertical_step=2)['ok']
    r=apply_saved_model(pack,b)
    assert r['labels'].shape==(3,8,4)
    assert r['outlier_pct']>0


def test_ood_diagnostics_flag_magnitude_outside_training():
    pack,_=training()
    b=fields(33,shape=(2,6,4),location=100)
    r=apply_saved_model(pack,b,chunk_il=1)
    assert r['outlier_pct'] > 95
    assert r['valid_count']==48


def test_applied_attribute_params_read_from_manifest(monkeypatch):
    p=normalized_attribute_parameters({
        'AI abs':{'kind':'external_coregistered_segy','source':{'path':'area_A.sgy'},'external_read_meta':{'a':1}},
        'RMS':{'win':16}})
    q=normalized_attribute_parameters({
        'AI abs':{'kind':'external_coregistered_segy','source':{'path':'area_B.sgy'}},
        'RMS':{'win':16}})
    assert p==q


def test_block_invalid_bundle_and_path(tmp_path):
    pack,_=training()
    with pytest.raises(ValueError,match='joblib'):
        save_model_package(tmp_path/'model.pkl',pack)
    with pytest.raises(ValueError,match='joblib'):
        load_model_package(tmp_path/'model.pkl')
    bad=dict(pack);bad['feature_names']=['RMS Amplitude','RMS Amplitude']
    with pytest.raises(ValueError):save_model_package(tmp_path/'bad.joblib',bad)
    with pytest.raises(ValueError):apply_saved_model(pack,fields(33),mask=np.ones((2,3,4),dtype=bool))


def test_transfer_output_can_be_large_memmap(tmp_path):
    pack,_=training()
    b=fields(12,shape=(5,12,10))
    res=apply_saved_model(pack,b,output_dir=tmp_path)
    assert isinstance(res['labels'],np.memmap)
    assert isinstance(res['quality'],np.memmap)
    assert (tmp_path/'transfer_labels.npy').exists()
    assert np.asarray(np.load(tmp_path/'transfer_labels.npy',mmap_mode='r')).shape==(5,12,10)


def test_feature_order_is_contract():
    pack,_=training()
    b=fields(51)
    reordered={'Semblance':b['Semblance'],'RMS Amplitude':b['RMS Amplitude']}
    result=apply_saved_model(pack,reordered)
    assert result['valid_count']==np.prod(b['Semblance'].shape)
    assert pack['feature_names']==['RMS Amplitude','Semblance']


def test_bundle_tracks_reference_and_training_area():
    pack,_=training()
    assert pack['distance_reference']['p99']>=pack['distance_reference']['p95']
    assert pack['training_area']['inline_min']==3000
    assert pack['class_convention']['display_segy']=='0=NoData, 1..K=classes'


def test_memory_budget_limits_feature_slab_even_if_requested_chunk_large():
    pack,_=training()
    b=fields(2026,shape=(12,15,9))
    # max_chunk_mib so small that the app must use single-inline chunks.
    r=apply_saved_model(pack,b,chunk_il=12,max_chunk_mib=0.00001,batch_size=25)
    assert r['valid_count']==12*15*9
