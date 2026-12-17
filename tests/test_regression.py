"""Attribute numerics unchanged, horizon/cache/classifier smoke regression.
Not certification of the scientific interpretation of legacy depth attributes.
"""
import ast
from pathlib import Path
import numpy as np
import pytest
from scipy.signal import hilbert
from scipy.ndimage import gaussian_filter,uniform_filter,laplace
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from classification_fallbacks import NumpyMiniSom,SklearnAEKMeans
from attribute_cache import get_cache_dir,save_attribute,load_attributes
from petrel_bridge import map_horizon_to_grid,make_stratigraphic_mask,sample_volume_on_horizon,build_horizon_property_table
import pandas as pd
from segy_export_v24 import encode_classes
ROOT=Path(__file__).resolve().parents[1]


def attr_functions(path):
    t=ast.parse(path.read_text())
    names=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name.startswith('attribute_')]
    env=dict(np=np,hilbert=hilbert,gaussian_filter=gaussian_filter,uniform_filter=uniform_filter,laplace=laplace,CHUNK_SIZE_INLINES=4)
    exec(compile(ast.Module(body=names,type_ignores=[]),'attributes','exec'),env)
    return env


@pytest.mark.parametrize('name,kwargs',[
 ('attribute_instantaneous_amplitude_phase_freq',dict(dt_ms=2,chunk_il=4,use_memmap=False)),
 ('attribute_rms_amplitude',dict(win=7)),('attribute_log_ai_centered',dict(k=.3,dt_ms=2)),
 ('attribute_semblance',dict(twin=5,win_il=3,win_xl=3)),('attribute_local_flatness',dict(sigma=.7)),
 ('attribute_slopes',dict(sigma=.7)),('attribute_laplacian',dict(sigma=.7)),
 ('attribute_curvedness_frobenius',dict(sigma=.7)),('attribute_principal_dip_component',dict(sigma=.7,tensor_window=3))])
def test_original_attribute_numerics_unchanged(name,kwargs):
    old=attr_functions(ROOT/'history/v2_3/seismic_facies_app_v2_3.py')
    new=attr_functions(ROOT/'seismic_facies_app_v2_6.py')
    d=np.random.default_rng(1).normal(size=(8,10,40)).astype(np.float32)
    a=old[name](d,**kwargs);b=new[name](d,**kwargs)
    if not isinstance(a,tuple):a,b=(a,),(b,)
    for x,y in zip(a,b):np.testing.assert_array_equal(x,y)


def test_sweetness_unchanged():
    o=attr_functions(ROOT/'history/v2_3/seismic_facies_app_v2_3.py');n=attr_functions(ROOT/'seismic_facies_app_v2_6.py')
    a=np.ones((8,10,40),dtype=np.float32);f=np.random.default_rng(1).uniform(size=a.shape).astype(np.float32)
    np.testing.assert_array_equal(o['attribute_sweetness'](a,f),n['attribute_sweetness'](a,f))


def test_cache_accumulates_and_new_axis_isolated(tmp_path):
    s=tmp_path/'s.sgy';s.write_bytes(b'cache signature fixture')
    x=np.arange(3);y=np.arange(4);z=np.arange(10)*2+4000
    d=get_cache_dir(str(s),(3,4,10),x,y,z);a=np.ones((3,4,10),np.float32)
    save_attribute(d,'RMS',a);save_attribute(d,'Semblance',a*.25)
    out,_,_=load_attributes(d,expected_shape=a.shape)
    assert set(out)=={'RMS','Semblance'} and all(isinstance(x,np.memmap) for x in out.values())
    assert get_cache_dir(str(s),a.shape,x,y,z-4000)!=d


def test_depth_horizon_window_and_surface_classes():
    il=np.array([10,11]);xl=np.array([20,21]);z=np.arange(4000,4012,2)
    df=pd.DataFrame({'Inline':[10,10,11,11],'Xline':[20,21,20,21],'Depth_m':[4004]*4})
    hg=map_horizon_to_grid(df,il,xl,twt_col='Depth_m').grid_ms
    vol=np.tile(np.arange(6),(2,2,1)).astype(np.float32)
    surf=sample_volume_on_horizon(vol,hg,z);assert np.all(surf==2)
    mask=make_stratigraphic_mask(z,hg,half_window_ms=2);assert np.all(mask.sum(axis=2)==3)
    tab=build_horizon_property_table(il,xl,hg,{'class':encode_classes(surf,6)},vertical_column='Depth_m')
    assert (tab['class']==3).all() and 'Depth_m' in tab


@pytest.mark.parametrize('method',['kmeans','gmm','som_numpy','autoencoder_sklearn'])
def test_four_classifier_backends_and_encoding(method):
    rng=np.random.default_rng(11)
    centers=np.array([[-2,-1,0,1,2],[2,1,0,-1,-2],[-2,2,-2,2,0],[2,-2,2,-2,0]],float)
    x=np.vstack([c+.35*rng.normal(size=(250,5)) for c in centers]).astype(np.float32)
    x=StandardScaler().fit_transform(x)
    if method=='kmeans':lab=MiniBatchKMeans(4,random_state=0,n_init=5,batch_size=256).fit_predict(x)
    elif method=='gmm':
        g=GaussianMixture(4,random_state=0).fit(x);lab=g.predict(x)
        assert np.allclose(g.predict_proba(x).sum(axis=1),1)
    elif method=='som_numpy':
        g=NumpyMiniSom(2,2,input_len=5,sigma=1,learning_rate=.5,random_seed=0);g.train_random(x,1200)
        w=g.get_weights().reshape(-1,5);lab=np.argmin(((x[:,None]-w[None])**2).sum(axis=2),axis=1)
    else:
        g=SklearnAEKMeans(4,latent_dim=3,random_state=0,max_train=1000,max_iter=35).fit(x);lab=g.predict(x)
    assert len(np.unique(lab))>=3
    np.testing.assert_array_equal(encode_classes(lab,4),lab+1)
