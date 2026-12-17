from __future__ import annotations
import numpy as np
from external_attribute import validate_coregistration
from ab_evaluation import make_matched_sample, evaluate_feature_sets, add_relative_scores


def _grid():
    shape=(3,4,5)
    il=np.array([100,101,102])
    xl=np.array([200,201,202,203])
    z=4000+2*np.arange(5,dtype=float)
    ti=np.arange(12,dtype=np.int64).reshape(3,4)
    x=np.tile(np.arange(4,dtype=float)[None,:]*25+500000,(3,1))
    y=np.tile(np.arange(3,dtype=float)[:,None]*25+7400000,(1,4))
    return shape,il,xl,z,ti,x,y


def test_external_coregistration_passes_exact_grid():
    shape,il,xl,z,ti,x,y=_grid()
    r=validate_coregistration(
        primary_shape=shape,primary_inlines=il,primary_xlines=xl,primary_axis=z,
        primary_trace_index=ti,primary_xgrid=x,primary_ygrid=y,
        external_shape=shape,external_inlines=il.copy(),external_xlines=xl.copy(),external_axis=z.copy(),
        external_trace_index=ti.copy(),external_xgrid=x.copy(),external_ygrid=y.copy(),
    )
    assert r['ok'] and not r['errors']
    assert r['metrics']['trace_presence_mismatch_bins']==0


def test_external_coregistration_blocks_one_sample_shift():
    shape,il,xl,z,ti,x,y=_grid()
    r=validate_coregistration(
        primary_shape=shape,primary_inlines=il,primary_xlines=xl,primary_axis=z,
        primary_trace_index=ti,external_shape=shape,external_inlines=il,
        external_xlines=xl,external_axis=z+2,external_trace_index=ti,
    )
    assert not r['ok']
    assert any('eixo vertical' in e for e in r['errors'])


def test_external_xy_can_warn_without_failing():
    shape,il,xl,z,ti,x,y=_grid()
    r=validate_coregistration(
        primary_shape=shape,primary_inlines=il,primary_xlines=xl,primary_axis=z,
        primary_trace_index=ti,primary_xgrid=x,primary_ygrid=y,
        external_shape=shape,external_inlines=il,external_xlines=xl,external_axis=z,
        external_trace_index=ti,external_xgrid=x+10,external_ygrid=y,
        xy_tolerance=5.0,strict_xy=False,
    )
    assert r['ok'] and r['warnings']


def test_matched_ab_candidate_adds_discriminating_attribute():
    rng=np.random.default_rng(7)
    n=5000
    cls=np.repeat([0,1],n//2)
    rng.shuffle(cls)
    # Baseline: mostly noise. Candidate adds a strong but not perfectly binary discriminator.
    a=rng.normal(0,1,n)
    b=rng.normal(0,1,n)
    ai=(cls*4.0+rng.normal(0,0.55,n)).astype(np.float32)
    # Shape as a toy 3-D volume.
    shape=(20,25,10)
    attrs={'RMS':a.reshape(shape),'Flatness':b.reshape(shape),'AI abs':ai.reshape(shape)}
    sample=make_matched_sample(attrs,{
        'A_baseline':['RMS','Flatness'],
        'B_candidato':['RMS','Flatness','AI abs'],
    },max_samples=5000,random_state=0)
    rows=evaluate_feature_sets(sample,methods=('kmeans',),n_clusters=2,seeds=(0,1,2))
    rows=add_relative_scores(rows,'A_baseline')
    d={r['feature_set']:r for r in rows}
    assert d['B_candidato']['silhouette'] > d['A_baseline']['silhouette']
    assert d['B_candidato']['delta_silhouette'] > 0
    assert sample.matrices['A_baseline'].shape[0] == sample.matrices['B_candidato'].shape[0]
