"""Run the v2.6 production app with simulated UI, real classifiers and SEG-Y writer.
No Streamlit GUI or segyio library is available in the test host.
"""
from pathlib import Path
import sys, runpy
import numpy as np
from test_app_wiring import UI,install_modules,Rerun,Stop
from test_v24 import ROOT, make_fixture, independent_read
from model_transfer import load_model_package


def run_actions(ui):
    for i in range(12):
        try:runpy.run_path(str(ROOT/'seismic_facies_app_v2_6.py'))
        except Rerun:continue
        except Stop:break
        else:break
    assert not ui.errors, ui.errors
    assert not ui.actions, ui.actions
    return ui


def test_A_train_save_B_load_predict_and_export(tmp_path,monkeypatch):
    A=tmp_path/'A.sgy';B=tmp_path/'B.sgy';out=tmp_path/'B_classes.sgy';model_file=tmp_path/'model_A.joblib'
    make_fixture(A);make_fixture(B)
    # Real synthetic B has different seismic content; retain exact geometry.
    with open(B,'r+b') as f:
        f.seek(3600+240)
        d=np.frombuffer(f.read(801*4),dtype='>f4').copy()
        f.seek(3600+240);f.write((d+3.1).astype('>f4').tobytes())
    opts_A={'LOCAL_SEGY_PATH_INPUT':str(A),'Domínio vertical do SEG-Y':'Profundidade / PSDM',
        'V24_MANUAL_Z':True,'V24_Z0':4000.,'V24_DZ':2.,'V24_AXIS_CONFIRMED':True,
        'Atributos a calcular':['RMS Amplitude','Semblance'],
        'TRANSFER_SAVE_METHOD':'K-Means','TRANSFER_SAVE_PATH':str(model_file)}
    actions_A=['📏 Escanear limites do volume (inline/xline/vertical)',
        '✅ Confirmar mapeamento e CARREGAR','Calcular atributos selecionados',
        'Rodar KMeans (MiniBatch)','TRANSFER_SAVE_BTN']
    uiA=UI(opts_A,actions_A);install_modules(monkeypatch,uiA)
    run_actions(uiA)
    assert model_file.exists()
    pack=load_model_package(model_file)
    assert pack['method']=='kmeans' and pack['n_classes']==6
    assert pack['feature_names']==['RMS Amplitude','Semblance']
    np.testing.assert_allclose(pack['scaler'].mean_,uiA.session_state['CLS_SCALER'].mean_)

    opts_B={'LOCAL_SEGY_PATH_INPUT':str(B),'Domínio vertical do SEG-Y':'Profundidade / PSDM',
        'V24_MANUAL_Z':True,'V24_Z0':4000.,'V24_DZ':2.,'V24_AXIS_CONFIRMED':True,
        'Atributos a calcular':['RMS Amplitude','Semblance'],
        'TRANSFER_LOAD_PATH':str(model_file),'TRANSFER_TRUST':True,
        'PETREL_EXPORT_VOL':'Fácies — KMeans','PETREL_EXPORT_PATH':str(out)}
    actions_B=['📏 Escanear limites do volume (inline/xline/vertical)',
        '✅ Confirmar mapeamento e CARREGAR','Calcular atributos selecionados',
        'TRANSFER_LOAD_BTN','TRANSFER_APPLY_BTN','PETREL_EXPORT_SEGY']
    uiB=UI(opts_B,actions_B);install_modules(monkeypatch,uiB)
    run_actions(uiB)
    assert 'CLS_SCALER' not in uiB.session_state, 'Recalibrated a scaler on B without requesting local training'
    assert out.exists()
    assert uiB.session_state['TRANSFER_REPORT']['valid_count']>1000
    # Independently compute predictions with persisted A model and A scaler.
    battrs=uiB.session_state['attrs']
    X=np.stack([battrs[n].ravel() for n in pack['feature_names']],axis=1)
    ex=pack['model'].predict(pack['scaler'].transform(X))
    np.testing.assert_array_equal(uiB.session_state['km_labels'].ravel(),ex)
    _,_,_,segy=independent_read(out)
    assert (segy>=0).all() and (segy<=6).all()
    assert set(np.unique(segy)) & set(range(1,7))


def test_untrusted_file_not_loaded(tmp_path,monkeypatch):
    A=tmp_path/'A.sgy';make_fixture(A)
    ui=UI({'LOCAL_SEGY_PATH_INPUT':str(A), 'Domínio vertical do SEG-Y':'Profundidade / PSDM',
           'V24_MANUAL_Z':True,'V24_Z0':4000.,'V24_DZ':2.,'V24_AXIS_CONFIRMED':True,
           'Atributos a calcular':['RMS Amplitude']},
           ['📏 Escanear limites do volume (inline/xline/vertical)',
            '✅ Confirmar mapeamento e CARREGAR','Calcular atributos selecionados',
            'TRANSFER_LOAD_BTN'])
    install_modules(monkeypatch,ui)
    for _ in range(9):
        try:runpy.run_path(str(ROOT/'seismic_facies_app_v2_6.py'))
        except Rerun:continue
        except Stop:break
        else:break
    assert not ui.actions
    assert 'TRANSFER_LOADED_MODEL' not in ui.session_state
    assert any('Confirme primeiro' in e for e in ui.errors)


def test_GMM_A_to_B_produces_probability_entropy_without_refit(tmp_path,monkeypatch):
    A=tmp_path/'A_gmm.sgy';B=tmp_path/'B_gmm.sgy';model_file=tmp_path/'gmm_A.joblib'
    make_fixture(A);make_fixture(B)
    base={'Domínio vertical do SEG-Y':'Profundidade / PSDM','V24_MANUAL_Z':True,
          'V24_Z0':4000.,'V24_DZ':2.,'V24_AXIS_CONFIRMED':True,
          'Atributos a calcular':['RMS Amplitude','Semblance']}
    uiA=UI({**base,'LOCAL_SEGY_PATH_INPUT':str(A),
           'TRANSFER_SAVE_METHOD':'GMM','TRANSFER_SAVE_PATH':str(model_file)},
           ['📏 Escanear limites do volume (inline/xline/vertical)',
            '✅ Confirmar mapeamento e CARREGAR','Calcular atributos selecionados',
            'Rodar GMM','TRANSFER_SAVE_BTN'])
    install_modules(monkeypatch,uiA);run_actions(uiA)
    assert model_file.exists()
    uiB=UI({**base,'LOCAL_SEGY_PATH_INPUT':str(B),
            'TRANSFER_LOAD_PATH':str(model_file),'TRANSFER_TRUST':True},
           ['📏 Escanear limites do volume (inline/xline/vertical)',
            '✅ Confirmar mapeamento e CARREGAR','Calcular atributos selecionados',
            'TRANSFER_LOAD_BTN','TRANSFER_APPLY_BTN'])
    install_modules(monkeypatch,uiB);run_actions(uiB)
    ss=uiB.session_state
    assert 'CLS_SCALER' not in ss
    assert ss['gm_labels'].shape==ss['gm_maxprob'].shape==ss['gm_entropy'].shape
    assert np.isfinite(ss['gm_maxprob']).all()
    assert ss['TRANSFER_REPORT']['method']=='gmm'
