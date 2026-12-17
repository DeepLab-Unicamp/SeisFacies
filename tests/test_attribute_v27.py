import numpy as np
import pytest
from scipy.signal import hilbert
from attributes_extra_v27 import (
  cosine_instantaneous_phase, quadrature_trace,
  vertical_trace_derivative, mean_absolute_amplitude, sweetness_time_domain)

def test_cos_phase_and_quadrature(tmp_path):
    n=180
    t=np.arange(n)/180
    x=np.sin(2*np.pi*7*t).astype('float32')
    volume=np.broadcast_to(x,(4,5,n))
    a=hilbert(volume,axis=2)
    env=np.abs(a).astype('float32')
    phase=np.angle(a).astype('float32')
    cp=cosine_instantaneous_phase(phase,tmpdir=str(tmp_path))
    q=quadrature_trace(env,phase,tmpdir=str(tmp_path))
    assert cp.shape==volume.shape
    assert np.allclose(cp[0,0],np.real(a[0,0])/np.abs(a[0,0]),atol=1e-6)
    assert np.allclose(q,np.imag(a),atol=1e-5)
    assert np.nanmax(np.abs(cp))<=1.001

def test_derivative_metres(tmp_path):
    z=np.arange(50)*5.0
    v=np.broadcast_to((3.0*z+4).astype('float32'),(3,4,50))
    d=vertical_trace_derivative(v,5.0,tmpdir=str(tmp_path),chunk_il=1)
    assert np.allclose(d,3.0,atol=1e-6)

def test_mean_absolute_amplitude(tmp_path):
    v=np.full((2,2,31),-7,dtype='float32')
    out=mean_absolute_amplitude(v,window_samples=5,tmpdir=str(tmp_path),chunk_il=1)
    assert np.allclose(out,7)
    with pytest.raises(ValueError):
        mean_absolute_amplitude(v,window_samples=4,tmpdir=str(tmp_path))

def test_sweetness_no_poles(tmp_path):
    a=np.ones((1,1,6),dtype='float32')*10
    f=np.array([-1,0,0.1,1,4,25],dtype='float32').reshape(1,1,6)
    sw=sweetness_time_domain(a,f,frequency_floor_hz=1,tmpdir=str(tmp_path))
    assert np.isnan(sw[0,0,:3]).all()
    assert np.allclose(sw[0,0,3:], [10,5,2])
    assert np.nanmax(sw)<100

def test_streamlit_picker_fix_is_pre_widget():
    from pathlib import Path
    app=Path(__file__).resolve().parents[1].joinpath('seismic_facies_app_v2_7.py').read_text(encoding='utf-8')
    i=app.index('key="EXT_ATTR_PATH_INPUT"')
    assert app[:i].rfind('st.session_state["EXT_ATTR_PATH_INPUT"]') < app[:i].rfind('st.text_input(')
    assert 'st.session_state["EXT_ATTR_PENDING_PATH"] = _ch' in app
    assert 'st.session_state["EXT_ATTR_PATH_INPUT"] = _ch' not in app
    assert 'st.session_state["EXT_ATTR_PENDING_PATH"] = ""' in app

def test_depth_explicit_alias():
    from pathlib import Path
    app=Path(__file__).resolve().parents[1].joinpath('seismic_facies_app_v2_7.py').read_text(encoding='utf-8')
    assert 'vertical_domain=("depth" if _vdom=="depth" else "time")' in app
    assert '"Instantaneous Vertical Wavenumber (cycles/m)"' in app
    assert 'if _vdom != "time":' in app
