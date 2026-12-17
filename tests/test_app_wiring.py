"""Production app control-flow with mocked UI and SEG-Y reader, NOT GUI validation.
The production writer and sklearn classifier ARE actually executed.
"""
import runpy
import sys
import types
import numpy as np
from test_v24 import make_fixture,extract_app_functions,independent_read,ROOT

class Rerun(BaseException):pass
class Stop(BaseException):pass

class UI:
    def __init__(self,values,actions):
        self.values=values;self.actions=list(actions);self.session_state={};self.sidebar=self;self.errors=[]
    def __enter__(self):return self
    def __exit__(self,*a):pass
    def _widget(self,label,key,default):
        k=key or label;v=self.values.get(k,self.session_state.get(k,default))
        if key:self.session_state[key]=v
        return v
    def selectbox(self,label,options,index=0,key=None,**kw):
        v=self._widget(label,key,list(options)[index]);assert v in list(options),(label,v,options);return v
    def radio(self,label,options,index=0,key=None,**kw):return self.selectbox(label,options,index,key,**kw)
    def multiselect(self,label,options,default=None,key=None,**kw):return self._widget(label,key,default or [])
    def number_input(self,label,*a,value=None,key=None,**kw):
        if value is None:value=a[2] if len(a)>2 else 0
        return self._widget(label,key,value)
    def slider(self,label,*a,value=None,key=None,**kw):
        if value is None:value=a[2] if len(a)>2 else a[0]
        return self._widget(label,key,value)
    def text_input(self,label,value='',key=None,**kw):return self._widget(label,key,value)
    def checkbox(self,label,value=False,key=None,**kw):return self._widget(label,key,value)
    def button(self,label,key=None,disabled=False,**kw):
        k=key or label
        if not disabled and self.actions and self.actions[0]==k:self.actions.pop(0);return True
        return False
    def file_uploader(self,*a,**kw):return []
    def columns(self,n,*a,**kw):return [self]*(n if isinstance(n,int) else len(n))
    def exception(self,e):raise AssertionError(f'App exception: {e}') from e
    def error(self,text):self.errors.append(text)
    def stop(self):raise Stop()
    def rerun(self):raise Rerun()
    def __getattr__(self,n):return lambda *a,**kw:self


def install_modules(monkeypatch,ui):
    mod=types.ModuleType('streamlit');mod.__getattr__=lambda n:getattr(ui,n)
    monkeypatch.setitem(sys.modules,'streamlit',mod)
    fake=extract_app_functions()['segyio']
    fake.TraceField=type('TraceField',(),vars(fake.TraceField))
    monkeypatch.setitem(sys.modules,'segyio',fake)
    monkeypatch.setitem(sys.modules,'tensorflow',None)
    monkeypatch.setitem(sys.modules,'minisom',None)


def test_main_read_classify_export_control_flow(tmp_path,monkeypatch):
    src=tmp_path/'source.sgy';out=tmp_path/'out.sgy';make_fixture(src)
    values={'LOCAL_SEGY_PATH_INPUT':str(src),'Domínio vertical do SEG-Y':'Profundidade / PSDM',
            'V24_MANUAL_Z':True,'V24_Z0':4000.,'V24_DZ':2.,'V24_AXIS_CONFIRMED':True,
            'Atributos a calcular':['RMS Amplitude','Semblance'],
            'PETREL_EXPORT_VOL':'Fácies — KMeans','PETREL_EXPORT_PATH':str(out)}
    actions=['📏 Escanear limites do volume (inline/xline/vertical)',
             '✅ Confirmar mapeamento e CARREGAR','Calcular atributos selecionados',
             'Rodar KMeans (MiniBatch)','PETREL_EXPORT_SEGY']
    ui=UI(values,actions);install_modules(monkeypatch,ui)
    for i in range(8):
        try:runpy.run_path(str(ROOT/'seismic_facies_app_v2_6.py'))
        except Rerun:continue
        except Stop:break
        else:break
    assert not ui.errors,ui.errors
    assert not ui.actions,ui.actions
    assert out.exists()
    _,_,h,a=independent_read(out)
    assert (a>=0).all() and (a<=6).all()
    assert ui.session_state['SEGY_READ_META']['source_vertical_start']==4000


def test_repair_ui_control_flow(tmp_path,monkeypatch):
    src=tmp_path/'old.sgy';out=tmp_path/'fixed.sgy';lab,_,_=make_fixture(src)
    vals={'APP_TASK':'Corrigir SEG-Y de classes existente','REPAIR_SOURCE':str(src),
          'REPAIR_OUTPUT':str(out),'REPAIR_CONFIRM':True,'REPAIR_Z0':4000.,'REPAIR_DZ':2.}
    ui=UI(vals,['REPAIR_RUN']);install_modules(monkeypatch,ui)
    try:runpy.run_path(str(ROOT/'seismic_facies_app_v2_6.py'))
    except Stop:pass
    assert not ui.errors and not ui.actions
    np.testing.assert_array_equal(independent_read(out)[3].reshape(lab.shape),np.where(lab<0,0,lab+1))
