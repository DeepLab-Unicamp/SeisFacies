"""Repair panel accessible before loading/recomputing seismic attributes."""
import os
from segy_export_v24 import inspect_layout,repair_existing_classes


def show_repair_panel(st):
    st.subheader('Corrigir SEG-Y de classes existente — sem recalcular classificação')
    st.write('Corrige a coordenada da primeira amostra e renumera as classes. Não interpola, não recorta e não altera a ordem das amostras.')
    source=st.text_input('Caminho do SEG-Y de classes de entrada',key='REPAIR_SOURCE').strip().strip('"')
    if not source or not os.path.isfile(source):
        st.info('Informe o caminho local do arquivo já exportado. A entrada não será sobrescrita.');return
    try:meta=inspect_layout(source)
    except Exception as e:st.error(str(e));return
    st.write(f"{meta['trace_count']:,} traços | {meta['ns']} amostras/traço | origem bruta={meta['first_delay']} | intervalo bruto={meta['raw_interval']}.")
    z0=st.number_input('Profundidade real da PRIMEIRA amostra (m)',value=4000.0,step=1.0,format='%.6f',key='REPAIR_Z0')
    guess=meta['raw_interval']/1000. if meta['raw_interval']>=1000 else float(meta['raw_interval'])
    dz=st.number_input('Incremento dz real (m)',value=guess,min_value=0.000001,step=0.5,format='%.6f',key='REPAIR_DZ')
    end=z0+(meta['ns']-1)*dz
    st.info(f'Eixo proposto: {z0:g}–{end:g} m, dz={dz:g} m. Para o SEAP descrito, deve coincidir com 4000–5600 m.')
    st.caption('4000 é apenas uma sugestão para este caso. É a origem absoluta, não um valor a somar. Se a última amostra divergir, confira N e dz antes de gravar.')
    k=st.number_input('Número de classes no resultado',min_value=1,max_value=65535,value=6,step=1,key='REPAIR_K')
    encs={'Até v2.3: -1 não classificado; 0–K-1 classes':'legacy',
          'Já corrigido: 0 não classificado; 1–K classes':'one_based'}
    enc=encs[st.selectbox('Codificação da ENTRADA',list(encs),key='REPAIR_ENCODING')]
    st.caption('A segunda opção evita renumerar duas vezes um arquivo já corrigido.')
    modes={'Manter convenção do incremento da entrada':'preserve','Header em metros por amostra':'native','Header = 1000 × dz (legado)':'legacy_x1000'}
    mode=modes[st.selectbox('Convenção do incremento na saída',list(modes),key='REPAIR_INTERVAL')]
    with st.expander('Bytes IL/XL usados no relatório por inline'):
        il=st.number_input('Primeiro byte Inline (base 1)',1,237,189,key='REPAIR_IL')
        xl=st.number_input('Primeiro byte Xline (base 1)',1,237,193,key='REPAIR_XL')
        st.caption('Estes campos são apenas para contagem por inline; os headers de geometria são copiados, não reconstruídos.')
    default=os.path.splitext(source)[0]+'_z_corrigido_v24.sgy'
    out=st.text_input('Novo arquivo de saída',value=default,key='REPAIR_OUTPUT')
    ok=st.checkbox('Conferi origem, dz, profundidade final e codificação de entrada com o projeto original',key='REPAIR_CONFIRM')
    if st.button('Gravar cópia corrigida e executar QC',disabled=not ok,key='REPAIR_RUN'):
        try:
            prog=st.progress(0,text='Preparando…')
            def progress(p,msg):prog.progress(int(max(0,min(100,p))),text=msg)
            r=repair_existing_classes(source,out,z0,dz,int(k),enc,mode,int(il),int(xl),progress)
            st.success(f"QC PASS — {r['vertical_start']:g}–{r['vertical_end']:g} m; classes 1–{k}, zero=não classificado.")
            st.json(r)
            st.write('Reimporte a NOVA cópia no HRS como Depth/m. Use o dz físico do relatório; configure 0 como não classificado e paleta 1–K. O QC não testa a interface HRS.')
        except Exception as e:st.exception(e)
