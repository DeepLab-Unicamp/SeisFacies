"""CLI: repair PSDM origin and class coding without training or resampling."""
import argparse
import json
from segy_export_v24 import repair_existing_classes


def main():
    p=argparse.ArgumentParser(description='Corrigir origem PSDM e classes sem recalcular o clustering.')
    p.add_argument('entrada');p.add_argument('saida')
    p.add_argument('--z0',type=float,required=True,help='Origem real absoluta em metros')
    p.add_argument('--dz',type=float,required=True,help='Incremento real em metros')
    p.add_argument('--classes',type=int,required=True)
    p.add_argument('--entrada-codificada',choices=['legacy','one_based'],default='legacy')
    p.add_argument('--intervalo',choices=['preserve','native','legacy_x1000'],default='preserve')
    p.add_argument('--iline-byte',type=int,default=189);p.add_argument('--xline-byte',type=int,default=193)
    a=p.parse_args()
    try:r=repair_existing_classes(a.entrada,a.saida,a.z0,a.dz,a.classes,a.entrada_codificada,a.intervalo,a.iline_byte,a.xline_byte)
    except (ValueError,OSError) as e:p.exit(2,f'ERRO: {e}\n')
    print(json.dumps(r,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
