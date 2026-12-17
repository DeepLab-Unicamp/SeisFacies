# Comece aqui — SeisFacies v2.7

**Execute** `python -m streamlit run seismic_facies_app_v2_7.py` na pasta extraída, após instalar `requirements.txt`. Ou use `iniciar_v2_7.bat` no Windows.

**O que mudou:** seletor de atributo externo corrigido; 4 atributos inspirados no HRS (cosseno da fase instantânea, traço em quadratura, derivada vertical, amplitude absoluta média em janela); melhor distinção dos eixos PSDM e tempo.

**O que permanece:** cálculo acumulativo de atributos, classificação local com 4 métodos, salvamento K-Means/GMM em `.joblib`, aplicação em B sem treinar novamente, exportação de classes 1–K e 0=sem classe.

**Para a Marcela:** (1) comece em um subvolume pequeno, (2) confirme profundidade e geometria, (3) teste primeiro 2–4 atributos robustos, (4) importe atributo externo pelo botão `Procurar atributo externo`, (5) analise resultados contra interpretação arquitetural independente e poços.

**PSDM:** em dados PSDM o `Sweetness` temporal permanece indisponível, evitando uso físico incorreto de frequência em Hz. Curvedness do SeisFacies não reproduz Kmax/Kmin do HRS.

**Leia:** `Guia_Rapido_SeisFacies_v2_7.pdf` (uma página), `README_V2_7.md` (instruções completas) e `TEST_REPORT_V2_7.md` (escopo do teste).

**Observação:** não se deve confundir uma classe matemática com uma fácies ou considerar que atributos inspirados no HRS sejam equivalentes ao processamento proprietário sem validação.
