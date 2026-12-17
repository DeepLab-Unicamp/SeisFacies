# SeisFacies v2.7 — Escopo da verificação

Pacote de distribuição conferido em 17/12/2026 com numpy, scipy, pandas, scikit-learn e pytest. Resultado: 82 testes aprovados, com 1 aviso esperado de convergência do MLPRegressor em ensaio abreviado.

Suíte herdada v2.6: treinamento A/B, K-Means/GMM, serialização, escala de classes, exportação SEG-Y com geometrias sintéticas e rotinas de tela simuladas.

Testes v2.7: cosseno da fase, quadratura de Hilbert, derivada vertical analítica, média absoluta com janela ímpar, proteção do sweetness temporal contra denominador quase zero e lógica de estado do widget de importação externa.

O ambiente desta revisão não contém Streamlit nem segyio; a interface gráfica e a importação com os SEG-Y reais do SEAP/HRS ainda exigem teste local.

Amostras sintéticas são demonstrações metodológicas, não resultados geológicos do SEAP.
