# SeisFacies v2.7 — Guia de instalação e operação

Atualização de 17/12/2026. A v2.7 conserva as funções de importação de horizontes, classificação (K-Means, GMM, SOM, AE+KMeans), armazenamento de atributos, exportação SEG-Y/ASCII, correção do eixo PSDM e transferência do modelo A para B disponíveis nas versões anteriores.

## 1. Como executar
Na pasta extraída, instalar as dependências, caso necessário:

```bash
python -m pip install -r requirements.txt
python -m streamlit run seismic_facies_app_v2_7.py
```

No Windows, também é possível executar `iniciar_v2_7.bat` após configurar o Python.

## 2. Correção de interface — atributo externo
O seletor de arquivos do campo **Caminho do SEG-Y do atributo externo** foi ajustado para atualizar o estado antes de instanciar o campo de texto. A alteração corrige o trecho que provocava `StreamlitAPIException: st.session_state.EXT_ATTR_PATH_INPUT cannot be modified after the widget ...`.

**Teste real sugerido:** abrir o aplicativo, selecionar um SEG-Y externo com `Procurar atributo externo`, verificar se o caminho aparece corretamente e clicar `Validar e importar atributo`. O arquivo será aceito apenas depois do controle de geometria: IL/XL, amostras verticais e, opcionalmente, X/Y. O controle de qualidade deve ser interpretado, não contornado artificialmente.

## 3. Quatro atributos adicionais inspirados no Hampson-Russell
Novos descritores selecionáveis no painel `Atributos a calcular`:

| Nome na interface | Definição matemática simplificada | Cuidados |
| --- | --- | --- |
| Cosine Instantaneous Phase | `cos(phi)` com phi = fase do sinal analítico | Adimensional; valores de -1 a +1 |
| Quadrature Trace | Parte imaginária do traço analítico: `envelope * sin(phi)` | Sensível à fase e polaridade |
| Vertical Trace Derivative | Primeira derivada `dA/dz` em PSDM, ou `dA/dt` em tempo | PSDM: amplitude/m; em domínio temporal configurado em ms: amplitude/ms |
| Mean Absolute Amplitude (windowed) | Média móvel vertical de `abs(amplitude)` | Janela ímpar de amostras, configurável |

São implementações matemáticas transparentes, **não** uma cópia dos algoritmos proprietários, parâmetros ou filtros do HRS. Portanto, não se deve alegar equivalência numérica sem comparar lado a lado sobre o mesmo SEG-Y.

## 4. Especificidades de PSDM
- Em profundidade, `Instantaneous Vertical Wavenumber (cycles/m)` substitui `Instantaneous Frequency (Hz)`; não interpretá-lo como Hz.
- `Sweetness` temporal foi desabilitado para PSDM, porque depende de frequência temporal válida. Para usá-lo, é necessário um workflow em tempo validado.
- A versão `log(AI) centralizada` derivada da integral temporal também não está disponível em PSDM. A verdadeira `P-impedance` invertida deve ser trazida como atributo externo co-registrado.
- `Curvedness (||H||_F)` não é sinônimo de curvature Kmax/Kmin do HRS; não compare sem especificar definições.

## 5. Classificação e transferência A→B
1. Carregar um subvolume piloto, confirmar IL/XL/XY e origem/incremento vertical.
2. Calcular atributos em etapas menores (se necessário) e salvar o conjunto de atributos e parâmetros usados.
3. Rodar K-Means ou GMM na área A, na seção 4.5 salvar `modelo_A_*.joblib` (inclui StandardScaler, modelo, features em ordem, parâmetros e metadados).
4. Abrir área B, calcular **os mesmos** atributos, com os **mesmos** parâmetros. Carregar arquivo `.joblib` de fonte confiável, executar os controles de compatibilidade e aplicar sem retreinamento.
5. Para avaliar generalização, excluir a área comum entre A e B das amostras de validação. Mapas de classes dependem de interpretação geológica independente: `cluster` não é automaticamente uma fácies.
6. Exportar classe com `0 = sem classe` e `1..K = classes`. Confirmar geometria/headers no destino.

A exportação do modelo funciona **apenas para K-Means e GMM** nesta versão. SOM e AE+KMeans seguem disponíveis para classificações locais.

## 6. Limites dos testes
A suíte local realizou **82 testes automatizados aprovados** (um aviso de não convergência do MLPRegressor no teste abreviado). Inclui funções de atributos, controle de estado do seletor por teste simulado, exportação/headers sintéticos e regressão A→B. Ainda é necessário executar teste visual no Streamlit e validar com um SEG-Y real do SEAP no computador da Marcela; não foram demonstradas comparações numéricas com HRS.

Para o projeto de mestrado, recomenda-se iniciar com RMS, envelope, semblance e/ou descritores de geometria validados; só incorporar as quatro novidades se responderem a uma hipótese geológica específica.
