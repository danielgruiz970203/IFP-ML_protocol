# Tuning de regressores com features fixas

O script `tune_fixed_features.py` lê a tabela de resultados, seleciona os
melhores candidatos pela validação robusta e ajusta somente os hiperparâmetros
do regressor. Nenhum seletor de atributos é executado durante o tuning.

## Arquivos necessários

### 1. Tabela de ranking

Pode ser a tabela Markdown/TSV de condições já produzida. Ela pode conter
somente `file_name`, `site`, `water_condition`, `scoring_function`, as demais
condições da base e `Regressor`. Se `Q^2cv` não estiver presente, o script o
obtém automaticamente do arquivo correspondente
`<file_name>_pp_summary_cv.csv`.

Se a tabela já contiver `Q^2cv`, `sdQ^2cv` e as outras métricas, elas serão
usadas diretamente.

As colunas de teste e `Q^2_Opt` não participam da seleção.

### 2. Pasta `compilado_de_resultados`

Com `--results-dir`, o script reconstrói automaticamente os caminhos.

Para cada linha, ele procura:

```text
compilado_de_resultados/<file_name>_pp_summary_cv.csv
compilado_de_resultados/<base_sem_seletor>.xlsx
```

Por exemplo:

```text
file_name = a3b4_anh_asp_B1024_cnt_R2_L10_ifp_H_KBest-MutualInformation
selector  = KBest-MutualInformation

resumo = a3b4_anh_asp_B1024_cnt_R2_L10_ifp_H_KBest-MutualInformation_pp_summary_cv.csv
base   = a3b4_anh_asp_B1024_cnt_R2_L10_ifp_H.xlsx
```

O resumo deve conter a coluna `Regressor` e as colunas
`incvfeature(%)|<feature>`. O prefixo `incvfeature(%)|` é removido
automaticamente: por exemplo, `incvfeature(%)|PubchemFP143` é procurada na
base como `PubchemFP143`. Por padrão, todas as features que aparecem nessas
colunas com frequência maior que zero são utilizadas. O limite pode ser
alterado por `--feature-frequency-min`.

O alvo padrão é `pKi_value`. O arquivo XLSX deve conter as 79 moléculas. Se não
houver uma coluna de divisão, o script usa `spxy_kennardstone()` de
`split_postprocessing.py`, que por sua vez utiliza `Kennardstone.py`, para
reproduzir a divisão SPXY/Kennard-Stone usada em `main_run.py`. O parâmetro
`--test-size` é uma fração, normalmente `0.2`, e não o número absoluto de
moléculas. Como a função aplica a fração dentro de cada faixa de `y`, o número
final pode ser 15 ou 16 em uma base de 79 moléculas, dependendo do
arredondamento por faixa. Não é usado `train_test_split` nessa etapa.

Os três arquivos de projeto devem estar na mesma pasta de módulos:

```text
modules/
├── main_run.py
├── split_postprocessing.py
├── Kennardstone.py
└── tune_fixed_features.py
```

O script importa `RANDOM_STATE` e `REGRESSORS_CORE` diretamente de
`main_run.py`. Assim, os estimadores-base e os parâmetros que não fazem parte
da busca permanecem iguais aos usados na construção original. O argumento
`--random-state` assume o valor definido em `main_run.py` (atualmente 42).

Por padrão, a métrica SPXY é inferida da representação: `jaccard` para
features binárias e `tanimoto_cnt` para features de contagem. Para reproduzir
exatamente uma escolha específica do projeto, informe-a explicitamente com
`--spxy-metric`.

Uma coluna explícita de divisão também pode ser usada com `--split-column`.

### Alternativa: manifesto manual

O manifesto liga cada linha da tabela aos arquivos reais:

```csv
file_name,Regressor,train_file,test_file,features_file,target_column
a7t_anh_chemscore_B2048_bin_R2_L10_ifp_H_pubchemfp_KBest-f_regression,ElasticNet,data/a7t_train.csv,data/a7t_test.csv,features/a7t_elasticnet.txt,pKi
```

Os caminhos relativos são resolvidos a partir da pasta do manifesto.

Colunas obrigatórias:

- `file_name`
- `Regressor`
- `train_file`
- `features_file`

Colunas opcionais:

- `test_file`: necessário somente com `--evaluate-test`
- `target_column`: pode ser substituído por `--target-column`

### 3. Lista de features no modo manifesto

Pode ser TXT, JSON, CSV ou TSV. Em TXT, use uma feature por linha:

```text
ifp_14
ifp_203
ifp_817
pubchem_92
```

Em JSON:

```json
{"features": ["ifp_14", "ifp_203", "ifp_817", "pubchem_92"]}
```

Em CSV/TSV, use uma coluna chamada `feature`; se ela não existir, a primeira
coluna será usada.

## Instalação

```bash
python -m pip install pandas numpy scipy scikit-learn joblib openpyxl pyarrow
```

## Uso automático com `compilado_de_resultados`

```bash
python tune_fixed_features.py \
  --ranking "modelos_site1.md" \
  --results-dir compilado_de_resultados \
  --output-dir tuning_results \
  --site a7t \
  --target-column pKi_value \
  --top-n 50 \
  --max-per-file 0 \
  --feature-frequency-min 0 \
  --outer-folds 5 \
  --inner-folds 5 \
  --n-iter 60 \
  --test-size 0.2 \
  --spxy-metric jaccard \
  --n-jobs 12 \
  --random-state 42
```

Para uma tabela que contenha os quatro sítios, filtre ou forneça uma tabela por
sítio. O `--top-n` deve ser 50 para os sítios 1–3 e 25 para o sítio 4.

O teste não é executado por padrão. Depois que o modelo final estiver definido,
é possível solicitá-lo explicitamente:

```bash
python tune_fixed_features.py \
  --ranking "modelos_site1.md" \
  --results-dir compilado_de_resultados \
  --output-dir tuning_results_with_test \
  --target-column pKi_value \
  --top-n 50 \
  --n-iter 60 \
  --n-jobs 12 \
  --evaluate-test
```

Para testar somente alguns candidatos:

```bash
python tune_fixed_features.py \
  --ranking "modelos_site1.md" \
  --results-dir compilado_de_resultados \
  --output-dir tuning_smoke_test \
  --target-column pKi_value \
  --top-n 50 \
  --only-ranks 1,2 \
  --n-iter 5 \
  --n-jobs 2
```

Para retomar uma execução interrompida, acrescente `--resume`.

### RandomizedSearchCV ou GridSearchCV?

O script usa `RandomizedSearchCV` dentro da CV aninhada. Isso é intencional:
os espaços de hiperparâmetros usam distribuições contínuas (por exemplo,
escalas logarítmicas para `alpha`, `C` e `gamma`) e uma grade completa testaria
o produto cartesiano de todas as combinações.

Para a campanha com 175 candidatos, recomenda-se uma primeira fase com
`--n-iter 20`, seguida de uma segunda fase com `--n-iter 60` ou `100` apenas
para os finalistas. `GridSearchCV` é mais apropriado como refinamento final de
um ou poucos modelos, usando uma grade pequena centrada nos valores
encontrados pelo RandomizedSearchCV.

## Saídas

- `selected_candidates.csv`: candidatos escolhidos antes do tuning;
- `tuning_summary.csv`: ranqueamento após o tuning;
- `models/*.joblib`: pipelines finais ajustados no conjunto de treino produzido pelo SPXY;
- `details/*__outer_folds.csv`: resultados dos folds externos;
- `details/*.json`: features, parâmetros e métricas de cada candidato;
- `search_results/*.csv`: resultados completos da busca final;
- `errors.json`: candidatos que falharam, se houver.

## Observação metodológica

Se a lista fixa de features foi selecionada usando todas as 63 moléculas e a
atividade biológica, a CV do tuning estima a generalização condicionada a essa
lista, mas não reavalia a etapa de seleção de atributos. Para preservar uma CV
completamente aninhada sem repetir a seleção, seriam necessárias listas de
features previamente obtidas separadamente para cada fold externo e os mesmos
índices de divisão usados na seleção original.
