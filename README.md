# Modelos de classificação baseados em árvores de decisão: uma comparação aplicada em R

Código da aplicação do Trabalho de Conclusão de Curso de Carlos Sergio Santana
Marques Junior, orientado pelo Prof. Dr. Lupércio França Bessegato
(Departamento de Estatística, Universidade Federal de Juiz de Fora, 2026).

A aplicação compara ID3, C4.5, CART, *bagging* e *Random Forest* nos dados
`PimaIndiansDiabetes2` do pacote `mlbench`, com a análise discriminante linear e
a regressão logística como referência.

## Arquivos

- [`codigo_aplicacao.md`](codigo_aplicacao.md): código com as tabelas e os
  gráficos já gerados. É o arquivo para ler aqui no GitHub.
- [`codigo_aplicacao.Rmd`](codigo_aplicacao.Rmd): R Markdown que gera o `.md` e
  as figuras da pasta `codigo_aplicacao_files`.

## Como rodar

- R (testado na versão 4.5.0) e Java 64 bits, usado pelo RWeka.
- Pacotes: mlbench, rpart, rpart.plot, RWeka, randomForest, pROC, ggplot2,
  knitr, microbenchmark e MASS.
- O ID3 vem do pacote `simpleEducationalLearningSchemes` do Weka. Os comandos
  para instalá-lo estão comentados no bloco `id3` do Rmd.
- Se o seu `mlbench` não tiver o `PimaIndiansDiabetes2`, rode uma vez o bloco
  `extrair-dados`, que baixa o conjunto do arquivo do CRAN.

Depois, abra o `codigo_aplicacao.Rmd` no RStudio e clique em **Knit** (leva uns
3 minutos). Com a semente fixa (2026), os resultados são sempre os mesmos; só a
tabela de tempos muda de uma execução para outra.
