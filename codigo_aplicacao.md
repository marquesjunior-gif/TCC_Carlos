Modelos de classificação baseados em árvores de decisão: uma comparação
aplicada em R
================
Carlos Sergio Santana Marques Junior  
Orientador: Prof. Dr. Lupércio França Bessegato  
Trabalho de Conclusão de Curso, Departamento de Estatística, UFJF  
Juiz de Fora, 2026

- [Pacotes e dados](#pacotes-e-dados)
- [Valores ausentes](#valores-ausentes)
  - [Exclusão ou imputação](#exclusão-ou-imputação)
- [Análise exploratória](#análise-exploratória)
- [Componentes principais](#componentes-principais)
- [Normalidade e separação entre as
  classes](#normalidade-e-separação-entre-as-classes)
- [Funções da avaliação](#funções-da-avaliação)
- [Escolha das preditoras](#escolha-das-preditoras)
- [Validação cruzada](#validação-cruzada)
- [Desempenho dos classificadores](#desempenho-dos-classificadores)
  - [Importância por permutação](#importância-por-permutação)
- [Modelos ajustados a todas as
  observações](#modelos-ajustados-a-todas-as-observações)
  - [ID3](#id3)
  - [C4.5](#c45)
  - [CART](#cart)
  - [Bagging e Random Forest](#bagging-e-random-forest)
  - [Classificadores de referência](#classificadores-de-referência)
- [Probabilidade a priori e custos (regra do
  ECM)](#probabilidade-a-priori-e-custos-regra-do-ecm)
  - [Curvas ROC](#curvas-roc)
- [Tempo de execução](#tempo-de-execução)
- [Sessão](#sessão)

Código da aplicação do TCC. Os dados são o conjunto
`PimaIndiansDiabetes2` do pacote `mlbench`. O RWeka (C4.5 e ID3) precisa
do Java 64 bits instalado.

| Variável   | Descrição                                               | Unidade  |
|------------|---------------------------------------------------------|----------|
| `pregnant` | Número de vezes em que a mulher esteve grávida          | contagem |
| `glucose`  | Glicose plasmática 2 horas após a carga oral de glicose | mg/dl    |
| `pressure` | Pressão arterial diastólica                             | mm Hg    |
| `triceps`  | Espessura da dobra cutânea do tríceps                   | mm       |
| `insulin`  | Insulina sérica 2 horas após a carga oral de glicose    | μU/ml    |
| `mass`     | Índice de massa corporal                                | kg/m²    |
| `pedigree` | Histórico familiar de diabetes (função de pedigree)     | escore   |
| `age`      | Idade no exame                                          | anos     |
| `diabetes` | Diabetes diagnosticado em até cinco anos após o exame   | neg, pos |

## Pacotes e dados

``` r
# install.packages(c("mlbench", "rpart", "rpart.plot", "RWeka", "randomForest",
#                    "pROC", "ggplot2", "knitr", "microbenchmark", "MASS"))

# pasta fixa para os pacotes do Weka; sem isso o ID3 precisa ser
# reinstalado a cada sessão
Sys.setenv(WEKA_HOME = file.path(path.expand("~"), "wekafiles"))
dir.create(Sys.getenv("WEKA_HOME"), showWarnings = FALSE)

library(mlbench)
library(rpart)
library(rpart.plot)
library(RWeka)
library(randomForest)
library(pROC)
library(ggplot2)
library(knitr)
library(microbenchmark)

options(OutDec = ",")   # vírgula decimal nas tabelas e gráficos

semente <- 2026
k <- 5            # folds da validação cruzada
n_arvores <- 500  # árvores do bagging e da random forest

fmt <- function(x, d = 3) formatC(x, format = "f", digits = d)
fmt_p <- function(p) ifelse(p < 0.001, "< 0,001", fmt(p))
cores <- c(neg = "#0072B2", pos = "#D55E00")
```

O ID3 não vem no Weka padrão: está no pacote
`simpleEducationalLearningSchemes`.

``` r
# só na primeira vez:
# WPM("refresh-cache")
# WPM("install-package", "simpleEducationalLearningSchemes")
WPM("load-package", "simpleEducationalLearningSchemes")
ID3 <- make_Weka_classifier("weka/classifiers/trees/Id3",
                            package = "simpleEducationalLearningSchemes")
```

As versões mais novas do `mlbench` não trazem mais o conjunto. Nesse
caso, o bloco abaixo (rodar uma vez) extrai os dados da versão 2.1-9 do
arquivo do CRAN.

``` r
arquivo <- tempfile(fileext = ".tar.gz")
download.file("https://cran.r-project.org/src/contrib/Archive/mlbench/mlbench_2.1-9.tar.gz",
              arquivo, mode = "wb")
alvo <- grep("^mlbench/data/PimaIndiansDiabetes2\\.", untar(arquivo, list = TRUE),
             value = TRUE)
pasta <- tempfile()
untar(arquivo, files = alvo, exdir = pasta)
load(file.path(pasta, alvo))
saveRDS(PimaIndiansDiabetes2, "PimaIndiansDiabetes2.rds")
```

``` r
if ("PimaIndiansDiabetes2" %in% data(package = "mlbench")$results[, "Item"]) {
  data("PimaIndiansDiabetes2", package = "mlbench")
  dados <- PimaIndiansDiabetes2
} else {
  dados <- readRDS("PimaIndiansDiabetes2.rds")
}

preditoras <- setdiff(names(dados), "diabetes")
p <- length(preditoras)
n <- nrow(dados)

table(dados$diabetes)
```

    ## 
    ## neg pos 
    ## 500 268

``` r
prevalencia <- mean(dados$diabetes == "pos")

n_ausentes <- colSums(is.na(dados[preditoras]))
pct_ausentes <- 100 * n_ausentes / n
mais_ausentes <- names(sort(pct_ausentes, decreasing = TRUE))[1:2]
completos <- dados[complete.cases(dados), ]
nrow(completos)
```

    ## [1] 392

## Valores ausentes

``` r
# cada linha é uma observação, ordenadas pelo padrão de ausência
ordem <- order(dados$diabetes, is.na(dados$insulin), is.na(dados$triceps),
               is.na(dados$pressure), is.na(dados$mass), is.na(dados$glucose))
classe <- dados$diabetes[ordem]
mapa <- data.frame(
  variavel = factor(rep(preditoras, each = n), levels = preditoras,
                    labels = paste0(preditoras, " (", fmt(pct_ausentes, 1), "%)")),
  diabetes = rep(classe, p),
  linha = rep(ave(seq_len(n), classe, FUN = seq_along), p),
  situacao = ifelse(unlist(lapply(dados[ordem, preditoras], is.na)),
                    "Ausente", "Observado")
)

ggplot(mapa, aes(variavel, linha, fill = situacao)) +
  geom_tile() +
  facet_wrap(~ diabetes, scales = "free_y") +
  scale_y_reverse(expand = c(0, 0)) +
  scale_fill_manual(values = c(Ausente = "grey20", Observado = "grey88"), name = NULL) +
  labs(x = NULL, y = "Observações") +
  theme_bw() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1),
        panel.grid = element_blank(), legend.position = "bottom")
```

<img src="codigo_aplicacao_files/figure-gfm/fig-ausentes-1.png" style="display: block; margin: auto;" />

A ausência depende da classe? Teste exato de Fisher para cada variável.

``` r
vars_ausentes <- preditoras[n_ausentes > 0]
aus_classe <- t(sapply(vars_ausentes, function(v) {
  tab <- table(factor(is.na(dados[[v]]), levels = c(FALSE, TRUE)), dados$diabetes)
  c(neg = 100 * tab[2, "neg"] / sum(tab[, "neg"]),
    pos = 100 * tab[2, "pos"] / sum(tab[, "pos"]),
    p = fisher.test(tab)$p.value)
}))

kable(data.frame(fmt(aus_classe[, 1:2], 1), fmt_p(aus_classe[, "p"])),
      col.names = c("Ausentes em neg (%)", "Ausentes em pos (%)", "Valor p"),
      align = "c", caption = "Valores ausentes por classe")
```

|          | Ausentes em neg (%) | Ausentes em pos (%) | Valor p |
|:---------|:-------------------:|:-------------------:|:-------:|
| glucose  |         0,6         |         0,7         |  1,000  |
| pressure |         3,8         |         6,0         |  0,203  |
| triceps  |        27,8         |        32,8         |  0,159  |
| insulin  |        47,2         |        51,5         |  0,289  |
| mass     |         1,8         |         0,7         |  0,346  |

Valores ausentes por classe

As mulheres sem `insulin` diferem das demais nas outras preditoras?

``` r
v_aus <- mais_ausentes[1]
falta <- is.na(dados[[v_aus]])
comp_aus <- t(sapply(setdiff(preditoras, v_aus), function(v) {
  x <- dados[[v]]
  c(n_com = sum(!is.na(x[!falta])), media_com = mean(x[!falta], na.rm = TRUE),
    n_sem = sum(!is.na(x[falta])), media_sem = mean(x[falta], na.rm = TRUE),
    d = (mean(x[falta], na.rm = TRUE) - mean(x[!falta], na.rm = TRUE)) /
      sd(x, na.rm = TRUE))
}))

kable(comp_aus, digits = c(0, 2, 0, 2, 2),
      col.names = c(paste(c("n", "Média"), "com", v_aus),
                    paste(c("n", "Média"), "sem", v_aus), "d"),
      caption = paste("Demais preditoras segundo a ausência de", v_aus))
```

|          | n com insulin | Média com insulin | n sem insulin | Média sem insulin |     d |
|:---------|--------------:|------------------:|--------------:|------------------:|------:|
| pregnant |           394 |              3,29 |           374 |              4,43 |  0,34 |
| glucose  |           393 |            122,62 |           370 |            120,70 | -0,06 |
| pressure |           394 |             70,65 |           339 |             74,44 |  0,31 |
| triceps  |           394 |             29,11 |           147 |             29,28 |  0,02 |
| mass     |           393 |             33,07 |           364 |             31,79 | -0,18 |
| pedigree |           394 |              0,53 |           374 |              0,42 | -0,33 |
| age      |           394 |             30,81 |           374 |             35,80 |  0,42 |

Demais preditoras segundo a ausência de insulin

### Exclusão ou imputação

As imputações abaixo usam a base inteira e servem só para comparação: os
classificadores usam apenas observações completas.

``` r
imputar <- function(f) {
  b <- dados
  for (v in preditoras) b[[v]][is.na(b[[v]])] <- f(dados[[v]], na.rm = TRUE)
  b
}
dados_media <- imputar(mean)
dados_mediana <- imputar(median)

# kNN: média dos q vizinhos completos mais próximos (distância euclidiana
# nas variáveis padronizadas que a observação tem registradas)
q <- 10
Z <- scale(as.matrix(dados[preditoras]))
doadores <- which(complete.cases(Z))
dados_knn <- dados
for (i in which(!complete.cases(Z))) {
  obs <- !is.na(Z[i, ])
  d <- sqrt(rowSums(sweep(Z[doadores, obs, drop = FALSE], 2, Z[i, obs])^2))
  vizinhos <- doadores[order(d)[1:q]]
  for (v in preditoras[!obs]) dados_knn[i, v] <- mean(dados[vizinhos, v])
}

# desvio padrão das duas variáveis com mais ausentes e correlação com a
# preditora mais correlacionada a cada uma
correl <- cor(dados[preditoras], use = "pairwise.complete.obs")
par_de <- sapply(mais_ausentes, function(v) {
  outras <- setdiff(preditoras, v)
  outras[which.max(abs(correl[v, outras]))]
})
bases <- list("Valores disponíveis" = dados, "Média" = dados_media,
              "Mediana" = dados_mediana, "kNN (q = 10)" = dados_knn)
tab_imputacao <- sapply(bases, function(b) {
  c(sapply(mais_ausentes, function(v) sd(b[[v]], na.rm = TRUE)),
    sapply(mais_ausentes, function(v) cor(b[[v]], b[[par_de[v]]], use = "complete.obs")))
})
rownames(tab_imputacao) <- c(paste("Desvio padrão de", mais_ausentes),
                             paste0("Correlação ", mais_ausentes, "–", par_de))

kable(tab_imputacao, digits = 2, align = "c",
      caption = "Desvio padrão e correlação antes e depois da imputação")
```

|                            | Valores disponíveis | Média | Mediana | kNN (q = 10) |
|:---------------------------|:-------------------:|:-----:|:-------:|:------------:|
| Desvio padrão de insulin   |       118,78        | 85,02 |  86,38  |    94,95     |
| Desvio padrão de triceps   |        10,48        | 8,79  |  8,79   |     9,38     |
| Correlação insulin–glucose |        0,58         | 0,42  |  0,42   |     0,61     |
| Correlação triceps–mass    |        0,65         | 0,54  |  0,54   |     0,66     |

Desvio padrão e correlação antes e depois da imputação

Efeito de usar só os casos completos ou de imputar pela mediana:

``` r
impacto <- t(sapply(preditoras, function(v) {
  x <- dados[[v]]
  c(media = mean(x, na.rm = TRUE),
    media_completos = mean(completos[[v]]),
    d = (mean(completos[[v]]) - mean(x, na.rm = TRUE)) / sd(x, na.rm = TRUE),
    dp = sd(x, na.rm = TRUE),
    dp_mediana = sd(dados_mediana[[v]]))
}))
round(impacto, 3)
```

    ##            media media_completos      d      dp dp_mediana
    ## pregnant   3,845           3,301 -0,161   3,370      3,370
    ## glucose  121,687         122,628  0,031  30,536     30,438
    ## pressure  72,405          70,663 -0,141  12,382     12,097
    ## triceps   29,153          29,145 -0,001  10,477      8,791
    ## insulin  155,548         156,056  0,004 118,776     86,383
    ## mass      32,457          33,086  0,091   6,925      6,875
    ## pedigree   0,472           0,523  0,154   0,331      0,331
    ## age       33,241          30,865 -0,202  11,760     11,760

``` r
# maior mudança nas correlações em relação aos pares completos
max(abs(cor(dados_mediana[preditoras]) - correl))
```

    ## [1] 0,1617357

``` r
max(abs(cor(completos[preditoras]) - correl))
```

    ## [1] 0,1352672

## Análise exploratória

``` r
resumo <- t(sapply(dados[preditoras], function(x) {
  c(min(x, na.rm = TRUE), quantile(x, 0.25, na.rm = TRUE, names = FALSE),
    median(x, na.rm = TRUE), mean(x, na.rm = TRUE),
    quantile(x, 0.75, na.rm = TRUE, names = FALSE), max(x, na.rm = TRUE),
    sd(x, na.rm = TRUE))
}))
tab_resumo <- fmt(resumo, 1)
tab_resumo["pedigree", ] <- fmt(resumo["pedigree", ], 3)
tab_resumo <- cbind(tab_resumo, n_ausentes, fmt(pct_ausentes, 1))

kable(tab_resumo, align = "r",
      col.names = c("Mínimo", "1º quartil", "Mediana", "Média", "3º quartil",
                    "Máximo", "Desvio padrão", "Ausentes", "Ausentes (%)"),
      caption = "Medidas-resumo das preditoras")
```

|          | Mínimo | 1º quartil | Mediana | Média | 3º quartil | Máximo | Desvio padrão | Ausentes | Ausentes (%) |
|:---------|-------:|-----------:|--------:|------:|-----------:|-------:|--------------:|---------:|-------------:|
| pregnant |    0,0 |        1,0 |     3,0 |   3,8 |        6,0 |   17,0 |           3,4 |        0 |          0,0 |
| glucose  |   44,0 |       99,0 |   117,0 | 121,7 |      141,0 |  199,0 |          30,5 |        5 |          0,7 |
| pressure |   24,0 |       64,0 |    72,0 |  72,4 |       80,0 |  122,0 |          12,4 |       35 |          4,6 |
| triceps  |    7,0 |       22,0 |    29,0 |  29,2 |       36,0 |   99,0 |          10,5 |      227 |         29,6 |
| insulin  |   14,0 |       76,2 |   125,0 | 155,5 |      190,0 |  846,0 |         118,8 |      374 |         48,7 |
| mass     |   18,2 |       27,5 |    32,3 |  32,5 |       36,6 |   67,1 |           6,9 |       11 |          1,4 |
| pedigree |  0,078 |      0,244 |   0,372 | 0,472 |      0,626 |  2,420 |         0,331 |        0 |          0,0 |
| age      |   21,0 |       24,0 |    29,0 |  33,2 |       41,0 |   81,0 |          11,8 |        0 |          0,0 |

Medidas-resumo das preditoras

``` r
faixas <- list(
  glucose = list(cortes = c(-Inf, 140, 200, Inf),
                 rotulos = c("abaixo de 140 (normal)", "140 a 199 (tolerância diminuída)",
                             "200 ou mais (diabetes)")),
  mass = list(cortes = c(-Inf, 25, 30, Inf),
              rotulos = c("abaixo de 25", "25 a 29,9 (sobrepeso)", "30 ou mais (obesidade)")),
  pressure = list(cortes = c(-Inf, 80, 90, Inf),
                  rotulos = c("abaixo de 80 (normal)", "80 a 89 (pré-hipertensão)",
                              "90 ou mais (hipertensão)"))
)
tab_faixas <- do.call(rbind, lapply(names(faixas), function(v) {
  faixa <- cut(dados[[v]], faixas[[v]]$cortes, labels = faixas[[v]]$rotulos, right = FALSE)
  pct <- 100 * prop.table(table(faixa, dados$diabetes), 2)
  data.frame(v, levels(faixa), as.vector(pct[, "neg"]), as.vector(pct[, "pos"]),
             as.vector(100 * prop.table(table(faixa))))
}))

kable(tab_faixas, digits = 1,
      col.names = c("Variável", "Faixa", "neg (%)", "pos (%)", "Total (%)"),
      caption = "Faixas clínicas de referência, por classe")
```

| Variável | Faixa                            | neg (%) | pos (%) | Total (%) |
|:---------|:---------------------------------|--------:|--------:|----------:|
| glucose  | abaixo de 140 (normal)           |    87,5 |    49,2 |      74,2 |
| glucose  | 140 a 199 (tolerância diminuída) |    12,5 |    50,8 |      25,8 |
| glucose  | 200 ou mais (diabetes)           |     0,0 |     0,0 |       0,0 |
| mass     | abaixo de 25                     |    20,2 |     2,6 |      14,0 |
| mass     | 25 a 29,9 (sobrepeso)            |    28,3 |    15,0 |      23,6 |
| mass     | 30 ou mais (obesidade)           |    51,5 |    82,3 |      62,4 |
| pressure | abaixo de 80 (normal)            |    76,1 |    64,3 |      72,0 |
| pressure | 80 a 89 (pré-hipertensão)        |    17,5 |    24,2 |      19,8 |
| pressure | 90 ou mais (hipertensão)         |     6,4 |    11,5 |       8,2 |

Faixas clínicas de referência, por classe

``` r
longo <- data.frame(variavel = factor(rep(preditoras, each = n), levels = preditoras),
                    valor = unlist(dados[preditoras], use.names = FALSE),
                    diabetes = rep(dados$diabetes, p))
longo <- longo[!is.na(longo$valor), ]

ggplot(longo, aes(diabetes, valor, fill = diabetes)) +
  geom_violin(alpha = 0.45, colour = "grey40", linewidth = 0.3) +
  geom_boxplot(width = 0.12, fill = "white", outlier.size = 0.6,
               outlier.alpha = 0.6, outlier.colour = "grey30") +
  facet_wrap(~ variavel, scales = "free_y", ncol = 4) +
  scale_fill_manual(values = cores) +
  labs(x = "Classe", y = NULL) +
  theme_bw() +
  theme(legend.position = "none")
```

<img src="codigo_aplicacao_files/figure-gfm/violino-1.png" style="display: block; margin: auto;" />

``` r
ggplot(longo, aes(valor, fill = diabetes, colour = diabetes)) +
  geom_density(alpha = 0.35) +
  facet_wrap(~ variavel, scales = "free", ncol = 4) +
  scale_fill_manual(values = cores, name = "Classe") +
  scale_colour_manual(values = cores, name = "Classe") +
  labs(x = NULL, y = "Densidade") +
  theme_bw() +
  theme(legend.position = "bottom", axis.text.y = element_blank(),
        axis.ticks.y = element_blank())
```

<img src="codigo_aplicacao_files/figure-gfm/densidades-1.png" style="display: block; margin: auto;" />

``` r
y <- dados$diabetes
tab_classe <- t(sapply(preditoras, function(v) {
  x <- dados[[v]]
  c(mean(x[y == "neg"], na.rm = TRUE), sd(x[y == "neg"], na.rm = TRUE),
    mean(x[y == "pos"], na.rm = TRUE), sd(x[y == "pos"], na.rm = TRUE),
    abs(mean(x[y == "pos"], na.rm = TRUE) - mean(x[y == "neg"], na.rm = TRUE)) /
      sd(x, na.rm = TRUE))
}))

kable(tab_classe, digits = 2,
      col.names = c("Média (neg)", "Desvio padrão (neg)", "Média (pos)",
                    "Desvio padrão (pos)", "Diferença padronizada"),
      caption = "Preditoras por classe")
```

|          | Média (neg) | Desvio padrão (neg) | Média (pos) | Desvio padrão (pos) | Diferença padronizada |
|:---------|------------:|--------------------:|------------:|--------------------:|----------------------:|
| pregnant |        3,30 |                3,02 |        4,87 |                3,74 |                  0,47 |
| glucose  |      110,64 |               24,78 |      142,32 |               29,60 |                  1,04 |
| pressure |       70,88 |               12,16 |       75,32 |               12,30 |                  0,36 |
| triceps  |       27,24 |               10,03 |       33,00 |               10,33 |                  0,55 |
| insulin  |      130,29 |              102,48 |      206,85 |              132,70 |                  0,64 |
| mass     |       30,86 |                6,56 |       35,41 |                6,61 |                  0,66 |
| pedigree |        0,43 |                0,30 |        0,55 |                0,37 |                  0,36 |
| age      |       31,19 |               11,67 |       37,07 |               10,97 |                  0,50 |

Preditoras por classe

``` r
# valores atípicos pelo critério de Tukey (1,5 vez a amplitude interquartil)
atipicos <- sapply(c("neg", "pos"), function(g) {
  sapply(dados[y == g, preditoras], function(x) {
    q <- quantile(x, c(0.25, 0.75), na.rm = TRUE)
    sum(x < q[1] - 1.5 * diff(q) | x > q[2] + 1.5 * diff(q), na.rm = TRUE)
  })
})
atipicos
```

    ##          neg pos
    ## pregnant  10   0
    ## glucose   11   0
    ## pressure   7   5
    ## triceps    1   3
    ## insulin   16  12
    ## mass       2   6
    ## pedigree  20   4
    ## age       24   1

``` r
pontos <- function(x, y, ...) {
  points(x, y, pch = 19, cex = 0.35,
         col = adjustcolor(cores[as.character(dados$diabetes)], alpha.f = 0.5))
}
correlacao <- function(x, y, ...) {
  usr <- par("usr")
  on.exit(par(usr = usr))
  par(usr = c(0, 1, 0, 1))
  r <- cor(x, y, use = "complete.obs")
  text(0.5, 0.5, fmt(r, 2), cex = 1 + 1.5 * abs(r))
}
pairs(dados[preditoras], lower.panel = pontos, upper.panel = correlacao, gap = 0.4)
```

<img src="codigo_aplicacao_files/figure-gfm/correlacao-1.png" style="display: block; margin: auto;" />

## Componentes principais

Casos completos, variáveis padronizadas.

``` r
acp <- prcomp(completos[preditoras], scale. = TRUE)
autovalores <- acp$sdev^2
var_explicada <- autovalores / sum(autovalores)

par(mfrow = c(1, 2), mar = c(4.2, 4.2, 1, 1))
plot(autovalores, type = "b", pch = 19, xlab = "Componente", ylab = "Autovalor")
abline(h = 1, lty = 2, col = "grey40")
plot(acp$x[, 1], acp$x[, 2], pch = 19, cex = 0.6,
     col = adjustcolor(cores[as.character(completos$diabetes)], alpha.f = 0.6),
     xlab = paste0("Componente 1 (", fmt(100 * var_explicada[1], 1), "%)"),
     ylab = paste0("Componente 2 (", fmt(100 * var_explicada[2], 1), "%)"))
legend("topright", legend = names(cores), col = cores, pch = 19, bty = "n",
       title = "Classe")
```

<img src="codigo_aplicacao_files/figure-gfm/acp-1.png" style="display: block; margin: auto;" />

``` r
kable(data.frame(seq_along(autovalores), fmt(autovalores), fmt(100 * var_explicada, 1),
                 fmt(100 * cumsum(var_explicada), 1)),
      col.names = c("Componente", "Autovalor", "Variância explicada (%)",
                    "Variância acumulada (%)"),
      align = "c", caption = "Autovalores e variância explicada")
```

| Componente | Autovalor | Variância explicada (%) | Variância acumulada (%) |
|:----------:|:---------:|:-----------------------:|:-----------------------:|
|     1      |   2,560   |          32,0           |          32,0           |
|     2      |   1,557   |          19,5           |          51,5           |
|     3      |   1,199   |          15,0           |          66,4           |
|     4      |   0,956   |          11,9           |          78,4           |
|     5      |   0,720   |           9,0           |          87,4           |
|     6      |   0,401   |           5,0           |          92,4           |
|     7      |   0,311   |           3,9           |          96,3           |
|     8      |   0,297   |           3,7           |          100,0          |

Autovalores e variância explicada

``` r
# cargas nos primeiros componentes até 70% da variância
m_cp <- which(cumsum(var_explicada) >= 0.70)[1]
cargas <- acp$rotation[, 1:m_cp, drop = FALSE] %*% diag(acp$sdev[1:m_cp], nrow = m_cp)
comunalidade <- rowSums(cargas^2)
tab_cargas <- cbind(cargas, comunalidade, 1 - comunalidade)

kable(tab_cargas, digits = 3, align = "c",
      col.names = c(paste("Componente", 1:m_cp), "Comunalidade", "Variância específica"),
      caption = paste("Cargas dos", m_cp, "primeiros componentes principais"))
```

|          | Componente 1 | Componente 2 | Componente 3 | Componente 4 | Comunalidade | Variância específica |
|:---------|:------------:|:------------:|:------------:|:------------:|:------------:|:--------------------:|
| pregnant |    0,503     |    -0,689    |    -0,239    |    0,192     |    0,822     |        0,178         |
| glucose  |    0,679     |    -0,059    |    0,519     |    -0,222    |    0,783     |        0,217         |
| pressure |    0,527     |    -0,039    |    -0,428    |    -0,300    |    0,552     |        0,448         |
| triceps  |    0,613     |    0,515     |    -0,331    |    0,088     |    0,758     |        0,242         |
| insulin  |    0,584     |    0,084     |    0,637     |    -0,249    |    0,816     |        0,184         |
| mass     |    0,588     |    0,630     |    -0,281    |    -0,032    |    0,822     |        0,178         |
| pedigree |    0,268     |    0,235     |    0,280     |    0,828     |    0,890     |        0,110         |
| age      |    0,658     |    -0,595    |    -0,129    |    0,153     |    0,827     |        0,173         |

Cargas dos 4 primeiros componentes principais

## Normalidade e separação entre as classes

``` r
shapiro <- t(sapply(preditoras, function(v) {
  unlist(lapply(c("neg", "pos"), function(g) {
    teste <- shapiro.test(dados[[v]][dados$diabetes == g])
    c(teste$statistic, teste$p.value)
  }))
}))
colnames(shapiro) <- c("W_neg", "p_neg", "W_pos", "p_pos")

kable(data.frame(fmt(shapiro[, "W_neg"]), fmt_p(shapiro[, "p_neg"]),
                 fmt(shapiro[, "W_pos"]), fmt_p(shapiro[, "p_pos"]),
                 row.names = preditoras),
      col.names = c("W (neg)", "Valor p (neg)", "W (pos)", "Valor p (pos)"),
      align = "c", caption = "Teste de Shapiro-Wilk por variável e classe")
```

|          | W (neg) | Valor p (neg) | W (pos) | Valor p (pos) |
|:---------|:-------:|:-------------:|:-------:|:-------------:|
| pregnant |  0,879  |   \< 0,001    |  0,943  |   \< 0,001    |
| glucose  |  0,975  |   \< 0,001    |  0,974  |   \< 0,001    |
| pressure |  0,990  |     0,002     |  0,985  |     0,012     |
| triceps  |  0,983  |   \< 0,001    |  0,918  |   \< 0,001    |
| insulin  |  0,771  |   \< 0,001    |  0,826  |   \< 0,001    |
| mass     |  0,981  |   \< 0,001    |  0,949  |   \< 0,001    |
| pedigree |  0,829  |   \< 0,001    |  0,857  |   \< 0,001    |
| age      |  0,801  |   \< 0,001    |  0,955  |   \< 0,001    |

Teste de Shapiro-Wilk por variável e classe

``` r
qq <- do.call(rbind, lapply(preditoras, function(v) {
  do.call(rbind, lapply(c("neg", "pos"), function(g) {
    x <- na.omit(dados[[v]][dados$diabetes == g])
    data.frame(variavel = v, diabetes = g, z = (x - mean(x)) / sd(x))
  }))
}))
qq$variavel <- factor(qq$variavel, levels = preditoras)

ggplot(qq, aes(sample = z, colour = diabetes)) +
  geom_abline(intercept = 0, slope = 1, colour = "grey40") +
  stat_qq(size = 0.5, alpha = 0.6) +
  facet_wrap(~ variavel, ncol = 4) +
  scale_colour_manual(values = cores, name = "Classe") +
  labs(x = "Quantis teóricos da normal", y = "Quantis observados (padronizados)") +
  theme_bw() +
  theme(legend.position = "bottom")
```

<img src="codigo_aplicacao_files/figure-gfm/qq-1.png" style="display: block; margin: auto;" />

Gráfico qui-quadrado: distância de Mahalanobis de cada observação à
média da sua classe (casos completos).

``` r
X_neg <- as.matrix(completos[completos$diabetes == "neg", preditoras])
X_pos <- as.matrix(completos[completos$diabetes == "pos", preditoras])

qui <- rbind(
  data.frame(classe = "neg", d2 = sort(mahalanobis(X_neg, colMeans(X_neg), cov(X_neg)))),
  data.frame(classe = "pos", d2 = sort(mahalanobis(X_pos, colMeans(X_pos), cov(X_pos))))
)
qui$quantil <- ave(qui$d2, qui$classe,
                   FUN = function(d) qchisq((seq_along(d) - 0.5) / length(d), df = p))

ggplot(qui, aes(quantil, d2, colour = classe)) +
  geom_abline(intercept = 0, slope = 1, colour = "grey40") +
  geom_point(size = 0.8, alpha = 0.7) +
  facet_wrap(~ classe, scales = "free") +
  scale_colour_manual(values = cores) +
  labs(x = "Quantis da qui-quadrado", y = "Distância de Mahalanobis ao quadrado") +
  theme_bw() +
  theme(legend.position = "none")
```

<img src="codigo_aplicacao_files/figure-gfm/qui-quadrado-1.png" style="display: block; margin: auto;" />

``` r
n1 <- nrow(X_neg)
n2 <- nrow(X_pos)
S1 <- cov(X_neg)
S2 <- cov(X_pos)
S <- ((n1 - 1) * S1 + (n2 - 1) * S2) / (n1 + n2 - 2)
dif <- colMeans(X_pos) - colMeans(X_neg)
D2 <- drop(t(dif) %*% solve(S) %*% dif)
D <- sqrt(D2)

# erro da regra ótima sob normalidade e covariâncias iguais
erro_prioris_iguais <- pnorm(-D / 2)
c0 <- log((1 - prevalencia) / prevalencia)
erro_prioris_amostra <- prevalencia * pnorm((c0 - D2 / 2) / D) +
  (1 - prevalencia) * pnorm((-c0 - D2 / 2) / D)

# teste M de Box
M <- (n1 + n2 - 2) * log(det(S)) - (n1 - 1) * log(det(S1)) - (n2 - 1) * log(det(S2))
u <- (1 / (n1 - 1) + 1 / (n2 - 1) - 1 / (n1 + n2 - 2)) * (2 * p^2 + 3 * p - 1) / (6 * (p + 1))
C_box <- (1 - u) * M
gl_box <- p * (p + 1) / 2

round(c(D2 = D2, erro_prioris_iguais = erro_prioris_iguais,
        erro_prioris_amostra = erro_prioris_amostra), 4)
```

    ##                   D2  erro_prioris_iguais erro_prioris_amostra 
    ##               2,3723               0,2206               0,2029

``` r
c(C = round(C_box, 2), gl = gl_box)
```

    ##      C     gl 
    ## 164,12  36,00

``` r
pchisq(C_box, gl_box, lower.tail = FALSE)   # valor p
```

    ## [1] 2,824631e-18

## Funções da avaliação

``` r
# discretização por quartis do treinamento (o ID3 só aceita variáveis
# categóricas)
calcular_cortes <- function(treino) {
  lapply(treino[setdiff(names(treino), "diabetes")], function(x) {
    unique(quantile(x, c(0.25, 0.50, 0.75), names = FALSE))
  })
}
discretizar <- function(df, cortes) {
  for (v in names(cortes)) {
    limites <- c(-Inf, cortes[[v]], Inf)
    df[[v]] <- cut(df[[v]], limites, labels = paste0("faixa", 1:(length(limites) - 1)))
  }
  df
}

# folds estratificados
criar_folds <- function(y, k) {
  fold <- integer(length(y))
  for (classe in levels(y)) {
    i <- which(y == classe)
    fold[i] <- sample(rep(1:k, length.out = length(i)))
  }
  fold
}

# matriz de confusão: preditas nas linhas, observadas nas colunas
matriz_confusao <- function(obs, prob, limiar = 0.5) {
  table(Predito = factor(ifelse(prob >= limiar, "pos", "neg"), levels = c("pos", "neg")),
        Observado = factor(obs, levels = c("pos", "neg")))
}

calcular_metricas <- function(obs, prob, limiar = 0.5) {
  m <- matriz_confusao(obs, prob, limiar)
  VP <- m["pos", "pos"]; FP <- m["pos", "neg"]
  FN <- m["neg", "pos"]; VN <- m["neg", "neg"]
  sens <- VP / (VP + FN)
  vpp <- VP / (VP + FP)
  c("Acurácia" = (VP + VN) / sum(m), "Sensibilidade" = sens,
    "Especificidade" = VN / (VN + FP), "VPP" = vpp, "VPN" = VN / (VN + FN),
    "F1" = 2 * vpp * sens / (vpp + sens))
}

curva_roc <- function(obs, prob) {
  roc(obs, prob, levels = c("neg", "pos"), direction = "<", quiet = TRUE)
}

# CART: regra de um erro padrão (menor subárvore com erro de validação
# cruzada até o mínimo + 1 erro padrão)
escolher_cp_1ep <- function(tabela_cp) {
  i <- which.min(tabela_cp[, "xerror"])
  limite <- tabela_cp[i, "xerror"] + tabela_cp[i, "xstd"]
  tabela_cp[which(tabela_cp[, "xerror"] <= limite)[1], "CP"]
}
```

Cada classificador tem uma função que ajusta o modelo e outra que
devolve a probabilidade estimada de `pos`.

``` r
algoritmos <- list(
  "ID3" = list(
    ajustar = function(treino) {
      cortes <- calcular_cortes(treino)
      list(modelo = ID3(diabetes ~ ., data = discretizar(treino, cortes)),
           cortes = cortes, prevalencia = mean(treino$diabetes == "pos"))
    },
    predizer = function(obj, teste) {
      probs <- predict(obj$modelo, discretizar(teste, obj$cortes), type = "probability")
      prob <- probs[, "pos"]
      # ramo sem exemplos no treinamento: usa a prevalência do treinamento
      sem_folha <- !is.finite(rowSums(probs)) | rowSums(probs) == 0
      prob[sem_folha] <- obj$prevalencia
      unname(prob)
    }
  ),
  "C4.5" = list(
    ajustar = function(treino) J48(diabetes ~ ., data = treino),
    predizer = function(obj, teste) unname(predict(obj, teste, type = "probability")[, "pos"])
  ),
  "CART" = list(
    ajustar = function(treino) {
      arvore <- rpart(diabetes ~ ., data = treino, method = "class",
                      control = rpart.control(cp = 0, xval = 5))
      prune(arvore, cp = escolher_cp_1ep(arvore$cptable))
    },
    predizer = function(obj, teste) unname(predict(obj, teste, type = "prob")[, "pos"])
  ),
  "Bagging" = list(
    ajustar = function(treino) {
      randomForest(diabetes ~ ., data = treino, ntree = n_arvores, mtry = ncol(treino) - 1)
    },
    predizer = function(obj, teste) unname(predict(obj, teste, type = "prob")[, "pos"])
  ),
  "Random Forest" = list(
    ajustar = function(treino) {
      randomForest(diabetes ~ ., data = treino, ntree = n_arvores,
                   mtry = floor(sqrt(ncol(treino) - 1)))
    },
    predizer = function(obj, teste) unname(predict(obj, teste, type = "prob")[, "pos"])
  ),
  # classificadores de referência
  "LDA" = list(
    ajustar = function(treino) MASS::lda(diabetes ~ ., data = treino),
    predizer = function(obj, teste) unname(predict(obj, teste)$posterior[, "pos"])
  ),
  "Logística" = list(
    ajustar = function(treino) glm(diabetes ~ ., data = treino, family = binomial),
    predizer = function(obj, teste) unname(predict(obj, teste, type = "response"))
  )
)

nomes <- names(algoritmos)
arvores <- c("ID3", "C4.5", "CART", "Bagging", "Random Forest")
```

## Escolha das preditoras

Nos casos completos, cada método baseado em árvores é avaliado nos
mesmos folds com as oito preditoras e sem `insulin` e `triceps`. As duas
são mantidas se, em algum método, a AUC com as oito for
significativamente maior (DeLong, 5%).

``` r
vars_reduzidas <- setdiff(preditoras, mais_ausentes)

comparar_preditoras <- function(base, folds) {
  colunas_6 <- c(vars_reduzidas, "diabetes")
  p8 <- p6 <- matrix(NA, nrow(base), length(arvores), dimnames = list(NULL, arvores))
  for (j in 1:k) {
    treino <- base[folds != j, ]
    teste <- base[folds == j, ]
    for (a in arvores) {
      p8[folds == j, a] <- algoritmos[[a]]$predizer(algoritmos[[a]]$ajustar(treino), teste)
      p6[folds == j, a] <- algoritmos[[a]]$predizer(algoritmos[[a]]$ajustar(treino[colunas_6]),
                                                    teste[colunas_6])
    }
  }
  t(sapply(arvores, function(a) {
    roc8 <- curva_roc(base$diabetes, p8[, a])
    roc6 <- curva_roc(base$diabetes, p6[, a])
    p_valor <- if (isTRUE(all.equal(p8[, a], p6[, a]))) 1 else
      roc.test(roc8, roc6, method = "delong", paired = TRUE)$p.value
    c(auc_8 = as.numeric(auc(roc8)), auc_6 = as.numeric(auc(roc6)), p = p_valor)
  }))
}

base_8 <- completos[c(preditoras, "diabetes")]
set.seed(semente)
fold_8 <- criar_folds(base_8$diabetes, k)
set.seed(semente)
selecao <- comparar_preditoras(base_8, fold_8)

tab_selecao <- round(selecao, 3)
kable(data.frame(fmt(tab_selecao[, "auc_8"]), fmt(tab_selecao[, "auc_6"]),
                 fmt(tab_selecao[, "auc_8"] - tab_selecao[, "auc_6"]),
                 fmt_p(selecao[, "p"]), row.names = arvores),
      col.names = c("AUC (oito preditoras)",
                    paste0("AUC (sem ", mais_ausentes[1], " e ", mais_ausentes[2], ")"),
                    "Diferença", "Valor p (DeLong)"),
      align = "c", caption = paste("AUC com e sem", mais_ausentes[1], "e", mais_ausentes[2]))
```

|               | AUC (oito preditoras) | AUC (sem insulin e triceps) | Diferença | Valor p (DeLong) |
|:--------------|:---------------------:|:---------------------------:|:---------:|:----------------:|
| ID3           |         0,646         |            0,656            |  -0,010   |      0,614       |
| C4.5          |         0,734         |            0,750            |  -0,016   |      0,505       |
| CART          |         0,741         |            0,735            |   0,006   |      0,324       |
| Bagging       |         0,836         |            0,835            |   0,001   |      0,956       |
| Random Forest |         0,845         |            0,847            |  -0,002   |      0,827       |

AUC com e sem insulin e triceps

``` r
ganho <- selecao[, "p"] < 0.05 & selecao[, "auc_8"] > selecao[, "auc_6"]
retirar <- !any(ganho)
vars_modelo <- if (retirar) vars_reduzidas else preditoras
vars_modelo
```

    ## [1] "pregnant" "glucose"  "pressure" "mass"     "pedigree" "age"

``` r
dados_modelo <- dados[complete.cases(dados[vars_modelo]), c(vars_modelo, "diabetes")]
n_mod <- nrow(dados_modelo)
prevalencia_mod <- mean(dados_modelo$diabetes == "pos")
n_mod
```

    ## [1] 724

``` r
round(prevalencia_mod, 3)
```

    ## [1] 0,344

## Validação cruzada

``` r
set.seed(semente)
fold <- criar_folds(dados_modelo$diabetes, k)

prob_cv <- matrix(NA, n_mod, length(nomes), dimnames = list(NULL, nomes))
modelos_cv <- vector("list", k)   # guardados para a importância por permutação
set.seed(semente)
for (i in 1:k) {
  treino <- dados_modelo[fold != i, ]
  teste <- dados_modelo[fold == i, ]
  for (a in nomes) {
    modelos_cv[[i]][[a]] <- algoritmos[[a]]$ajustar(treino)
    prob_cv[fold == i, a] <- algoritmos[[a]]$predizer(modelos_cv[[i]][[a]], teste)
  }
}
```

A escolha das preditoras acima usou todas as observações, inclusive as
dos folds de teste. Para conferir se isso influenciou a decisão, a mesma
regra é aplicada dentro do treinamento de cada fold (validação cruzada
aninhada).

``` r
set.seed(semente)
retirar_fold <- sapply(1:k, function(i) {
  linhas <- rownames(dados_modelo)[fold != i]
  base_i <- dados[linhas, c(preditoras, "diabetes")]
  base_i <- base_i[complete.cases(base_i), ]
  folds_i <- criar_folds(base_i$diabetes, k)
  res <- comparar_preditoras(base_i, folds_i)
  !any(res[, "p"] < 0.05 & res[, "auc_8"] > res[, "auc_6"])
})
retirar_fold   # TRUE: a regra manda retirar insulin e triceps naquele fold
```

    ## [1]  TRUE  TRUE FALSE  TRUE  TRUE

## Desempenho dos classificadores

``` r
nomes_metricas <- c("Acurácia", "Sensibilidade", "Especificidade", "VPP", "VPN", "F1", "AUC")
metricas_fold <- array(NA, c(k, length(nomes), length(nomes_metricas)),
                       dimnames = list(NULL, nomes, nomes_metricas))
for (i in 1:k) {
  obs <- dados_modelo$diabetes[fold == i]
  for (a in nomes) {
    prob <- prob_cv[fold == i, a]
    metricas_fold[i, a, ] <- c(calcular_metricas(obs, prob), auc(curva_roc(obs, prob)))
  }
}
media <- apply(metricas_fold, c(2, 3), mean)
erro_padrao <- apply(metricas_fold, c(2, 3), sd) / sqrt(k)

tab_metricas <- matrix(paste0(fmt(media), " (", fmt(erro_padrao), ")"),
                       nrow(media), dimnames = dimnames(media))
kable(tab_metricas, align = "c",
      caption = "Métricas na validação cruzada: média (erro padrão) entre os folds")
```

|               |   Acurácia    | Sensibilidade | Especificidade |      VPP      |      VPN      |      F1       |      AUC      |
|:--------------|:-------------:|:-------------:|:--------------:|:-------------:|:-------------:|:-------------:|:-------------:|
| ID3           | 0,680 (0,008) | 0,474 (0,018) | 0,787 (0,010)  | 0,539 (0,013) | 0,741 (0,007) | 0,504 (0,014) | 0,675 (0,011) |
| C4.5          | 0,735 (0,012) | 0,630 (0,033) | 0,789 (0,026)  | 0,617 (0,026) | 0,804 (0,011) | 0,620 (0,015) | 0,764 (0,008) |
| CART          | 0,749 (0,012) | 0,466 (0,047) | 0,897 (0,018)  | 0,712 (0,030) | 0,764 (0,014) | 0,555 (0,036) | 0,689 (0,017) |
| Bagging       | 0,774 (0,016) | 0,631 (0,039) | 0,848 (0,007)  | 0,683 (0,022) | 0,815 (0,016) | 0,655 (0,031) | 0,824 (0,015) |
| Random Forest | 0,771 (0,013) | 0,611 (0,028) | 0,855 (0,009)  | 0,687 (0,020) | 0,808 (0,012) | 0,646 (0,024) | 0,834 (0,013) |
| LDA           | 0,775 (0,012) | 0,566 (0,020) | 0,884 (0,008)  | 0,719 (0,021) | 0,796 (0,009) | 0,633 (0,020) | 0,830 (0,013) |
| Logística     | 0,776 (0,012) | 0,562 (0,023) | 0,888 (0,007)  | 0,724 (0,021) | 0,795 (0,010) | 0,633 (0,022) | 0,831 (0,013) |

Métricas na validação cruzada: média (erro padrão) entre os folds

``` r
contagens <- t(sapply(nomes, function(a) {
  m <- matriz_confusao(dados_modelo$diabetes, prob_cv[, a])
  c(VP = m["pos", "pos"], FP = m["pos", "neg"], FN = m["neg", "pos"], VN = m["neg", "neg"])
}))
kable(cbind(contagens, Total = rowSums(contagens)),
      caption = "Matriz de confusão agregada da validação cruzada")
```

|               |  VP |  FP |  FN |  VN | Total |
|:--------------|----:|----:|----:|----:|------:|
| ID3           | 118 | 101 | 131 | 374 |   724 |
| C4.5          | 157 | 100 |  92 | 375 |   724 |
| CART          | 116 |  49 | 133 | 426 |   724 |
| Bagging       | 157 |  72 |  92 | 403 |   724 |
| Random Forest | 152 |  69 |  97 | 406 |   724 |
| LDA           | 141 |  55 | 108 | 420 |   724 |
| Logística     | 140 |  53 | 109 | 422 |   724 |

Matriz de confusão agregada da validação cruzada

Curvas ROC com as predições dos cinco folds juntas e IC de 95% da AUC
(DeLong):

``` r
rocs <- lapply(nomes, function(a) curva_roc(dados_modelo$diabetes, prob_cv[, a]))
names(rocs) <- nomes
ic_auc <- t(sapply(rocs, function(r) as.numeric(ci.auc(r))))
colnames(ic_auc) <- c("inferior", "auc", "superior")
round(ic_auc, 3)
```

    ##               inferior   auc superior
    ## ID3              0,638 0,676    0,714
    ## C4.5             0,730 0,767    0,804
    ## CART             0,659 0,702    0,744
    ## Bagging          0,790 0,821    0,853
    ## Random Forest    0,801 0,831    0,862
    ## LDA              0,802 0,831    0,861
    ## Logística        0,802 0,832    0,862

### Importância por permutação

Em cada fold de teste, os valores de uma preditora são embaralhados e a
importância é a queda da AUC (10 permutações por fold).

``` r
n_perm <- 10
imp_fold <- array(NA, c(k, length(nomes), length(vars_modelo)),
                  dimnames = list(NULL, nomes, vars_modelo))
set.seed(semente)
for (i in 1:k) {
  teste <- dados_modelo[fold == i, ]
  for (a in nomes) {
    for (v in vars_modelo) {
      quedas <- replicate(n_perm, {
        embaralhado <- teste
        embaralhado[[v]] <- sample(embaralhado[[v]])
        prob <- algoritmos[[a]]$predizer(modelos_cv[[i]][[a]], embaralhado)
        metricas_fold[i, a, "AUC"] - auc(curva_roc(embaralhado$diabetes, prob))
      })
      imp_fold[i, a, v] <- mean(quedas)
    }
  }
}
importancia <- apply(imp_fold, c(2, 3), mean)

imp <- data.frame(
  classificador = factor(rep(nomes, times = ncol(importancia)), levels = nomes),
  variavel = factor(rep(colnames(importancia), each = nrow(importancia)),
                    levels = names(sort(colMeans(importancia)))),
  valor = as.vector(importancia)
)
ggplot(imp, aes(valor, variavel)) +
  geom_vline(xintercept = 0, colour = "grey60", linewidth = 0.3) +
  geom_segment(aes(x = 0, xend = valor, yend = variavel), colour = "grey70") +
  geom_point(colour = "#0072B2", size = 2) +
  facet_wrap(~ classificador, ncol = 4) +
  labs(x = "Queda média da AUC", y = NULL) +
  theme_bw() +
  theme(panel.spacing.x = unit(1.5, "lines"))
```

<img src="codigo_aplicacao_files/figure-gfm/importancia-permutacao-1.png" style="display: block; margin: auto;" />

## Modelos ajustados a todas as observações

``` r
set.seed(semente)
finais <- lapply(algoritmos, function(a) a$ajustar(dados_modelo))

acuracia_aparente <- sapply(nomes, function(a) {
  prob <- algoritmos[[a]]$predizer(finais[[a]], dados_modelo)
  mean(ifelse(prob >= 0.5, "pos", "neg") == dados_modelo$diabetes)
})
acuracia_oob <- c(Bagging = 1 - finais$Bagging$err.rate[n_arvores, "OOB"],
                  "Random Forest" = 1 - finais$`Random Forest`$err.rate[n_arvores, "OOB"])

kable(data.frame(fmt(acuracia_aparente), fmt(media[, "Acurácia"]),
                 ifelse(nomes %in% names(acuracia_oob), fmt(acuracia_oob[nomes]), "–"),
                 row.names = nomes),
      col.names = c("Acurácia aparente", "Acurácia na validação cruzada", "Acurácia OOB"),
      align = "c", caption = "Acurácia aparente, por validação cruzada e out-of-bag")
```

|               | Acurácia aparente | Acurácia na validação cruzada | Acurácia OOB |
|:--------------|:-----------------:|:-----------------------------:|:------------:|
| ID3           |       0,963       |             0,680             |      –       |
| C4.5          |       0,787       |             0,735             |      –       |
| CART          |       0,789       |             0,749             |      –       |
| Bagging       |       1,000       |             0,774             |      –       |
| Random Forest |       1,000       |             0,771             |      –       |
| LDA           |       0,772       |             0,775             |      –       |
| Logística     |       0,776       |             0,776             |      –       |

Acurácia aparente, por validação cruzada e out-of-bag

### ID3

``` r
saida_id3 <- capture.output(finais$ID3$modelo)
length(saida_id3)              # a árvore é grande; só o começo
```

    [1] 579

``` r
cat(head(saida_id3, 30), sep = "\n")
```

    Id3


    glucose = faixa1
    |  mass = faixa1: neg
    |  mass = faixa2
    |  |  age = faixa1: neg
    |  |  age = faixa2
    |  |  |  pressure = faixa1
    |  |  |  |  pregnant = faixa1: null
    |  |  |  |  pregnant = faixa2
    |  |  |  |  |  pedigree = faixa1: null
    |  |  |  |  |  pedigree = faixa2: neg
    |  |  |  |  |  pedigree = faixa3: null
    |  |  |  |  |  pedigree = faixa4: neg
    |  |  |  |  pregnant = faixa3: neg
    |  |  |  |  pregnant = faixa4: null
    |  |  |  pressure = faixa2: neg
    |  |  |  pressure = faixa3: neg
    |  |  |  pressure = faixa4: null
    |  |  age = faixa3
    |  |  |  pedigree = faixa1
    |  |  |  |  pressure = faixa1: pos
    |  |  |  |  pressure = faixa2: null
    |  |  |  |  pressure = faixa3: neg
    |  |  |  |  pressure = faixa4: null
    |  |  |  pedigree = faixa2: neg
    |  |  |  pedigree = faixa3: neg
    |  |  |  pedigree = faixa4
    |  |  |  |  pregnant = faixa1: null

### C4.5

``` r
finais$C4.5
```

    J48 pruned tree
    ------------------

    glucose <= 143
    |   mass <= 26.3: neg (131.0/3.0)
    |   mass > 26.3
    |   |   age <= 28: neg (210.0/34.0)
    |   |   age > 28
    |   |   |   glucose <= 99: neg (51.0/8.0)
    |   |   |   glucose > 99
    |   |   |   |   pedigree <= 0.527: neg (107.0/44.0)
    |   |   |   |   pedigree > 0.527: pos (54.0/15.0)
    glucose > 143: pos (171.0/50.0)

    Number of Leaves  :     6

    Size of the tree :  11

Para desenhar a árvore do C4.5 com o `rpart.plot`, no mesmo formato da
do CART, a saída do Weka é convertida em um objeto `rpart`: os nós
seguem a numeração do rpart (filhos do nó k são 2k e 2k + 1) e as
contagens das folhas vêm da saída do Weka (n/erros).

``` r
saida_c45 <- capture.output(print(finais$C4.5))
linhas_c45 <- grep("^(\\|   )*[a-z]+ (<=|>) -?[0-9.]+", saida_c45, value = TRUE)

c45_para_rpart <- function(linhas, modelo_rpart) {
  nos <- list()
  caminho <- 1                        # nó de cada nível no caminho atual
  for (l in linhas) {
    nivel <- (nchar(l) - nchar(sub("^(\\|   )*", "", l))) / 4
    m <- regmatches(l, regexec(paste0("([a-z]+) (<=|>) (-?[0-9.]+)",
                                      "(: (neg|pos) \\(([0-9.]+)(/([0-9.]+))?\\))?\\s*$"),
                               l))[[1]]
    pai <- caminho[nivel + 1]
    filho <- 2 * pai + (m[3] == ">")
    nos[[as.character(pai)]]$var <- m[2]
    nos[[as.character(pai)]]$limiar <- as.numeric(m[4])
    if (m[6] != "") {                 # folha
      total <- as.numeric(m[7])
      erros <- if (m[9] != "") as.numeric(m[9]) else 0
      nos[[as.character(filho)]]$contagem <-
        if (m[6] == "pos") c(erros, total - erros) else c(total - erros, erros)
    } else {
      caminho <- c(caminho[1:(nivel + 1)], filho)
    }
  }
  # contagens dos nós internos = soma dos filhos
  contar <- function(no) {
    if (is.null(nos[[as.character(no)]]$var)) return(nos[[as.character(no)]]$contagem)
    contagem <- contar(2 * no) + contar(2 * no + 1)
    nos[[as.character(no)]]$contagem <<- contagem
    contagem
  }
  contar(1)
  # ordem do rpart: nó, subárvore esquerda, subárvore direita
  ordem <- c()
  visitar <- function(no) {
    ordem <<- c(ordem, no)
    if (!is.null(nos[[as.character(no)]]$var)) {
      visitar(2 * no)
      visitar(2 * no + 1)
    }
  }
  visitar(1)

  chave <- as.character(ordem)
  contagem <- do.call(rbind, lapply(chave, function(no) nos[[no]]$contagem))
  n_no <- rowSums(contagem)
  var <- sapply(chave, function(no) if (is.null(nos[[no]]$var)) "<leaf>" else nos[[no]]$var)
  yval <- max.col(contagem, ties.method = "first")
  frame <- data.frame(var = factor(var, levels = c("<leaf>", vars_modelo)),
                      n = n_no, wt = n_no,
                      dev = n_no - contagem[cbind(seq_along(yval), yval)],
                      yval = yval, complexity = 0, ncompete = 0L, nsurrogate = 0L,
                      row.names = ordem)
  frame$yval2 <- cbind(yval, contagem, contagem / n_no, nodeprob = n_no / n_no[1])
  internos <- var != "<leaf>"
  splits <- cbind(count = n_no[internos], ncat = -1, improve = 1,
                  index = sapply(chave[internos], function(no) nos[[no]]$limiar),
                  adj = 0)
  rownames(splits) <- var[internos]

  arvore <- modelo_rpart
  arvore$frame <- frame
  arvore$splits <- splits
  arvore[c("csplit", "where", "cptable", "variable.importance")] <- NULL
  arvore
}

# o rpart.plot omite o zero antes da vírgula nas proporções
virgula <- function(rotulos) {
  rotulos <- gsub("(^|[^0-9])\\.([0-9])", "\\10.\\2", rotulos)
  gsub(".", ",", rotulos, fixed = TRUE)
}
rotulos_c45 <- function(x, labs, digits, varlen) {
  f <- x$frame
  paste0(attr(x, "ylevels")[f$yval], "\n",
         fmt(f$yval2[, 4], 2), "  ", fmt(f$yval2[, 5], 2), "\n",
         round(100 * f$n / f$n[1]), "%")
}

arvore_c45 <- c45_para_rpart(linhas_c45, finais$CART)
rpart.plot(arvore_c45, type = 2, extra = 104, yes.text = "sim", no.text = "não",
           roundint = FALSE, digits = 3, lt = " ≤ ", ge = " > ",
           node.fun = rotulos_c45,
           split.fun = function(x, labs, digits, varlen, faclen) virgula(labs))
```

<img src="codigo_aplicacao_files/figure-gfm/c45-arvore-1.png" style="display: block; margin: auto;" />

### CART

``` r
set.seed(semente)
cart_cheia <- rpart(diabetes ~ ., data = dados_modelo, method = "class",
                    control = rpart.control(cp = 0, xval = 5))
cp_otimo <- escolher_cp_1ep(cart_cheia$cptable)
cart_final <- prune(cart_cheia, cp = cp_otimo)

kable(cart_cheia$cptable, digits = 4,
      col.names = c("CP", "Divisões", "Erro relativo", "Erro VC", "Erro padrão VC"),
      caption = "Subárvores do CART na poda por custo-complexidade")
```

|     CP | Divisões | Erro relativo | Erro VC | Erro padrão VC |
|-------:|---------:|--------------:|--------:|---------------:|
| 0,2851 |        0 |        1,0000 |  1,0000 |         0,0513 |
| 0,0251 |        1 |        0,7149 |  0,7952 |         0,0482 |
| 0,0181 |        5 |        0,6145 |  0,7108 |         0,0464 |
| 0,0120 |        7 |        0,5783 |  0,7108 |         0,0464 |
| 0,0100 |       11 |        0,5301 |  0,7068 |         0,0464 |
| 0,0080 |       13 |        0,5100 |  0,6867 |         0,0459 |
| 0,0060 |       15 |        0,4940 |  0,6908 |         0,0460 |
| 0,0040 |       19 |        0,4699 |  0,7269 |         0,0468 |
| 0,0027 |       21 |        0,4618 |  0,7229 |         0,0467 |
| 0,0000 |       27 |        0,4458 |  0,7349 |         0,0470 |

Subárvores do CART na poda por custo-complexidade

``` r
cp_otimo
```

    ## [1] 0,01807229

``` r
rpart.plot(cart_final, type = 2, extra = 104, yes.text = "sim", no.text = "não",
           node.fun = function(x, labs, digits, varlen) virgula(labs),
           split.fun = function(x, labs, digits, varlen, faclen) virgula(labs))
```

<img src="codigo_aplicacao_files/figure-gfm/cart-arvore-1.png" style="display: block; margin: auto;" />

### Bagging e Random Forest

``` r
oob <- rbind(
  data.frame(B = 1:n_arvores, metodo = "Bagging (m = p)",
             erro = finais$Bagging$err.rate[, "OOB"]),
  data.frame(B = 1:n_arvores, metodo = "Random Forest (m = raiz de p)",
             erro = finais$`Random Forest`$err.rate[, "OOB"])
)
ggplot(oob, aes(B, erro, colour = metodo, linetype = metodo)) +
  geom_line(linewidth = 0.7) +
  scale_colour_manual(values = c("#0072B2", "#D55E00")) +
  scale_linetype_manual(values = c("solid", "longdash")) +
  labs(x = "Número de árvores (B)", y = "Erro OOB", colour = NULL, linetype = NULL) +
  theme_bw() +
  theme(legend.position = "bottom")
```

<img src="codigo_aplicacao_files/figure-gfm/oob-1.png" style="display: block; margin: auto;" />

Erro OOB para cada número de variáveis candidatas por nó (m):

``` r
erro_por_m <- sapply(seq_along(vars_modelo), function(m) {
  set.seed(semente)
  rf <- randomForest(diabetes ~ ., data = dados_modelo, ntree = n_arvores, mtry = m)
  rf$err.rate[n_arvores, "OOB"]
})
kable(data.frame(m = seq_along(vars_modelo), erro = erro_por_m), digits = 3,
      col.names = c("m (variáveis candidatas por nó)", "Erro OOB"),
      caption = "Erro OOB segundo o número de candidatas por nó")
```

| m (variáveis candidatas por nó) | Erro OOB |
|--------------------------------:|---------:|
|                               1 |    0,225 |
|                               2 |    0,235 |
|                               3 |    0,221 |
|                               4 |    0,228 |
|                               5 |    0,229 |
|                               6 |    0,225 |

Erro OOB segundo o número de candidatas por nó

``` r
set.seed(semente)
rf_imp <- randomForest(diabetes ~ ., data = dados_modelo, ntree = n_arvores,
                       mtry = floor(sqrt(length(vars_modelo))), importance = TRUE)
imp_perm <- importance(rf_imp, type = 1, scale = FALSE)[, 1]
imp_gini <- importance(rf_imp, type = 2)[, 1]

imp_rf <- rbind(data.frame(variavel = names(imp_perm), medida = "Permutação", valor = imp_perm),
                data.frame(variavel = names(imp_gini), medida = "Redução de impureza (Gini)",
                           valor = imp_gini))
imp_rf$variavel <- factor(imp_rf$variavel, levels = names(sort(imp_perm)))

ggplot(imp_rf, aes(valor, variavel)) +
  geom_segment(aes(x = 0, xend = valor, yend = variavel), colour = "grey70") +
  geom_point(colour = "#0072B2", size = 2.5) +
  facet_wrap(~ medida, scales = "free_x") +
  labs(x = "Importância", y = NULL) +
  theme_bw()
```

<img src="codigo_aplicacao_files/figure-gfm/importancia-rf-1.png" style="display: block; margin: auto;" />

### Classificadores de referência

``` r
coef_fisher <- finais$LDA$scaling[vars_modelo, 1]
coef_logistica <- summary(finais$Logística)$coefficients[vars_modelo, ]

kable(data.frame(fmt(coef_fisher, 4), fmt(coef_logistica[, 1], 4),
                 fmt(exp(coef_logistica[, 1])), fmt_p(coef_logistica[, 4]),
                 row.names = vars_modelo),
      col.names = c("Fisher: coeficiente", "Logística: coeficiente",
                    "Razão de chances", "Valor p"),
      align = "c", caption = "Coeficientes dos classificadores de referência")
```

|          | Fisher: coeficiente | Logística: coeficiente | Razão de chances | Valor p  |
|:---------|:-------------------:|:----------------------:|:----------------:|:--------:|
| pregnant |       0,0898        |         0,1179         |      1,125       | \< 0,001 |
| glucose  |       0,0280        |         0,0352         |      1,036       | \< 0,001 |
| pressure |       -0,0054       |        -0,0089         |      0,991       |  0,301   |
| mass     |       0,0624        |         0,0909         |      1,095       | \< 0,001 |
| pedigree |       0,6553        |         0,9605         |      2,613       |  0,002   |
| age      |       0,0119        |         0,0169         |      1,017       |  0,085   |

Coeficientes dos classificadores de referência

``` r
# razões de chances em unidades com mais sentido clínico
unidade <- c(pregnant = 1, glucose = 10, pressure = 10, triceps = 10,
             insulin = 50, mass = 5, pedigree = 0.5, age = 10)
signif_log <- vars_modelo[coef_logistica[, 4] < 0.05]
round(exp(coef_logistica[signif_log, 1] * unidade[signif_log]), 3)
```

    ## pregnant  glucose     mass pedigree 
    ##    1,125    1,422    1,576    1,616

## Probabilidade a priori e custos (regra do ECM)

A probabilidade a priori é o risco médio de diabetes em 5 anos para
mulheres com as idades da base, calculado com as taxas de incidência das
mulheres Pima por faixa etária (Knowler et al., 1978). O limiar de 7% em
5 anos (Mühlenbruch et al., 2020) define a razão entre os custos:
c(FN)/c(FP) = (1 - 0,07)/0,07.

``` r
taxas <- c(9.8, 45.2, 56.4, 63.9, 47.2, 31.9) / 1000   # casos por pessoa-ano
inicio_faixa <- c(15, 25, 35, 45, 55, 65)
risco_5anos <- sapply(dados_modelo$age, function(idade) {
  1 - prod(1 - taxas[findInterval(idade + 0:4, inicio_faixa)])
})
priori_lit <- mean(risco_5anos)
limiar_lit <- 0.07
razao_custos <- (1 - limiar_lit) / limiar_lit

# corrige a probabilidade estimada (que traz a prevalência da amostra) para
# outra probabilidade a priori
ajustar_priori <- function(prob, priori, priori_amostra = prevalencia_mod) {
  prob <- pmin(pmax(prob, 1e-6), 1 - 1e-6)
  chance <- prob / (1 - prob) * (priori / (1 - priori)) /
    (priori_amostra / (1 - priori_amostra))
  chance / (1 + chance)
}

# limiar equivalente na escala das probabilidades estimadas
fator <- (priori_lit / (1 - priori_lit)) / (prevalencia_mod / (1 - prevalencia_mod))
chance_limiar <- limiar_lit / (1 - limiar_lit) / fator
limiar_estimado <- chance_limiar / (1 + chance_limiar)

# ECM das regras triviais (todas neg ou todas pos), com c(FP) = 1
ecm_tudo_neg <- razao_custos * priori_lit
ecm_tudo_pos <- 1 - priori_lit
round(c(priori = priori_lit, limiar = limiar_estimado,
        ecm_tudo_neg = ecm_tudo_neg, ecm_tudo_pos = ecm_tudo_pos), 3)
```

    ##       priori       limiar ecm_tudo_neg ecm_tudo_pos 
    ##        0,201        0,136        2,665        0,799

``` r
dividir <- function(a, b) ifelse(b > 0, a / b, NA)
nomes_metricas2 <- c("Sensibilidade", "Especificidade", "VPP", "VPN", "ECM")
metricas_fold2 <- array(NA, c(k, length(nomes), 5),
                        dimnames = list(NULL, nomes, nomes_metricas2))
for (i in 1:k) {
  obs <- dados_modelo$diabetes[fold == i]
  for (a in nomes) {
    prob <- ajustar_priori(prob_cv[fold == i, a], priori_lit)
    m <- calcular_metricas(obs, prob, limiar = limiar_lit)
    s <- m[["Sensibilidade"]]
    e <- m[["Especificidade"]]
    # VPP, VPN e ECM com a priori da literatura
    metricas_fold2[i, a, ] <- c(
      s, e,
      dividir(s * priori_lit, s * priori_lit + (1 - e) * (1 - priori_lit)),
      dividir(e * (1 - priori_lit), e * (1 - priori_lit) + (1 - s) * priori_lit),
      razao_custos * (1 - s) * priori_lit + (1 - e) * (1 - priori_lit))
  }
}
media2 <- apply(metricas_fold2, c(2, 3), mean, na.rm = TRUE)
erro_padrao2 <- apply(metricas_fold2, c(2, 3), sd, na.rm = TRUE) / sqrt(k)

tab_metricas2 <- matrix(ifelse(is.na(media2), "–",
                               paste0(fmt(media2), " (", fmt(erro_padrao2), ")")),
                        nrow(media2), dimnames = dimnames(media2))
kable(tab_metricas2, align = "c",
      caption = paste("Métricas com o limiar", fmt(limiar_estimado),
                      "(média e erro padrão entre os folds)"))
```

|               | Sensibilidade | Especificidade |      VPP      |      VPN      |      ECM      |
|:--------------|:-------------:|:--------------:|:-------------:|:-------------:|:-------------:|
| ID3           | 0,658 (0,043) | 0,682 (0,015)  | 0,341 (0,009) | 0,890 (0,011) | 1,165 (0,104) |
| C4.5          | 0,843 (0,031) | 0,575 (0,050)  | 0,340 (0,022) | 0,937 (0,010) | 0,757 (0,062) |
| CART          | 1,000 (0,000) | 0,000 (0,000)  | 0,201 (0,000) |       –       | 0,799 (0,000) |
| Bagging       | 0,920 (0,024) | 0,480 (0,027)  | 0,309 (0,013) | 0,960 (0,012) | 0,630 (0,065) |
| Random Forest | 0,944 (0,015) | 0,442 (0,022)  | 0,299 (0,009) | 0,969 (0,008) | 0,596 (0,043) |
| LDA           | 0,936 (0,013) | 0,493 (0,030)  | 0,319 (0,015) | 0,967 (0,007) | 0,576 (0,054) |
| Logística     | 0,952 (0,014) | 0,436 (0,035)  | 0,300 (0,017) | 0,971 (0,008) | 0,579 (0,060) |

Métricas com o limiar 0,136 (média e erro padrão entre os folds)

### Curvas ROC

Os pontos marcam a posição de cada classificador com o limiar 0,5 e com
o limiar do ECM.

``` r
cores_alg <- c("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#000000", "#666666")
tipos <- c("solid", "longdash", "dotdash", "dashed", "twodash", "dotted", "solid")
rotulos <- paste0(nomes, " (AUC = ", fmt(ic_auc[, "auc"]), ")")

curvas <- do.call(rbind, lapply(nomes, function(a) {
  data.frame(alg = a, fpr = 1 - rocs[[a]]$specificities, tpr = rocs[[a]]$sensitivities)
}))
curvas$alg <- factor(curvas$alg, levels = nomes, labels = rotulos)
curvas <- curvas[order(curvas$alg, curvas$fpr, curvas$tpr), ]

limiares <- c(0.5, limiar_estimado)
nomes_limiar <- paste("Limiar", c(fmt(0.5, 1), fmt(limiar_estimado)))
eh_pos <- dados_modelo$diabetes == "pos"
pontos_roc <- do.call(rbind, lapply(nomes, function(a) {
  data.frame(alg = a, limiar = nomes_limiar,
             fpr = sapply(limiares, function(l) mean(prob_cv[!eh_pos, a] >= l)),
             tpr = sapply(limiares, function(l) mean(prob_cv[eh_pos, a] >= l)))
}))
pontos_roc$alg <- factor(pontos_roc$alg, levels = nomes, labels = rotulos)
pontos_roc$limiar <- factor(pontos_roc$limiar, levels = nomes_limiar)

ggplot(curvas, aes(fpr, tpr, colour = alg, linetype = alg)) +
  geom_abline(intercept = 0, slope = 1, colour = "grey35", linetype = "dashed",
              linewidth = 0.7) +
  geom_path(linewidth = 0.8) +
  geom_point(data = pontos_roc, aes(fpr, tpr, colour = alg, shape = limiar),
             inherit.aes = FALSE, size = 3, stroke = 1.2,
             show.legend = c(colour = FALSE, shape = TRUE)) +
  scale_colour_manual(values = cores_alg, name = "Classificador") +
  scale_linetype_manual(values = tipos, name = "Classificador") +
  scale_shape_manual(values = c(1, 4), name = "Ponto da curva") +
  labs(x = "1 - especificidade", y = "Sensibilidade") +
  coord_equal() +
  theme_bw() +
  guides(colour = guide_legend(order = 1), linetype = guide_legend(order = 1),
         shape = guide_legend(order = 2))
```

<img src="codigo_aplicacao_files/figure-gfm/roc-1.png" style="display: block; margin: auto;" />

``` r
comp <- data.frame(
  classificador = factor(rep(nomes, 6), levels = rev(nomes)),
  metrica = factor(rep(c("AUC", "Sensibilidade", "Especificidade"), each = 2 * length(nomes)),
                   levels = c("AUC", "Sensibilidade", "Especificidade")),
  limiar = factor(rep(rep(nomes_limiar, each = length(nomes)), 3), levels = nomes_limiar),
  valor = c(media[, "AUC"], media[, "AUC"],   # a AUC não depende do limiar
            media[, "Sensibilidade"], media2[, "Sensibilidade"],
            media[, "Especificidade"], media2[, "Especificidade"])
)
ggplot(comp, aes(valor, classificador, shape = limiar, colour = limiar)) +
  geom_point(size = 2.5, stroke = 0.9) +
  facet_wrap(~ metrica, nrow = 1) +
  scale_shape_manual(values = c(1, 4), name = NULL) +
  scale_colour_manual(values = c("#0072B2", "#D55E00"), name = NULL) +
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
  labs(x = NULL, y = NULL) +
  theme_bw() +
  theme(legend.position = "top",
        panel.grid.major.y = element_line(colour = "grey85", linetype = "dotted"),
        panel.grid.minor.x = element_blank(),
        panel.spacing.x = unit(1.5, "lines"))
```

<img src="codigo_aplicacao_files/figure-gfm/limiares-1.png" style="display: block; margin: auto;" />

## Tempo de execução

Cada classificador é ajustado à base inteira e usado para predizer essa
mesma base; cada expressão roda 100 vezes (padrão do `microbenchmark`).

``` r
expr_ajuste <- lapply(nomes, function(a) bquote(algoritmos[[.(a)]]$ajustar(dados_modelo)))
expr_predicao <- lapply(nomes, function(a) {
  bquote(algoritmos[[.(a)]]$predizer(finais[[.(a)]], dados_modelo))
})
names(expr_ajuste) <- names(expr_predicao) <- nomes

set.seed(semente)
mb_ajuste <- microbenchmark(list = expr_ajuste)
mb_predicao <- microbenchmark(list = expr_predicao)

# quartis em milissegundos (o pacote mede em nanossegundos)
quartis <- function(mb) {
  t(sapply(nomes, function(a) quantile(mb$time[mb$expr == a] / 1e6, c(0.25, 0.5, 0.75))))
}
q_ajuste <- quartis(mb_ajuste)
q_predicao <- quartis(mb_predicao)
total <- q_ajuste[, 2] + q_predicao[, 2]

kable(data.frame(fmt(q_ajuste[, 2], 1), paste(fmt(q_ajuste[, 1], 1), "a", fmt(q_ajuste[, 3], 1)),
                 fmt(q_predicao[, 2], 1),
                 paste(fmt(q_predicao[, 1], 1), "a", fmt(q_predicao[, 3], 1)),
                 fmt(total / min(total), 1), row.names = nomes),
      col.names = c("Ajuste: mediana (ms)", "Ajuste: 1º a 3º quartil",
                    "Predição: mediana (ms)", "Predição: 1º a 3º quartil",
                    "Relativo ao mais rápido"),
      align = "c", caption = "Tempo de execução dos classificadores")
```

|               | Ajuste: mediana (ms) | Ajuste: 1º a 3º quartil | Predição: mediana (ms) | Predição: 1º a 3º quartil | Relativo ao mais rápido |
|:--------------|:--------------------:|:-----------------------:|:----------------------:|:-------------------------:|:-----------------------:|
| ID3           |         86,3         |      81,7 a 101,0       |          16,9          |        16,4 a 17,7        |          15,7           |
| C4.5          |         25,3         |       24,5 a 26,3       |          5,8           |         5,5 a 6,5         |           4,7           |
| CART          |         11,8         |       11,2 a 12,1       |          1,5           |         1,4 a 1,7         |           2,0           |
| Bagging       |        350,7         |      345,5 a 456,0      |          33,1          |        32,3 a 33,6        |          58,5           |
| Random Forest |        301,4         |      298,0 a 310,0      |          38,2          |        37,2 a 39,3        |          51,8           |
| LDA           |         3,6          |        3,3 a 4,0        |          3,0           |         2,8 a 3,4         |           1,0           |
| Logística     |         5,5          |        5,1 a 6,2        |          1,2           |         1,1 a 1,3         |           1,0           |

Tempo de execução dos classificadores

## Sessão

``` r
sessionInfo()
```

    ## R version 4.5.0 (2025-04-11 ucrt)
    ## Platform: x86_64-w64-mingw32/x64
    ## Running under: Windows 10 x64 (build 19045)
    ## 
    ## Matrix products: default
    ##   LAPACK version 3.12.1
    ## 
    ## locale:
    ## [1] LC_COLLATE=Portuguese_Brazil.utf8  LC_CTYPE=Portuguese_Brazil.utf8   
    ## [3] LC_MONETARY=Portuguese_Brazil.utf8 LC_NUMERIC=C                      
    ## [5] LC_TIME=Portuguese_Brazil.utf8    
    ## 
    ## time zone: America/Sao_Paulo
    ## tzcode source: internal
    ## 
    ## attached base packages:
    ## [1] stats     graphics  grDevices utils     datasets  methods   base     
    ## 
    ## other attached packages:
    ## [1] microbenchmark_1.5.0 knitr_1.50           ggplot2_3.5.2       
    ## [4] pROC_1.18.5          randomForest_4.7-1.2 RWeka_0.4-46        
    ## [7] rpart.plot_3.1.2     rpart_4.1.24         mlbench_2.1-6       
    ## 
    ## loaded via a namespace (and not attached):
    ##  [1] gtable_0.3.6       dplyr_1.1.4        compiler_4.5.0     tidyselect_1.2.1  
    ##  [5] Rcpp_1.0.14        scales_1.4.0       yaml_2.3.10        fastmap_1.2.0     
    ##  [9] R6_2.6.1           plyr_1.8.9         labeling_0.4.3     generics_0.1.3    
    ## [13] MASS_7.3-65        tibble_3.2.1       pillar_1.10.2      RColorBrewer_1.1-3
    ## [17] rlang_1.1.6        xfun_0.52          RWekajars_3.9.3-2  cli_3.6.4         
    ## [21] withr_3.0.2        magrittr_2.0.3     digest_0.6.37      grid_4.5.0        
    ## [25] rJava_1.0-11       lifecycle_1.0.4    vctrs_0.6.5        evaluate_1.0.3    
    ## [29] glue_1.8.0         farver_2.1.2       rmarkdown_2.29     tools_4.5.0       
    ## [33] pkgconfig_2.0.3    htmltools_0.5.8.1
