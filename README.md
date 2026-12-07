# Reconhecimento de símbolos de interface com redes MLP no Weka

Trabalho final da disciplina de **Inteligência Artificial** do curso de Ciência da Computação da **URI Santo Ângelo**. Treinamos uma rede neural **Multilayer Perceptron (MLP)** no Weka para reconhecer 12 símbolos de interface gráfica desenhados em matrizes de 12×12 pixels, inclusive quando aparecem deslocados ou com ruído.

![Os 12 símbolos do dataset na versão original](docs/simbolos.png)

## Resultado em resumo

| | |
| --- | --- |
| **Melhor configuração** | B: 1 camada oculta com 20 neurônios, learning rate 0,3, momentum 0,2, 500 épocas |
| **Acerto em dados novos** | **87,8%** (158 de 180) na validação cruzada com 10 folds, kappa 0,8667 |
| **Referência (ZeroR)** | 8,3%, o mesmo que sortear um símbolo |
| **O que mais pesou** | A topologia: passar de 10 para 20 neurônios rendeu +7 acertos; learning rate, momentum e épocas mudaram de 1 a 5 acertos |
| **Onde a rede erra** | Nas setas e no "mais", que dividem a mesma haste vertical, e em deslocamentos que o treino não tinha |

## O dataset

- **12 classes:** play, pause, stop, record, seta_cima, seta_baixo, mais, menos, fechar, confirmar, menu e alto_falante.
- **15 instâncias por símbolo, 180 no total:** o desenho original, 8 deslocamentos de 1 pixel (inclusive diagonais), 3 versões com ruído de 1 a 3 pixels e 3 que combinam os dois.
- **144 atributos numéricos**, um por pixel, lidos linha a linha: `1` para pixel aceso e `-1` para fundo. A última coluna é a classe.
- **Por que 12×12:** os desenhos têm cerca de 8×8, e a borda extra permite deslocar qualquer símbolo 1 pixel em qualquer direção sem cortar o traço.
- Cada linha do ARFF vem com um comentário registrando a variação (`% play_13 dx=0 dy=-1 ruido=1`), o que permitiu relacionar cada erro da rede ao tipo de variação.

Arquivo: [`dados/simbolos_ui_12x12_180.arff`](dados/simbolos_ui_12x12_180.arff)

## Os experimentos

Partimos da configuração A e mudamos **um parâmetro por vez**, para atribuir cada diferença ao parâmetro alterado. Cada configuração foi avaliada por três métodos: no próprio conjunto de treino, por validação cruzada com 10 folds e por percentage split de 66%.

| Config. | Camadas ocultas | Learning rate | Momentum | Épocas | Treino | Cross-val. 10 | Split 66% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 10 | 0,3 | 0,2 | 500 | 100% | 83,9% | 82,0% |
| **B** | **20** | **0,3** | **0,2** | **500** | **97,8%** | **87,8%** | **85,2%** |
| C | 20 e 10 | 0,3 | 0,2 | 500 | 100% | 86,7% | 75,4% |
| D | 10 | 0,1 | 0,2 | 500 | 100% | 82,8% | 88,5% |
| E | 10 | 0,5 | 0,2 | 500 | 100% | 81,7% | 83,6% |
| F | 10 | 0,3 | 0,5 | 500 | 100% | 82,2% | 77,0% |
| G | 10 | 0,3 | 0,2 | 100 | 100% | 83,3% | 82,0% |
| H | 10 | 0,3 | 0,2 | 1000 | 100% | 83,3% | 82,0% |
| I | 20 | 0,1 | 0,2 | 500 | 100% | 85,0% | 85,2% |
| J | 20 | 0,3 | 0,2 | 1000 | 97,8% | 87,2% | 85,2% |

## O que aprendemos

- **A validação cruzada é a referência.** O conjunto de treino é otimista (8 das 10 redes acertam 100%) e o percentage split depende de um único sorteio de 61 instâncias: por ele, a melhor seria a D, que é só a oitava na validação cruzada.
- **Os erros vêm da posição, não do ruído.** Na configuração J, os 23 erros caíram em instâncias deslocadas, e nenhum em instâncias originais ou só com ruído. A MLP não tem invariância à translação: o mesmo desenho deslocado 1 pixel ativa outras entradas da rede.
- **Sem underfitting, e mais épocas não pioraram o teste.** Com 100, 500 e 1000 épocas, a validação cruzada deu 150, 151 e 150 acertos.
- **Próximos passos:** mais instâncias por símbolo, deslocamentos maiores, várias sementes com teste de McNemar e redes convolucionais, que lidam melhor com deslocamentos.

## Arquivos

| Arquivo | Conteúdo |
| --- | --- |
| [`dados/simbolos_ui_12x12_180.arff`](dados/simbolos_ui_12x12_180.arff) | Dataset com as 180 instâncias |
| [`resultados/configuracao-J-percentage-split-66.txt`](resultados/configuracao-J-percentage-split-66.txt) | Log do Weka da configuração J no percentage split: pesos da rede, métricas por classe e matriz de confusão |
| [`docs/relatorio-mlp-weka.pdf`](docs/relatorio-mlp-weka.pdf) | Relatório acadêmico completo no modelo de artigos da SBC, com fundamentação, metodologia e análise dos resultados |
| [`docs/relatorio-sbc/`](docs/relatorio-sbc/) | Fonte do relatório (HTML e figuras), para editar e gerar o PDF de novo |
| [`docs/slides-mlp-weka.pdf`](docs/slides-mlp-weka.pdf) | Slides da apresentação |

## Como reproduzir no Weka

1. Abra o Weka e entre no **Explorer**.
2. Na aba **Preprocess**, clique em **Open file** e escolha `dados/simbolos_ui_12x12_180.arff` (180 instâncias, 145 atributos).
3. Na aba **Classify**, clique em **Choose** e selecione `functions > MultilayerPerceptron`.
4. Clique no nome do classificador e ajuste `hiddenLayers`, `learningRate`, `momentum` e `trainingTime`. Para a configuração B: `20`, `0.3`, `0.2` e `500`.
5. Em **Test options**, escolha **Cross-validation** com 10 folds e clique em **Start**.

A linha `Scheme` da configuração B fica assim:

```
weka.classifiers.functions.MultilayerPerceptron -L 0.3 -M 0.2 -N 500 -V 0 -S 0 -E 20 -H 20
```

## Equipe

Samuel Colpo, Leonardo Almeida, Igor Bless, Marlon Rodrigues e Deivid Nunes.

Disciplina de Inteligência Artificial, Prof. Denilson Rodrigues da Silva · URI Santo Ângelo · 2026.
