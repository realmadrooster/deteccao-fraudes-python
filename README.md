# Detecção de Fraudes em Transações Financeiras com Python

> Projeto prático da DIO: Detecção de Anomalias em Transações em Python  
> Documento de apoio à entrega, execução, interpretação e reprodução do notebook.

## 1. Visão geral

Este projeto investiga a identificação de transações potencialmente fraudulentas de cartão de crédito usando **aprendizado de máquina supervisionado**. O desafio central é o **desbalanceamento extremo**: a classe de fraude representa aproximadamente **0,17%** das transações, enquanto cerca de **99,83%** são normais. Um classificador que sempre responde “normal” pode ter acurácia muito alta e, ainda assim, não detectar nenhuma fraude.

**Objetivos da entrega:**

1. Carregar e explorar os dados com Pandas.
2. Entender o desbalanceamento das classes.
3. Criar e transformar atributos úteis para os modelos.
4. Separar treino, validação e teste, sem vazamento de informação.
5. Treinar e comparar Regressão Logística, Random Forest e XGBoost.
6. Analisar Precision, Recall, F1-score, ROC-AUC, curva ROC e curva Precision-Recall.
7. Experimentar undersampling, SMOTE, pipelines, limiares de decisão e busca de hiperparâmetros.
8. Interpretar importância de variáveis e, opcionalmente, SHAP.
9. Documentar resultados, limitações e próximos passos.

## 2. Fonte e descrição dos dados

- **Arquivo CSV:** https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
- **Formato:** CSV, carregado com `pd.read_csv(url)`.
- **Alvo:** `Class` (`0`: transação normal; `1`: fraude).
- **`Time`:** tempo associado ao registro da transação.
- **`Amount`:** valor monetário da transação.
- **`V1` a `V28`:** atributos transformados por PCA, que preservam a privacidade das características originais.

A base é frequentemente utilizada para demonstrações de classificação desbalanceada. O notebook deve mostrar `df.head()`, `df.shape` e `df["Class"].value_counts(normalize=True)` para registrar o conteúdo e a distribuição efetivamente carregados.

**Cuidado:** a URL exige acesso à internet durante a execução. Se houver falha no download, verifique a conectividade e a disponibilidade do arquivo antes de prosseguir.

## 3. Ambiente e execução

O notebook consolidado foi preparado para **Google Colab** ou **Jupyter no VS Code**. Instale as dependências no ambiente ativo:

```python
%pip install pandas numpy matplotlib scikit-learn imbalanced-learn xgboost shap
```

No Colab, abra o arquivo `.ipynb`, conecte um ambiente de execução e use **Ambiente de execução > Executar tudo**. No VS Code, selecione o interpretador Python correto e execute as células na ordem.

**Ordem recomendada:** exploração → divisão → preparação → treinamento → validação → seleção de limiar → avaliação final → experimentos opcionais → explicabilidade → conclusão.

A busca com GridSearchCV e o SHAP podem consumir mais tempo e, no notebook consolidado, são controlados por flags opcionais. Ative-os apenas quando necessário.

## 4. Exploração e análise do desbalanceamento

O código `df["Class"].value_counts(normalize=True)` calcula a proporção de cada classe. Isso permite verificar a raridade da fraude. Também é útil verificar valores ausentes, tipos de dados e estatísticas descritivas:

```python
print(df.info())
print(df.isna().sum().sort_values(ascending=False).head())
print(df.groupby("Class")["Amount"].describe())
```

**Interpretação:** a acurácia sozinha é insuficiente. O foco deve estar no desempenho da classe `1`, sobretudo no Recall, sem ignorar falsos positivos.

## 5. Engenharia de atributos

### Transformação logarítmica

`Amount_log = np.log1p(Amount)` aplica `ln(1 + Amount)`, comprimindo valores altos e mantendo zero em zero. A transformação é apropriada para valores não negativos; o notebook protege a operação com `clip(lower=0)`.

### Padronização

O `StandardScaler` utiliza `z = (x - média) / desvio_padrão` para centralizar e reescalar variáveis numéricas. A preparação do notebook padroniza `Time`, `Amount` e `Amount_log` e preserva as demais variáveis.

**Prevenção de vazamento:** a média e o desvio padrão são aprendidos apenas no treino, dentro de um pipeline. Nunca ajuste o scaler usando todo o dataset antes da divisão.

## 6. Separação dos dados

O notebook utiliza divisão **estratificada** para preservar aproximadamente a proporção de fraudes:

- **60% treino:** ajuste dos modelos e parâmetros de pré-processamento;
- **20% validação:** comparação de modelos e escolha do limiar;
- **20% teste:** avaliação final, somente após as escolhas.

O parâmetro `random_state=42` facilita a reprodução. A divisão aleatória é adequada como exercício introdutório, mas um cenário de produção pode exigir **validação temporal**, evitando treinar com dados posteriores aos avaliados.

## 7. Modelos treinados

### 7.1 Regressão Logística

Modelo linear probabilístico usado como referência. A opção `class_weight="balanced"` atribui pesos inversamente relacionados à frequência das classes. A preparação com StandardScaler ajuda na estabilidade da otimização.

### 7.2 Random Forest

Conjunto de árvores de decisão. No exemplo, são usados `n_estimators=100`, `max_depth=10` e `class_weight="balanced"`. A abordagem consegue representar relações não lineares e interações entre variáveis.

### 7.3 XGBoost

Algoritmo de boosting baseado em árvores. No notebook, `scale_pos_weight` é calculado pela razão entre exemplos normais e fraudulentos **no treino**, em vez de ser escolhido arbitrariamente. O modelo também define `eval_metric="logloss"`.

**Importante:** o melhor algoritmo não é definido pelo nome ou complexidade. Ele deve ser escolhido com base nas métricas de validação e nas necessidades de negócio.

## 8. Métricas de avaliação

Para a classe de fraude (`1`):

- **TP (verdadeiro positivo):** fraude corretamente sinalizada.
- **FP (falso positivo):** transação legítima sinalizada como fraude.
- **FN (falso negativo):** fraude não detectada.
- **TN (verdadeiro negativo):** transação legítima corretamente classificada.

| Métrica | Fórmula / interpretação |
|---|---|
| Precision | `TP / (TP + FP)`: entre os alertas, quantos eram fraudes reais? |
| Recall | `TP / (TP + FN)`: entre as fraudes reais, quantas foram encontradas? |
| F1-score | `2 × Precision × Recall / (Precision + Recall)`: equilíbrio entre as duas métricas. |
| ROC-AUC | Mede a capacidade de ordenação das classes ao variar o limiar. |
| PR-AUC / Average Precision | Resume a relação entre precisão e recall; especialmente informativa em classes raras. |

A curva ROC relaciona taxa de verdadeiros positivos e falsos positivos. A curva Precision-Recall destaca o desempenho sobre a classe rara. **Acurácia elevada não prova eficácia antifraude.**

## 9. Seleção do modelo e ajuste do threshold

O notebook compara os modelos na validação e escolhe o de maior **PR-AUC** (com Recall como desempate). Depois, procura um limiar de classificação que maximize Recall mantendo **Precision mínima de 20%**, um valor didático ajustável.

Reduzir o limiar em relação ao padrão de `0,5` pode aumentar a detecção de fraudes, mas também elevar o número de falsos alertas. O limiar deve ser decidido **sem consultar o teste**. Em produção, sua escolha dependeria do custo financeiro de cada FP e FN, da capacidade de revisão e da experiência do cliente.

## 10. Técnicas de balanceamento

### Undersampling

Reduz a classe majoritária (normais), o que pode acelerar o treinamento, mas descarta exemplos potencialmente úteis.

### SMOTE

Cria exemplos sintéticos da classe minoritária por interpolação entre amostras próximas. Pode melhorar o aprendizado, mas não garante ganho e exige avaliação cuidadosa.

**Regra essencial:** aplicar o balanceamento **somente ao treino**, depois de dividir os dados. Para experimentos com `imblearn.pipeline.Pipeline`, as etapas de transformação e amostragem precisam estar corretamente encadeadas. Não reamostre validação ou teste.

O notebook inclui uma comparação ilustrativa dessas técnicas com Regressão Logística; os resultados não substituem a seleção principal do modelo.

## 11. GridSearchCV e hiperparâmetros

A busca testa combinações de `max_depth` e `n_estimators` do XGBoost com validação cruzada estratificada de 3 partições e `scoring="recall"`. A execução é opcional porque pode ser demorada.

O melhor conjunto encontrado é o melhor **entre os valores testados**, não necessariamente o ótimo global. Para uma comparação rigorosa, avalie o modelo ajustado na validação e preserve o teste para a avaliação final.

## 12. Importância das variáveis e explicabilidade SHAP

### Importância interna do XGBoost

`feature_importances_` mostra a relevância atribuída pelo modelo a cada variável, conforme seu critério interno. A ordenação dos nomes deve corresponder exatamente à ordem das colunas **após o pré-processamento**: primeiro `Time`, `Amount` e `Amount_log`, depois as demais colunas preservadas pelo transformador.

### SHAP

O SHAP estima contribuições das variáveis para as previsões. No notebook, a análise é opcional e usa até 100 amostras de validação para reduzir o custo computacional. Para ativá-la, defina `executar_shap = True` e execute a célula.

**Interpretação:** importância ou contribuição SHAP não demonstra causalidade, e os valores podem variar conforme o modelo, as amostras e a representação das variáveis.

## 13. Resultados: preencher após executar

**Não foram fornecidos resultados finais executados do notebook consolidado.** Por isso, a tabela abaixo deve ser completada com a saída real da validação e do teste, sem inventar números.

### Comparação na validação

| Modelo | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Regressão Logística | A preencher | A preencher | A preencher | A preencher | A preencher |
| Random Forest | A preencher | A preencher | A preencher | A preencher | A preencher |
| XGBoost | A preencher | A preencher | A preencher | A preencher | A preencher |

### Avaliação final no teste

- **Modelo escolhido:** a preencher (`nome_melhor`).
- **Limiar selecionado:** a preencher (`threshold`).
- **Precision da fraude:** a preencher.
- **Recall da fraude:** a preencher.
- **F1-score da fraude:** a preencher.
- **ROC-AUC:** a preencher.
- **PR-AUC:** a preencher.
- **TP / FP / FN / TN:** a preencher a partir da matriz de confusão.

Use a célula da **Atividade 12** para imprimir automaticamente as métricas e a interpretação. Não copie resultados de capturas de tela de execuções anteriores como se fossem a avaliação final do notebook atual.

## 14. Conclusão interpretativa

O projeto demonstra que detectar fraudes requer métricas apropriadas para classes extremamente desbalanceadas. A Regressão Logística fornece uma referência simples; Random Forest e XGBoost permitem explorar relações mais complexas. A escolha do modelo e do limiar deve considerar o Recall das fraudes, a precisão dos alertas e os custos de erros.

A conclusão quantitativa definitiva só pode ser escrita depois da execução das células e da inspeção da matriz de confusão. Um Recall alto é desejável, mas não deve ser obtido à custa de um volume inviável de falsos positivos.

## 15. Limitações

1. **Raridade da classe positiva:** poucas fraudes dificultam o aprendizado e tornam métricas sensíveis a pequenas mudanças.
2. **Falsos negativos:** fraudes não identificadas podem causar perdas financeiras.
3. **Falsos positivos:** bloqueios indevidos geram atrito e custo operacional.
4. **Mudança de distribuição (drift):** padrões de fraude podem mudar ao longo do tempo.
5. **Dados anonimizados:** as variáveis PCA limitam a interpretação de negócio.
6. **Validação aleatória:** pode não representar integralmente o comportamento futuro.
7. **Explicabilidade:** importâncias e SHAP descrevem o comportamento do modelo, não causas reais.

## 16. Ideias para evoluir

- Comparar undersampling e SMOTE usando as mesmas partições e métricas.
- Incluir Random Forest em um pipeline com ajuste de limiar.
- Ampliar a busca de hiperparâmetros e avaliar variabilidade entre folds.
- Criar atributos de comportamento ao longo do tempo e sequências de transações, se houver dados adequados.
- Testar outros modelos e comparar principalmente Recall, Precision e PR-AUC.
- Monitorar drift, calibração de probabilidades e desempenho após implantação.
- Definir um custo estimado para cada tipo de erro e selecionar limiar conforme a operação.

## 17. Checklist de entrega

- [ ] Notebook `.ipynb` executa do início ao fim sem erros.
- [ ] Fonte dos dados e descrição das colunas documentadas.
- [ ] Distribuição das classes apresentada.
- [ ] Separação estratificada e prevenção de vazamento explicadas.
- [ ] Modelos comparados em métricas adequadas.
- [ ] Curvas ROC e Precision-Recall exibidas.
- [ ] Matriz de confusão e métricas finais registradas.
- [ ] Técnicas de balanceamento discutidas ou testadas.
- [ ] Ajuste de limiar e GridSearchCV documentados.
- [ ] Importância das variáveis e SHAP explicados.
- [ ] Conclusão preenchida com **valores reais** da execução.
- [ ] Limitações e próximos passos descritos.
- [ ] Arquivos `.ipynb` e `README.md` salvos para entrega.

## 18. Referências e materiais

- [Base CSV utilizada no desafio](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)
- [Documentação do scikit-learn](https://scikit-learn.org/stable/)
- [Documentação do imbalanced-learn](https://imbalanced-learn.org/stable/)
- [Documentação do XGBoost](https://xgboost.readthedocs.io/)
- [Documentação do SHAP](https://shap.readthedocs.io/)

---

**Nota de integridade:** este README descreve o escopo e o funcionamento do projeto, mas não afirma que o notebook foi executado com sucesso nem atribui resultados numéricos não verificados. Complete a seção de resultados após executar a versão final do notebook.
