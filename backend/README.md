# Pipeline de Análise de Sentimentos

Este projeto implementa uma pipeline completa para treinar e salvar modelos de análise de sentimentos.

## 🚀 Como usar

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Executar a pipeline

```bash
python pipe.py
```

A pipeline irá:
1. ✅ Baixar o dataset do Kaggle
2. ✅ Carregar e preprocessar os dados
3. ✅ Treinar um modelo de classificação
4. ✅ Avaliar a performance
5. ✅ Salvar o modelo em arquivo (.pkl)
6. ✅ Salvar metadados em JSON

### 3. Arquivos gerados

Os arquivos serão salvos na pasta `models/`:
- `sentiment_model.pkl` - Modelo treinado
- `sentiment_model_metadata.json` - Metadados e mapeamento de labels

## 📊 Exemplo de uso do modelo

```python
from pipe import SentimentAnalysisPipeline

# Carregar modelo salvo
pipeline = SentimentAnalysisPipeline(model_dir='models')
pipeline.load_model('sentiment_model')

# Fazer predições
texts = [
    "I love this product!",
    "This is terrible",
    "Not bad"
]

predictions = pipeline.predict(texts)
print(predictions)
```

## 🛠️ Tecnologias utilizadas

- **kagglehub**: Download de datasets
- **pandas**: Manipulação de dados
- **scikit-learn**: Machine Learning
  - TF-IDF Vectorizer para extração de features
  - Logistic Regression para classificação
- **pickle**: Serialização do modelo
