# 🎯 Sentiment Analysis API

API REST para análise de sentimentos usando FastAPI e modelo de Machine Learning treinado.

## 🚀 Como usar

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Treinar o modelo (se ainda não foi treinado)

```bash
python3 -m backend.pipe
```

Isso irá baixar o dataset e treinar o modelo, salvando-o em `models/`.

### 3. Iniciar a API

```bash
cd backend
python3 main.py
```

Ou usando uvicorn diretamente:

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

A API estará disponível em: `http://localhost:8000`

## 📚 Documentação

Acesse a documentação interativa:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 🔌 Endpoints

### GET `/`
Informações sobre a API

### GET `/health`
Verifica o status da API e do modelo

### GET `/model/info`
Informações sobre o modelo carregado

### POST `/predict`
Analisa o sentimento de um texto

**Request:**
```json
{
  "text": "I love this product! It's amazing!"
}
```

**Response:**
```json
{
  "text": "I love this product! It's amazing!",
  "sentiment": "joy",
  "confidence": 0.89
}
```

### POST `/predict/batch`
Analisa o sentimento de múltiplos textos

**Request:**
```json
{
  "texts": [
    "I love this!",
    "This is terrible",
    "Not bad"
  ]
}
```

**Response:**
```json
{
  "predictions": [
    {
      "text": "I love this!",
      "sentiment": "joy",
      "confidence": 0.92
    },
    {
      "text": "This is terrible",
      "sentiment": "sadness",
      "confidence": 0.85
    },
    {
      "text": "Not bad",
      "sentiment": "neutral",
      "confidence": 0.67
    }
  ]
}
```

## 🧪 Testando a API

### Com curl

```bash
# Testar um texto
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "I love this product!"}'

# Testar múltiplos textos
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{"texts": ["I love this!", "This is terrible"]}'

# Verificar status
curl "http://localhost:8000/health"

# Informações do modelo
curl "http://localhost:8000/model/info"
```

### Com Python

```python
import requests

# Predição única
response = requests.post(
    "http://localhost:8000/predict",
    json={"text": "I love this product!"}
)
print(response.json())

# Predição em lote
response = requests.post(
    "http://localhost:8000/predict/batch",
    json={"texts": ["I love this!", "This is terrible", "Not bad"]}
)
print(response.json())
```

### Com JavaScript (fetch)

```javascript
// Predição única
fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({text: 'I love this product!'})
})
.then(res => res.json())
.then(data => console.log(data));
```

## 🛠️ Tecnologias

- **FastAPI**: Framework web moderno e rápido
- **Uvicorn**: Servidor ASGI
- **Pydantic**: Validação de dados
- **scikit-learn**: Modelo de ML
- **pickle**: Serialização do modelo

## 📁 Estrutura do Projeto

```
sentiment_analysis/
├── backend/
│   ├── main.py              # API FastAPI
│   ├── pipe.py              # Pipeline de treinamento
│   ├── requirements.txt     # Dependências
│   └── models/              # Modelos treinados
│       ├── sentiment_model.pkl
│       └── sentiment_model_metadata.json
└── frontend/                # (futuro frontend)
```

## ⚙️ Configurações

A API roda por padrão em:
- **Host**: 0.0.0.0 (todas as interfaces)
- **Porta**: 8000
- **Reload**: Ativado (desenvolvimento)

Para alterar, edite o arquivo `main.py` ou use variáveis de ambiente.
