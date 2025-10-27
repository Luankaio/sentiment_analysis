# Pipeline com Exportação ONNX e JavaScript

Este arquivo `pipe2.py` exporta o modelo de análise de sentimentos em formatos que podem ser usados com JavaScript.

## 📦 Instalação de Dependências

```bash
# Dependências básicas (já instaladas)
pip install scikit-learn pandas numpy kagglehub

# Dependências para exportação ONNX
pip install skl2onnx onnx onnxruntime
```

## 🚀 Como Usar

```bash
python backend/pipe2.py
```

## 📁 Arquivos Gerados

O script gera 3 tipos de saída:

### 1. **Modelo Pickle** (para API Python)
- `sentiment_model.pkl` - Modelo completo
- `sentiment_model_metadata.json` - Metadados

### 2. **Modelo ONNX** (para uso com ONNX Runtime no JS)
- `sentiment_model.onnx` - Modelo em formato ONNX
- `sentiment_model_config.json` - Configuração com vocabulário

### 3. **Modelo JavaScript Puro** (recomendado)
- `sentiment_model_js.json` - Contém:
  - Vocabulário completo do TF-IDF
  - Valores IDF
  - Coeficientes do modelo
  - Intercept
  - Mapeamento de labels

## 🌐 Usando no JavaScript

### Opção 1: ONNX Runtime (mais complexo)

```javascript
// Requer: npm install onnxruntime-web

import * as ort from 'onnxruntime-web';

async function loadModel() {
  const session = await ort.InferenceSession.create('./models/sentiment_model.onnx');
  return session;
}

async function predict(session, text) {
  const input = new ort.Tensor('string', [text], [1, 1]);
  const results = await session.run({ text_input: input });
  return results;
}
```

### Opção 2: JavaScript Puro (recomendado - mais simples)

```javascript
// Carrega o modelo
async function loadJSModel() {
  const response = await fetch('./models/sentiment_model_js.json');
  const model = await response.json();
  return model;
}

// Tokeniza o texto
function tokenize(text) {
  return text.toLowerCase()
    .replace(/[^\w\s]/g, ' ')
    .split(/\s+/)
    .filter(word => word.length > 0);
}

// Cria n-gramas
function createNgrams(tokens, n) {
  const ngrams = [];
  for (let i = 0; i <= tokens.length - n; i++) {
    ngrams.push(tokens.slice(i, i + n).join(' '));
  }
  return ngrams;
}

// Calcula TF-IDF
function calculateTFIDF(text, model) {
  const tokens = tokenize(text);
  const unigrams = tokens;
  const bigrams = createNgrams(tokens, 2);
  const allNgrams = [...unigrams, ...bigrams];
  
  // Conta frequência dos termos
  const termFreq = {};
  allNgrams.forEach(term => {
    termFreq[term] = (termFreq[term] || 0) + 1;
  });
  
  // Calcula TF-IDF para cada feature
  const features = new Array(model.vocabulary.length).fill(0);
  
  model.vocabulary.forEach((term, idx) => {
    if (termFreq[term]) {
      const tf = termFreq[term] / allNgrams.length;
      const idf = model.idf_values[idx];
      features[idx] = tf * idf;
    }
  });
  
  return features;
}

// Faz a predição
function predict(text, model) {
  const features = calculateTFIDF(text, model);
  
  // Calcula scores para cada classe
  const scores = model.coefficients.map((classCoef, classIdx) => {
    let score = model.intercept[classIdx];
    classCoef.forEach((weight, featIdx) => {
      score += weight * features[featIdx];
    });
    return score;
  });
  
  // Aplica softmax
  const expScores = scores.map(s => Math.exp(s));
  const sumExp = expScores.reduce((a, b) => a + b, 0);
  const probabilities = expScores.map(s => s / sumExp);
  
  // Encontra a classe predita
  const maxIdx = probabilities.indexOf(Math.max(...probabilities));
  const sentiment = model.reverse_mapping[maxIdx];
  const confidence = probabilities[maxIdx];
  
  return {
    sentiment,
    confidence,
    probabilities: probabilities.map((prob, idx) => ({
      label: model.reverse_mapping[idx],
      probability: prob
    }))
  };
}

// Exemplo de uso
async function main() {
  const model = await loadJSModel();
  
  const text = "I love this! It's amazing!";
  const result = predict(text, model);
  
  console.log('Texto:', text);
  console.log('Sentimento:', result.sentiment);
  console.log('Confiança:', (result.confidence * 100).toFixed(2) + '%');
}
```

## 🎯 Vantagens de Cada Abordagem

### ONNX Runtime
- ✅ Performance nativa
- ✅ Suporte a modelos complexos
- ❌ Requer biblioteca adicional (~10MB)
- ❌ Configuração mais complexa

### JavaScript Puro
- ✅ Sem dependências externas
- ✅ Funciona em qualquer navegador
- ✅ Fácil de debugar
- ✅ Arquivo JSON simples
- ❌ Performance um pouco menor (mas suficiente para este caso)

## 💡 Recomendação

Para este projeto de análise de sentimentos, **recomendo usar a abordagem JavaScript Pura** porque:

1. O modelo é relativamente simples (Logistic Regression + TF-IDF)
2. Não requer dependências externas pesadas
3. Funciona direto no navegador
4. Mais fácil de integrar com o frontend existente
5. Performance é mais que suficiente para textos curtos

## 🔧 Integração com o Frontend Atual

Para integrar no seu frontend existente, basta adicionar a lógica de predição JavaScript pura no `script.js` e usar o arquivo `sentiment_model_js.json` como fonte do modelo.

Isso permitiria fazer a análise completamente no cliente, sem necessidade da API Python!
