from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import pickle
import json
from pathlib import Path
import uvicorn

# Configuração da API
app = FastAPI(
    title="Sentiment Analysis API",
    description="API para análise de sentimentos usando modelo treinado",
    version="1.0.0"
)

# Configuração CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Modelos Pydantic
class TextRequest(BaseModel):
    text: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "I love this product! It's amazing!"
            }
        }

class TextBatchRequest(BaseModel):
    texts: List[str]
    
    class Config:
        json_schema_extra = {
            "example": {
                "texts": [
                    "I love this!",
                    "This is terrible",
                    "Not bad"
                ]
            }
        }

class PredictionResponse(BaseModel):
    text: str
    sentiment: str
    confidence: Optional[float] = None

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]

class ModelInfo(BaseModel):
    model_type: str
    labels: List[str]
    status: str
    model_name: str

# Carregamento do modelo
class ModelManager:
    def __init__(self, model_dir='models'):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.current_model_path = None
        self.pipeline = None
        self.label_mapping = None
        self.reverse_mapping = None
        self.model_info = None
        
        # Carrega automaticamente o primeiro modelo .pkl encontrado
        self.load_first_available_model()
    
    def load_first_available_model(self):
        """Carrega automaticamente o primeiro modelo .pkl encontrado na pasta models/"""
        try:
            pkl_files = list(self.model_dir.glob('*.pkl'))
            
            if not pkl_files:
                print("⚠️  Nenhum modelo .pkl encontrado na pasta models/")
                print("   Execute 'python pipe.py' para treinar um modelo primeiro.")
                return
            
            # Pega o primeiro arquivo .pkl encontrado
            model_path = pkl_files[0]
            self.load_model_from_path(str(model_path))
            
        except Exception as e:
            print(f"⚠️  Não foi possível carregar modelo: {e}")
    
    def load_model_from_path(self, model_path: str):
        """Carrega um modelo .pkl do caminho fornecido"""
        try:
            model_path = Path(model_path)
            
            if not model_path.exists():
                raise FileNotFoundError(f"Arquivo não encontrado: {model_path}")
            
            if model_path.suffix != '.pkl':
                raise ValueError("O arquivo deve ter extensão .pkl")
            
            # Carrega o pipeline
            with open(model_path, 'rb') as f:
                self.pipeline = pickle.load(f)
            
            self.current_model_path = str(model_path)
            
            # Tenta carregar metadados se existirem
            metadata_path = model_path.with_suffix('.pkl').parent / f"{model_path.stem}_metadata.json"
            
            if metadata_path.exists():
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                    self.label_mapping = {
                        k: int(v) for k, v in metadata['label_mapping'].items()
                    }
                    self.model_info = metadata
                    self.reverse_mapping = {v: k for k, v in self.label_mapping.items()}
            else:
                # Se não há metadados, tenta inferir do modelo
                self._infer_model_info()
            
            print(f"✅ Modelo carregado: {model_path}")
            if self.label_mapping:
                print(f"   Labels: {list(self.label_mapping.keys())}")
            
        except Exception as e:
            print(f"❌ Erro ao carregar modelo: {e}")
            raise
    
    def _infer_model_info(self):
        """Tenta inferir informações do modelo sem metadados"""
        try:
            # Verifica se o modelo tem classes_ (para classificadores sklearn)
            if hasattr(self.pipeline, 'classes_'):
                classes = self.pipeline.classes_
                self.label_mapping = {str(label): int(idx) for idx, label in enumerate(classes)}
                self.reverse_mapping = {int(idx): str(label) for idx, label in enumerate(classes)}
                self.model_info = {
                    'model_type': type(self.pipeline).__name__,
                    'label_mapping': self.label_mapping
                }
            elif hasattr(self.pipeline, 'named_steps'):
                # É um Pipeline do sklearn
                last_step = list(self.pipeline.named_steps.values())[-1]
                if hasattr(last_step, 'classes_'):
                    classes = last_step.classes_
                    self.label_mapping = {str(label): int(idx) for idx, label in enumerate(classes)}
                    self.reverse_mapping = {int(idx): str(label) for idx, label in enumerate(classes)}
                    self.model_info = {
                        'model_type': f"Pipeline ({type(last_step).__name__})",
                        'label_mapping': self.label_mapping
                    }
            else:
                # Modelo genérico sem informações de classes
                self.model_info = {
                    'model_type': type(self.pipeline).__name__,
                    'label_mapping': {}
                }
                self.label_mapping = {}
                self.reverse_mapping = {}
                print("⚠️  Modelo carregado sem metadados de classes")
                
        except Exception as e:
            print(f"⚠️  Não foi possível inferir informações do modelo: {e}")
            self.model_info = {'model_type': 'Unknown'}
            self.label_mapping = {}
            self.reverse_mapping = {}
    
    def predict(self, text: str):
        """Faz predição para um texto"""
        if self.pipeline is None:
            raise ValueError("Modelo não carregado!")
        
        prediction = self.pipeline.predict([text])[0]
        
        # Se temos mapeamento reverso, usa ele
        if self.reverse_mapping and prediction in self.reverse_mapping:
            sentiment = self.reverse_mapping[prediction]
        else:
            # Retorna a predição direta como string
            sentiment = str(prediction)
        
        # Tenta obter a probabilidade/confiança
        try:
            proba = self.pipeline.predict_proba([text])[0]
            confidence = float(max(proba))
        except:
            confidence = None
        
        return sentiment, confidence
    
    def predict_batch(self, texts: List[str]):
        """Faz predição para múltiplos textos"""
        if self.pipeline is None:
            raise ValueError("Modelo não carregado!")
        
        predictions = self.pipeline.predict(texts)
        
        # Se temos mapeamento reverso, usa ele
        if self.reverse_mapping:
            sentiments = [
                self.reverse_mapping.get(pred, str(pred)) 
                for pred in predictions
            ]
        else:
            sentiments = [str(pred) for pred in predictions]
        
        # Tenta obter as probabilidades
        try:
            probas = self.pipeline.predict_proba(texts)
            confidences = [float(max(proba)) for proba in probas]
        except:
            confidences = [None] * len(texts)
        
        return sentiments, confidences

# Inicializa o gerenciador do modelo
try:
    model_manager = ModelManager(model_dir='models')
except Exception as e:
    print(f"⚠️  Aviso: Não foi possível carregar o modelo: {e}")
    model_manager = None




@app.get("/health", tags=["Info"])
async def health():
    """Verifica o status da API e do modelo"""
    model_loaded = model_manager is not None and model_manager.pipeline is not None
    
    return {
        "status": "healthy",
        "model_loaded": model_loaded,
        "model_name": Path(model_manager.current_model_path).name if model_loaded and model_manager.current_model_path else None,
        "labels": list(model_manager.label_mapping.keys()) if model_loaded else []
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_sentiment(request: TextRequest):
    """
    Analisa o sentimento de um texto
    
    - **text**: O texto para analisar
    
    Retorna o sentimento previsto e a confiança (se disponível)
    """
    if model_manager is None or model_manager.pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo não carregado. Execute 'python pipe.py' para treinar um modelo primeiro."
        )
    
    if not request.text.strip():
        raise HTTPException(
            status_code=400,
            detail="O texto não pode estar vazio"
        )
    
    try:
        sentiment, confidence = model_manager.predict(request.text)
        
        return PredictionResponse(
            text=request.text,
            sentiment=sentiment,
            confidence=confidence
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erro ao fazer predição: {str(e)}"
        )

#@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
#async def predict_sentiment_batch(request: TextBatchRequest):
#    """
#    Analisa o sentimento de múltiplos textos
#    
#    - **texts**: Lista de textos para analisar
#    
#    Retorna uma lista com as predições
#    """
#    if model_manager is None or model_manager.pipeline is None:
#        raise HTTPException(
#            status_code=503,
#            detail="Modelo não carregado. Execute 'python pipe.py' para treinar um modelo primeiro."
#        )
#    
#    if not request.texts:
#        raise HTTPException(
#            status_code=400,
#            detail="A lista de textos não pode estar vazia"
#        )
#    
#    # Valida que nenhum texto está vazio
#    for i, text in enumerate(request.texts):
#        if not text.strip():
#            raise HTTPException(
#                status_code=400,
#                detail=f"O texto no índice {i} está vazio"
#            )
#    
#    try:
#        sentiments, confidences = model_manager.predict_batch(request.texts)
#        
#        predictions = [
#            PredictionResponse(
#                text=text,
#                sentiment=sentiment,
#                confidence=confidence
#            )
#            for text, sentiment, confidence in zip(request.texts, sentiments, confidences)
#        ]
#        
#        return BatchPredictionResponse(predictions=predictions)
#    except Exception as e:
#        raise HTTPException(
#            status_code=500,
#            detail=f"Erro ao fazer predição em lote: {str(e)}"
#        )

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
