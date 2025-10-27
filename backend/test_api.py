"""
Script de teste para a API de análise de sentimentos
Execute: python test_api.py
"""

import requests
import json

BASE_URL = "http://localhost:8000"

def test_health():
    """Testa o endpoint de health"""
    print("🔍 Testando /health...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_model_info():
    """Testa o endpoint de informações do modelo"""
    print("🔍 Testando /model/info...")
    response = requests.get(f"{BASE_URL}/model/info")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_single_prediction():
    """Testa predição única"""
    print("🔍 Testando /predict (predição única)...")
    
    test_texts = [
        "I love this product! It's amazing!",
        "This is terrible, I hate it",
        "Not bad, could be better",
        "I'm feeling great today!",
        "This makes me so sad"
    ]
    
    for text in test_texts:
        response = requests.post(
            f"{BASE_URL}/predict",
            json={"text": text}
        )
        result = response.json()
        print(f"Texto: '{text}'")
        print(f"Sentimento: {result['sentiment']}")
        if result.get('confidence'):
            print(f"Confiança: {result['confidence']:.2%}")
        print()

def test_batch_prediction():
    """Testa predição em lote"""
    print("🔍 Testando /predict/batch (predição em lote)...")
    
    texts = [
        "I love this!",
        "This is terrible",
        "Not bad",
        "Amazing experience!",
        "Very disappointing"
    ]
    
    response = requests.post(
        f"{BASE_URL}/predict/batch",
        json={"texts": texts}
    )
    
    print(f"Status: {response.status_code}")
    result = response.json()
    
    for pred in result['predictions']:
        print(f"\nTexto: '{pred['text']}'")
        print(f"Sentimento: {pred['sentiment']}")
        if pred.get('confidence'):
            print(f"Confiança: {pred['confidence']:.2%}")
    print()

def main():
    """Executa todos os testes"""
    print("=" * 60)
    print("🧪 TESTANDO API DE ANÁLISE DE SENTIMENTOS")
    print("=" * 60)
    print()
    
    try:
        test_health()
        test_model_info()
        test_single_prediction()
        test_batch_prediction()
        
        print("=" * 60)
        print("✅ TODOS OS TESTES CONCLUÍDOS!")
        print("=" * 60)
    except requests.exceptions.ConnectionError:
        print("❌ Erro: Não foi possível conectar à API")
        print("   Certifique-se de que a API está rodando em http://localhost:8000")
    except Exception as e:
        print(f"❌ Erro: {e}")

if __name__ == "__main__":
    main()
