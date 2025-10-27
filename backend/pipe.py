import kagglehub
import pandas as pd
import numpy as np
from pathlib import Path
import pickle
import json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')


class SentimentAnalysisPipeline:
    """Pipeline completa para treinar e salvar modelo de análise de sentimentos"""
    
    def __init__(self, model_dir='models'):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.pipeline = None
        self.label_mapping = None
        
    def download_dataset(self):
        """Download do dataset do Kaggle"""
        print("📥 Fazendo download do dataset...")
        path = kagglehub.dataset_download("bhavikjikadara/emotions-dataset")
        print(f"✅ Dataset baixado em: {path}")
        return path
    
    def load_data(self, dataset_path):
        """Carrega e prepara os dados"""
        print("\n📊 Carregando dados...")
        
        # Tenta encontrar os arquivos CSV no diretório baixado
        dataset_path = Path(dataset_path)
        csv_files = list(dataset_path.glob('*.csv'))
        
        if not csv_files:
            csv_files = list(dataset_path.glob('**/*.csv'))
        
        print(f"Arquivos encontrados: {csv_files}")
        
        # Carrega os dados (ajuste conforme a estrutura do dataset)
        if len(csv_files) >= 2:
            train_df = pd.read_csv(csv_files[0])
            test_df = pd.read_csv(csv_files[1])
            df = pd.concat([train_df, test_df], ignore_index=True)
        else:
            df = pd.read_csv(csv_files[0])
        
        print(f"Dataset carregado: {len(df)} registros")
        print(f"Colunas: {df.columns.tolist()}")
        print(f"\nPrimeiras linhas:\n{df.head()}")
        
        return df
    
    def preprocess_data(self, df):
        """Preprocessa os dados"""
        print("\n🔧 Preprocessando dados...")
        
        # Detecta as colunas de texto e label
        text_col = None
        label_col = None
        
        for col in df.columns:
            if 'text' in col.lower() or 'content' in col.lower() or 'comment' in col.lower():
                text_col = col
            if 'label' in col.lower() or 'emotion' in col.lower() or 'sentiment' in col.lower():
                label_col = col
        
        # Se não encontrar, usa as primeiras colunas
        if text_col is None:
            text_col = df.columns[0]
        if label_col is None:
            label_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]
        
        print(f"Coluna de texto: '{text_col}'")
        print(f"Coluna de label: '{label_col}'")
        
        # Remove valores nulos
        df = df.dropna(subset=[text_col, label_col])
        
        # Mapeia os labels
        unique_labels = df[label_col].unique()
        self.label_mapping = {label: idx for idx, label in enumerate(sorted(unique_labels))}
        reverse_mapping = {idx: label for label, idx in self.label_mapping.items()}
        
        print(f"\n📋 Labels encontrados: {list(self.label_mapping.keys())}")
        
        X = df[text_col].values
        y = df[label_col].map(self.label_mapping).values
        
        return X, y, reverse_mapping
    
    def create_pipeline(self):
        """Cria o pipeline de ML"""
        print("\n🔨 Criando pipeline de ML...")
        
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.9
            )),
            ('classifier', LogisticRegression(
                max_iter=1000,
                random_state=42,
                C=1.0,
                solver='lbfgs'
            ))
        ])
        
        return self.pipeline
    
    def train_model(self, X, y):
        """Treina o modelo"""
        print("\n🚀 Treinando modelo...")
        
        # Split dos dados
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Dados de treino: {len(X_train)}")
        print(f"Dados de teste: {len(X_test)}")
        
        # Treina o pipeline
        self.pipeline.fit(X_train, y_train)
        
        # Avalia o modelo
        print("\n📈 Avaliando modelo...")
        y_pred = self.pipeline.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\n✅ Acurácia: {accuracy:.4f}")
        
        print("\n📊 Relatório de Classificação:")
        print(classification_report(y_test, y_pred))
        
        return {
            'accuracy': accuracy,
            'X_test': X_test,
            'y_test': y_test,
            'y_pred': y_pred
        }
    
    def save_model(self, model_name='sentiment_model'):
        """Salva o modelo e metadados"""
        print(f"\n💾 Salvando modelo...")
        
        # Salva o pipeline completo
        model_path = self.model_dir / f'{model_name}.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(self.pipeline, f)
        print(f"✅ Modelo salvo em: {model_path}")
        
        # Converte label_mapping para tipos nativos do Python
        label_mapping_native = {
            str(k): int(v) if hasattr(v, 'item') else v 
            for k, v in self.label_mapping.items()
        }
        
        # Salva os metadados
        metadata = {
            'label_mapping': label_mapping_native,
            'model_type': 'LogisticRegression + TfidfVectorizer',
            'features': self.pipeline.named_steps['tfidf'].get_feature_names_out()[:100].tolist()
        }
        
        metadata_path = self.model_dir / f'{model_name}_metadata.json'
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print(f"✅ Metadados salvos em: {metadata_path}")
        
        return model_path, metadata_path
    
    def load_model(self, model_name='sentiment_model'):
        """Carrega um modelo salvo"""
        model_path = self.model_dir / f'{model_name}.pkl'
        metadata_path = self.model_dir / f'{model_name}_metadata.json'
        
        with open(model_path, 'rb') as f:
            self.pipeline = pickle.load(f)
        
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
            # Converte de volta para o formato original se necessário
            self.label_mapping = {
                k: int(v) for k, v in metadata['label_mapping'].items()
            }
        
        print(f"✅ Modelo carregado de: {model_path}")
        return self.pipeline
    
    def predict(self, texts):
        """Faz predições com o modelo"""
        if self.pipeline is None:
            raise ValueError("Modelo não treinado ou carregado!")
        
        if isinstance(texts, str):
            texts = [texts]
        
        predictions = self.pipeline.predict(texts)
        
        # Mapeia de volta para os labels originais
        reverse_mapping = {idx: label for label, idx in self.label_mapping.items()}
        predicted_labels = [reverse_mapping[pred] for pred in predictions]
        
        return predicted_labels
    
    def run_full_pipeline(self):
        """Executa o pipeline completo"""
        print("=" * 60)
        print("🎯 PIPELINE DE ANÁLISE DE SENTIMENTOS")
        print("=" * 60)
        
        # 1. Download do dataset
        dataset_path = self.download_dataset()
        
        # 2. Carrega os dados
        df = self.load_data(dataset_path)
        
        # 3. Preprocessa
        X, y, reverse_mapping = self.preprocess_data(df)
        
        # 4. Cria o pipeline
        self.create_pipeline()
        
        # 5. Treina o modelo
        results = self.train_model(X, y)
        
        # 6. Salva o modelo
        model_path, metadata_path = self.save_model()
        
        # 7. Testa o modelo
        print("\n" + "=" * 60)
        print("🧪 TESTANDO O MODELO")
        print("=" * 60)
        
        test_texts = [
            "I love this! It's amazing!",
            "This is terrible, I hate it",
            "Not bad, could be better",
            "I'm feeling great today!",
            "This makes me so sad"
        ]
        
        for text in test_texts:
            prediction = self.predict(text)[0]
            print(f"\nTexto: '{text}'")
            print(f"Sentimento: {prediction}")
        
        print("\n" + "=" * 60)
        print("✅ PIPELINE CONCLUÍDO COM SUCESSO!")
        print("=" * 60)
        print(f"\n📁 Arquivos gerados:")
        print(f"   - Modelo: {model_path}")
        print(f"   - Metadados: {metadata_path}")
        
        return results


def main():
    """Função principal"""
    pipeline = SentimentAnalysisPipeline(model_dir='models')
    results = pipeline.run_full_pipeline()
    

if __name__ == "__main__":
    main()
