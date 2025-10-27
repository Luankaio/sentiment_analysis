import kagglehub
import pandas as pd
import numpy as np
from pathlib import Path
import pickle
import json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# Para exportar para ONNX
try:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import StringTensorType
    import onnx
    ONNX_AVAILABLE = True
except ImportError:
    print("⚠️  skl2onnx não está instalado. Instale com: pip install skl2onnx onnx onnxruntime")
    ONNX_AVAILABLE = False


class SentimentAnalysisPipelineONNX:
    """Pipeline para treinar e exportar modelo de análise de sentimentos para ONNX"""
    
    def __init__(self, model_dir='models'):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.pipeline = None
        self.label_mapping = None
        self.reverse_mapping = None
        self.model_info = None
        self.vectorizer = None
        self.classifier = None
        
    def download_dataset(self):
        """Download do dataset do Kaggle"""
        print("📥 Fazendo download do dataset...")
        path = kagglehub.dataset_download("bhavikjikadara/emotions-dataset")
        print(f"✅ Dataset baixado em: {path}")
        return path
    
    def load_data(self, dataset_path):
        """Carrega e prepara os dados"""
        print("\n📊 Carregando dados...")
        
        dataset_path = Path(dataset_path)
        csv_files = list(dataset_path.glob('*.csv'))
        
        if not csv_files:
            csv_files = list(dataset_path.glob('**/*.csv'))
        
        print(f"Arquivos encontrados: {csv_files}")
        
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
        
        text_col = None
        label_col = None
        
        for col in df.columns:
            if 'text' in col.lower() or 'content' in col.lower() or 'comment' in col.lower():
                text_col = col
            if 'label' in col.lower() or 'emotion' in col.lower() or 'sentiment' in col.lower():
                label_col = col
        
        if text_col is None:
            text_col = df.columns[0]
        if label_col is None:
            label_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]
        
        print(f"Coluna de texto: '{text_col}'")
        print(f"Coluna de label: '{label_col}'")
        
        df = df.dropna(subset=[text_col, label_col])
        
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
        
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.9
        )
        
        self.classifier = LogisticRegression(
            max_iter=1000,
            random_state=42,
            C=1.0,
            solver='lbfgs'
        )
        
        self.pipeline = Pipeline([
            ('tfidf', self.vectorizer),
            ('classifier', self.classifier)
        ])
        
        return self.pipeline
    
    def train_model(self, X, y):
        """Treina o modelo"""
        print("\n🚀 Treinando modelo...")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Dados de treino: {len(X_train)}")
        print(f"Dados de teste: {len(X_test)}")
        
        self.pipeline.fit(X_train, y_train)
        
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
    
    def save_model_pickle(self, model_name='sentiment_model'):
        """Salva o modelo em formato pickle"""
        print(f"\n💾 Salvando modelo pickle...")
        
        model_path = self.model_dir / f'{model_name}.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(self.pipeline, f)
        print(f"✅ Modelo pickle salvo em: {model_path}")
        
        label_mapping_native = {
            str(k): int(v) if hasattr(v, 'item') else v 
            for k, v in self.label_mapping.items()
        }
        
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
    
    def save_model_onnx(self, model_name='sentiment_model'):
        """Exporta o modelo para formato ONNX"""
        if not ONNX_AVAILABLE:
            print("❌ ONNX não está disponível. Pulando exportação ONNX.")
            return None
        
        print(f"\n🔄 Exportando modelo para ONNX...")
        
        try:
            # Define o tipo de entrada (strings)
            initial_type = [('text_input', StringTensorType([None, 1]))]
            
            # Converte o pipeline sklearn para ONNX
            onnx_model = convert_sklearn(
                self.pipeline,
                initial_types=initial_type,
                target_opset=12
            )
            
            # Salva o modelo ONNX
            onnx_path = self.model_dir / f'{model_name}.onnx'
            with open(onnx_path, 'wb') as f:
                f.write(onnx_model.SerializeToString())
            
            print(f"✅ Modelo ONNX salvo em: {onnx_path}")
            
            # Salva também o vocabulário e configurações para uso no JS
            vocab = self.vectorizer.get_feature_names_out().tolist()
            
            js_config = {
                'vocabulary': vocab[:5000],  # Limita o vocabulário
                'label_mapping': {str(k): int(v) for k, v in self.label_mapping.items()},
                'reverse_mapping': {int(v): str(k) for k, v in self.label_mapping.items()},
                'max_features': 5000,
                'ngram_range': [1, 2],
                'model_type': 'onnx'
            }
            
            js_config_path = self.model_dir / f'{model_name}_config.json'
            with open(js_config_path, 'w', encoding='utf-8') as f:
                json.dump(js_config, f, indent=2, ensure_ascii=False)
            
            print(f"✅ Configuração JS salva em: {js_config_path}")
            
            return onnx_path, js_config_path
            
        except Exception as e:
            print(f"❌ Erro ao exportar para ONNX: {e}")
            print("   Isso pode acontecer devido a limitações do skl2onnx com certos modelos.")
            return None
    
    def save_model_for_tensorflowjs(self, model_name='sentiment_model'):
        """Salva artefatos para uso com TensorFlow.js (alternativa ao ONNX)"""
        print(f"\n📦 Salvando artefatos para JavaScript...")
        
        # Salva o vocabulário e pesos do TF-IDF
        vocab = self.vectorizer.get_feature_names_out().tolist()
        idf_values = self.vectorizer.idf_.tolist()
        
        # Salva os coeficientes do modelo
        coefficients = self.classifier.coef_.tolist()
        intercept = self.classifier.intercept_.tolist()
        
        js_model = {
            'vocabulary': vocab,
            'idf_values': idf_values,
            'coefficients': coefficients,
            'intercept': intercept,
            'label_mapping': {str(k): int(v) for k, v in self.label_mapping.items()},
            'reverse_mapping': {int(v): str(k) for k, v in self.label_mapping.items()},
            'model_type': 'logistic_regression',
            'max_features': 5000,
            'ngram_range': [1, 2]
        }
        
        js_model_path = self.model_dir / f'{model_name}_js.json'
        with open(js_model_path, 'w', encoding='utf-8') as f:
            json.dump(js_model, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Modelo JavaScript salvo em: {js_model_path}")
        print(f"   Tamanho do vocabulário: {len(vocab)}")
        print(f"   Número de classes: {len(coefficients)}")
        
        return js_model_path
    
    def run_full_pipeline(self):
        """Executa o pipeline completo"""
        print("=" * 60)
        print("🎯 PIPELINE DE ANÁLISE DE SENTIMENTOS (ONNX EXPORT)")
        print("=" * 60)
        
        # 1. Download do dataset
        dataset_path = self.download_dataset()
        
        # 2. Carrega os dados
        df = self.load_data(dataset_path)
        
        # 3. Preprocessa
        X, y, reverse_mapping = self.preprocess_data(df)
        self.reverse_mapping = reverse_mapping
        
        # 4. Cria o pipeline
        self.create_pipeline()
        
        # 5. Treina o modelo
        results = self.train_model(X, y)
        
        # 6. Salva o modelo pickle (para uso na API Python)
        model_path, metadata_path = self.save_model_pickle()
        
        # 7. Tenta exportar para ONNX
        onnx_result = self.save_model_onnx()
        
        # 8. Salva artefatos para JavaScript (alternativa mais compatível)
        js_model_path = self.save_model_for_tensorflowjs()
        
        # 9. Testa o modelo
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
            prediction = self.pipeline.predict([text])[0]
            sentiment = self.reverse_mapping[prediction]
            print(f"\nTexto: '{text}'")
            print(f"Sentimento: {sentiment}")
        
        print("\n" + "=" * 60)
        print("✅ PIPELINE CONCLUÍDO COM SUCESSO!")
        print("=" * 60)
        print(f"\n📁 Arquivos gerados:")
        print(f"   - Modelo Pickle: {model_path}")
        print(f"   - Metadados: {metadata_path}")
        if onnx_result:
            print(f"   - Modelo ONNX: {onnx_result[0]}")
            print(f"   - Config ONNX: {onnx_result[1]}")
        print(f"   - Modelo JavaScript: {js_model_path}")
        
        return results


def main():
    """Função principal"""
    pipeline = SentimentAnalysisPipelineONNX(model_dir='models')
    results = pipeline.run_full_pipeline()
    

if __name__ == "__main__":
    main()
