import kagglehub
import pandas as pd
import json
from pathlib import Path

def extract_examples():
    """Extrai exemplos de cada classe do dataset"""
    print("📥 Baixando dataset...")
    dataset_path = kagglehub.dataset_download("bhavikjikadara/emotions-dataset")
    
    dataset_path = Path(dataset_path)
    csv_files = list(dataset_path.glob('*.csv'))
    
    if not csv_files:
        csv_files = list(dataset_path.glob('**/*.csv'))
    
    print(f"Arquivos encontrados: {csv_files}")
    
    # Carrega o dataset
    if len(csv_files) >= 2:
        train_df = pd.read_csv(csv_files[0])
        test_df = pd.read_csv(csv_files[1])
        df = pd.concat([train_df, test_df], ignore_index=True)
    else:
        df = pd.read_csv(csv_files[0])
    
    print(f"\nDataset carregado: {len(df)} registros")
    print(f"Colunas: {df.columns.tolist()}")
    
    # Identifica colunas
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
    
    # Extrai exemplos de cada classe
    examples = {}
    unique_labels = sorted(df[label_col].unique())
    
    print(f"\n📋 Labels encontrados: {unique_labels}")
    
    for label in unique_labels:
        # Pega 3 exemplos de cada classe
        label_samples = df[df[label_col] == label][text_col].head(5).tolist()
        
        # Filtra exemplos que sejam interessantes (não muito curtos)
        good_samples = [s for s in label_samples if len(s.split()) >= 4]
        
        if good_samples:
            examples[str(label)] = good_samples[:3]
        else:
            examples[str(label)] = label_samples[:3]
    
    # Salva os exemplos
    output_path = Path('models/examples.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(examples, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Exemplos salvos em: {output_path}")
    print("\nExemplos por classe:")
    for label, texts in examples.items():
        print(f"\n{label}:")
        for text in texts:
            print(f"  - {text[:80]}...")

if __name__ == "__main__":
    extract_examples()
