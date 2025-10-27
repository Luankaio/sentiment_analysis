# 🎨 Sentiment Analysis - Frontend

Interface elegante com estética Apple para análise de sentimentos em tempo real.

## ✨ Características

- 🎯 **Design Apple-inspired** - Interface limpa e moderna
- ✨ **Animações fluidas** - Transições suaves e feedback visual
- 📱 **Totalmente responsivo** - Funciona perfeitamente em desktop e mobile
- 🌙 **Dark mode nativo** - Visual confortável para os olhos
- ⚡ **Performance otimizada** - Carregamento rápido e interações suaves
- 🎨 **Feedback visual rico** - Ícones e cores para cada tipo de sentimento

## 🚀 Como usar

### 1. Certifique-se de que a API está rodando

```bash
cd backend
python main.py
# ou
uvicorn backend.main:app --reload
```

A API deve estar rodando em `http://localhost:8000`

### 2. Abra o frontend

Simplesmente abra o arquivo `index.html` no seu navegador:

```bash
cd frontend
open index.html  # macOS
xdg-open index.html  # Linux
start index.html  # Windows
```

Ou use um servidor local:

```bash
# Python
python -m http.server 8080

# Node.js
npx serve

# PHP
php -S localhost:8080
```

Acesse: `http://localhost:8080`

## 🎨 Recursos Visuais

### Sentimentos Detectados

O frontend identifica e exibe diferentes emoções com cores únicas:

- 😊 **Joy** - Rosa/Roxo
- 😢 **Sadness** - Azul
- ❤️ **Love** - Rosa quente
- 😠 **Anger** - Vermelho
- 😨 **Fear** - Roxo
- 😲 **Surprise** - Amarelo

### Animações

- ✨ Fade in suave ao carregar
- 🔄 Spinner animado durante análise
- 📊 Barra de confiança com animação de preenchimento
- 🎯 Bounce effect no ícone de resultado
- ✋ Hover effects em botões e cards

## 🛠️ Tecnologias

- **HTML5** - Estrutura semântica
- **CSS3** - Estilização moderna com:
  - CSS Variables
  - Grid & Flexbox
  - Animations & Transitions
  - Backdrop filters
- **JavaScript (Vanilla)** - Sem dependências externas
  - Fetch API para requisições
  - DOM manipulation
  - Event handling

## 📱 Responsividade

O design se adapta perfeitamente a diferentes tamanhos de tela:

- 📱 Mobile: 320px - 767px
- 💻 Tablet: 768px - 1023px
- 🖥️ Desktop: 1024px+

## ⚙️ Configuração

Para alterar a URL da API, edite o arquivo `script.js`:

```javascript
const API_URL = 'http://localhost:8000'; // Mude aqui
```

## 🎯 Atalhos de Teclado

- **Cmd/Ctrl + Enter** - Analisar texto
- **Tab** - Navegar entre elementos

## 🎨 Paleta de Cores

```css
--bg-primary: #000000        /* Fundo principal */
--bg-secondary: #1c1c1e      /* Fundo secundário */
--text-primary: #f5f5f7      /* Texto principal */
--text-secondary: #a1a1a6    /* Texto secundário */
--accent: #0a84ff            /* Cor de destaque */
```

## 📦 Estrutura de Arquivos

```
frontend/
├── index.html      # Estrutura HTML
├── style.css       # Estilos e animações
├── script.js       # Lógica e API calls
└── README.md       # Esta documentação
```

## 🐛 Troubleshooting

### A API não está conectando

1. Verifique se a API está rodando em `http://localhost:8000`
2. Teste a API: `curl http://localhost:8000/health`
3. Verifique o CORS na API (já está configurado)
4. Veja o console do navegador (F12) para erros

### Erros de CORS

O backend já está configurado para aceitar requisições de qualquer origem. Se ainda tiver problemas:

1. Use um servidor local ao invés de abrir o arquivo diretamente
2. Verifique se a URL da API está correta no `script.js`

## 🎨 Customização

### Mudar cores

Edite as CSS variables em `style.css`:

```css
:root {
    --accent: #0a84ff;  /* Sua cor aqui */
    --gradient-primary: linear-gradient(...);
}
```

### Adicionar novos sentimentos

Edite o objeto `sentimentConfig` em `script.js`:

```javascript
sentimentConfig['novo_sentimento'] = {
    name: 'Nome',
    subtitle: 'Descrição',
    color: '#hexcode',
    gradient: 'linear-gradient(...)',
    emoji: 'SVG path data'
};
```

## 📄 Licença

Projeto educacional - Use à vontade! 🚀
