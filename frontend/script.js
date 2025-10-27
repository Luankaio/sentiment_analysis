// ============================================
// Configuration
// ============================================
const API_URL = 'http://localhost:8000';

// ============================================
// DOM Elements
// ============================================
const textInput = document.getElementById('textInput');
const charCount = document.getElementById('charCount');
const analyzeBtn = document.getElementById('analyzeBtn');
const loadingState = document.getElementById('loadingState');
const resultCard = document.getElementById('resultCard');
const errorCard = document.getElementById('errorCard');
const sentimentLabel = document.getElementById('sentimentLabel');
const sentimentSubtitle = document.getElementById('sentimentSubtitle');
const confidenceValue = document.getElementById('confidenceValue');
const confidenceFill = document.getElementById('confidenceFill');
const analyzedText = document.getElementById('analyzedText');
const errorMessage = document.getElementById('errorMessage');
const newAnalysisBtn = document.getElementById('newAnalysisBtn');
const retryBtn = document.getElementById('retryBtn');
const resultIcon = document.getElementById('resultIcon');
const emotionPath = document.getElementById('emotionPath');

// ============================================
// Sentiment Configuration
// ============================================
const sentimentConfig = {
    '0': {
        name: 'Sadness',
        subtitle: 'Negative emotion detected',
        color: '#4facfe',
        gradient: 'linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)',
        emoji: 'M15 30C15 30 18 28 24 28C30 28 33 30 33 30M16 20h4M28 20h4',
        eyes: true
    },
    '1': {
        name: 'Joy',
        subtitle: 'Positive emotion detected',
        color: '#ff6b9d',
        gradient: 'linear-gradient(135deg, #f093fb 0%, #f5576c 100%)',
        emoji: 'M15 28C15 28 18 32 24 32C30 32 33 28 33 28M16 20h4M28 20h4',
        eyes: true
    },
    '2': {
        name: 'Love',
        subtitle: 'Affectionate emotion detected',
        color: '#ff6b9d',
        gradient: 'linear-gradient(135deg, #ff6b9d 0%, #ffc371 100%)',
        emoji: 'M15 28C15 28 18 32 24 32C30 32 33 28 33 28M15 19C15 19 15 16 18 16C21 16 21 19 21 19M27 19C27 19 27 16 30 16C33 16 33 19 33 19',
        eyes: false
    },
    '3': {
        name: 'Anger',
        subtitle: 'Strong negative emotion detected',
        color: '#ff453a',
        gradient: 'linear-gradient(135deg, #ff453a 0%, #ff6b9d 100%)',
        emoji: 'M15 31C15 31 18 28 24 28C30 28 33 31 33 31M14 18L18 21M34 18L30 21',
        eyes: true
    },
    '4': {
        name: 'Fear',
        subtitle: 'Anxious emotion detected',
        color: '#a855f7',
        gradient: 'linear-gradient(135deg, #a855f7 0%, #667eea 100%)',
        emoji: 'M18 29C18 29 20 28 24 28C28 28 30 29 30 29M15 20C15 19 16 17 18 17C20 17 21 19 21 20M27 20C27 19 28 17 30 17C32 17 33 19 33 20',
        eyes: false
    },
    '5': {
        name: 'Surprise',
        subtitle: 'Unexpected emotion detected',
        color: '#ffd60a',
        gradient: 'linear-gradient(135deg, #ffd60a 0%, #ffa500 100%)',
        emoji: 'M24 32C25.6569 32 27 30.6569 27 29C27 27.3431 25.6569 26 24 26C22.3431 26 21 27.3431 21 29C21 30.6569 22.3431 32 24 32ZM15 20C15 19 16 17 18 17C20 17 21 19 21 20M27 20C27 19 28 17 30 17C32 17 33 19 33 20',
        eyes: false
    },
    'default': {
        name: 'Neutral',
        subtitle: 'Neutral emotion detected',
        color: '#a1a1a6',
        gradient: 'linear-gradient(135deg, #a1a1a6 0%, #636366 100%)',
        emoji: 'M16 28L32 28M16 20h4M28 20h4',
        eyes: true
    }
};

// ============================================
// Event Listeners
// ============================================
textInput.addEventListener('input', updateCharCount);
analyzeBtn.addEventListener('click', analyzeSentiment);
newAnalysisBtn.addEventListener('click', resetAnalysis);
retryBtn.addEventListener('click', analyzeSentiment);

// Handle Enter key (Cmd/Ctrl + Enter to submit)
textInput.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
        analyzeSentiment();
    }
});

// ============================================
// Functions
// ============================================
function updateCharCount() {
    const count = textInput.value.length;
    charCount.textContent = count;
    
    // Add visual feedback for long texts
    if (count > 500) {
        charCount.style.color = '#ffd60a';
    } else {
        charCount.style.color = '';
    }
}

function showLoading() {
    analyzeBtn.style.display = 'none';
    loadingState.classList.remove('hidden');
    resultCard.classList.add('hidden');
    errorCard.classList.add('hidden');
}

function hideLoading() {
    analyzeBtn.style.display = 'block';
    loadingState.classList.add('hidden');
}

function showResult(data) {
    hideLoading();
    
    const sentiment = data.sentiment;
    const confidence = data.confidence ? (data.confidence * 100).toFixed(1) : 0;
    
    // Get sentiment configuration
    const config = sentimentConfig[sentiment] || sentimentConfig['default'];
    
    // Update result content
    sentimentLabel.textContent = config.name;
    sentimentSubtitle.textContent = config.subtitle;
    confidenceValue.textContent = `${confidence}%`;
    confidenceFill.style.width = `${confidence}%`;
    confidenceFill.style.background = config.gradient;
    analyzedText.textContent = data.text;
    
    // Update icon color and emoji
    resultIcon.style.color = config.color;
    emotionPath.setAttribute('d', config.emoji);
    
    // Add sentiment class for styling
    sentimentLabel.className = `sentiment-${config.name.toLowerCase()}`;
    
    // Show result card
    resultCard.classList.remove('hidden');
    
    // Smooth scroll to result
    setTimeout(() => {
        resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }, 100);
}

function showError(message) {
    hideLoading();
    errorMessage.textContent = message;
    errorCard.classList.remove('hidden');
}

function resetAnalysis() {
    textInput.value = '';
    updateCharCount();
    resultCard.classList.add('hidden');
    errorCard.classList.add('hidden');
    textInput.focus();
    
    // Smooth scroll to input
    textInput.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

async function analyzeSentiment() {
    const text = textInput.value.trim();
    
    // Validation
    if (!text) {
        showError('Please enter some text to analyze.');
        return;
    }
    
    if (text.length < 3) {
        showError('Text is too short. Please enter at least 3 characters.');
        return;
    }
    
    showLoading();
    
    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ text: text })
        });
        
        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.detail || 'Failed to analyze sentiment');
        }
        
        const data = await response.json();
        showResult(data);
        
    } catch (error) {
        console.error('Error:', error);
        
        if (error.message.includes('fetch')) {
            showError('Unable to connect to the API. Please make sure the server is running.');
        } else {
            showError(error.message || 'An unexpected error occurred. Please try again.');
        }
    }
}

// ============================================
// Smooth Scroll for Navigation
// ============================================
document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function (e) {
        e.preventDefault();
        const target = document.querySelector(this.getAttribute('href'));
        if (target) {
            target.scrollIntoView({
                behavior: 'smooth',
                block: 'start'
            });
        }
    });
});

// ============================================
// Add scroll effect to navbar
// ============================================
let lastScroll = 0;
const navbar = document.querySelector('.navbar');

window.addEventListener('scroll', () => {
    const currentScroll = window.pageYOffset;
    
    if (currentScroll > 50) {
        navbar.style.background = 'rgba(0, 0, 0, 0.95)';
    } else {
        navbar.style.background = 'rgba(0, 0, 0, 0.8)';
    }
    
    lastScroll = currentScroll;
});

// ============================================
// Initialize
// ============================================
updateCharCount();
textInput.focus();

// Add loading animation to page load
document.addEventListener('DOMContentLoaded', () => {
    document.body.style.opacity = '0';
    setTimeout(() => {
        document.body.style.transition = 'opacity 0.5s ease';
        document.body.style.opacity = '1';
    }, 100);
});
