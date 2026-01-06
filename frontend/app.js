// API Base URL
const API_BASE = '';

// Sample data for testing (98 features)
const SAMPLE_DATA = [
    28.9, 31.07, 40.01, 40.51, 39.95, 41.98, 13.53, 29.27, 46.8, 43.52, 41.03, 36.07,
    -0.0005, -0.00045, -0.00015, -0.00015, -0.00018, -0.00013, -0.00037, -0.00034,
    -0.00022, -0.00022, -0.00024, -0.00022, -0.0003, -0.00028, -0.00022, -0.00022,
    -0.00023, -0.00022, -1.3362, -0.00022, -0.00019, -0.00019, -0.00019, -0.00019,
    0.00189, 0.00168, 0.00158, 0.00163, 0.00166, 0.00169, 99.68, 99.7, 100.08, 100.11,
    100.06, 100.11, -0.1, -0.08, 0.36, 0.37, 0.33, 0.43, -225.44, -170.11, -33.39,
    -44.71, -33.96, -4.36, -1.58, -2.74, -0.31, 0.55, 0.16, 0.17, -0.00187, -0.00164,
    -0.00142, -0.00146, -0.00151, -0.00154, -0.00385, -0.00412, -0.00119, -0.00242,
    -0.00121, -0.00089, -0.00277, 0.00121, 0.0013, 0.00104, -0.00023, -0.00015,
    -100, -92.3, -74.34, -68.07, -65.93, -56.09, 1.3132, 1.3132, 1.3132, 1.3132,
    1.3132, 1.3132, 0, 1
];

// DOM Elements
const jsonBtn = document.getElementById('jsonBtn');
const csvBtn = document.getElementById('csvBtn');
const jsonInput = document.getElementById('jsonInput');
const csvInput = document.getElementById('csvInput');
const featuresJson = document.getElementById('featuresJson');
const featuresCsv = document.getElementById('featuresCsv');
const predictBtn = document.getElementById('predictBtn');
const sampleBtn = document.getElementById('sampleBtn');
const resultContainer = document.getElementById('resultContainer');
const loadingSpinner = document.getElementById('loadingSpinner');
const predictionResult = document.getElementById('predictionResult');
const errorContainer = document.getElementById('errorContainer');
const modelStatus = document.getElementById('modelStatus');
const modelArch = document.getElementById('modelArch');

// Toggle between JSON and CSV input
jsonBtn.addEventListener('click', () => {
    jsonBtn.classList.add('active');
    csvBtn.classList.remove('active');
    jsonInput.style.display = 'block';
    csvInput.style.display = 'none';
});

csvBtn.addEventListener('click', () => {
    csvBtn.classList.add('active');
    jsonBtn.classList.remove('active');
    csvInput.style.display = 'block';
    jsonInput.style.display = 'none';
});

// Load sample data
sampleBtn.addEventListener('click', () => {
    if (jsonBtn.classList.contains('active')) {
        featuresJson.value = JSON.stringify(SAMPLE_DATA, null, 2);
    } else {
        featuresCsv.value = SAMPLE_DATA.join(',');
    }
});

// Check model health on load
async function checkHealth() {
    try {
        const response = await fetch(`${API_BASE}/health`);
        const data = await response.json();

        if (data.status === 'healthy') {
            modelStatus.textContent = '✅ Online';
            modelStatus.style.color = '#38ef7d';
        } else {
            modelStatus.textContent = '⚠️ Unhealthy';
            modelStatus.style.color = '#f45c43';
        }
    } catch (error) {
        modelStatus.textContent = '❌ Offline';
        modelStatus.style.color = '#f45c43';
    }
}

// Get model info
async function getModelInfo() {
    try {
        const response = await fetch(`${API_BASE}/model-info`);
        const data = await response.json();

        const arch = data.architecture.join(' → ');
        modelArch.textContent = `${data.input_features} → ${arch} → ${data.output_classes}`;
    } catch (error) {
        modelArch.textContent = 'N/A';
    }
}

// Make prediction
predictBtn.addEventListener('click', async () => {
    try {
        // Hide previous results
        resultContainer.querySelector('.empty-state').style.display = 'none';
        predictionResult.style.display = 'none';
        errorContainer.style.display = 'none';
        loadingSpinner.style.display = 'block';

        // Parse features
        let features;
        if (jsonBtn.classList.contains('active')) {
            features = JSON.parse(featuresJson.value);
        } else {
            features = featuresCsv.value.split(',').map(v => parseFloat(v.trim()));
        }

        // Validate features
        if (!Array.isArray(features) || features.length !== 98) {
            throw new Error(`Expected 98 features, got ${features.length}`);
        }

        if (features.some(isNaN)) {
            throw new Error('All features must be valid numbers');
        }

        // Make API request
        const response = await fetch(`${API_BASE}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ features }),
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || 'Prediction failed');
        }

        // Display results
        displayPrediction(data);

    } catch (error) {
        console.error('Error:', error);
        showError(error.message);
    } finally {
        loadingSpinner.style.display = 'none';
    }
});

function displayPrediction(data) {
    // Show signal badge
    const signalBadge = document.getElementById('signalBadge');
    const signalText = document.getElementById('signalText');

    signalText.textContent = data.signal;
    signalBadge.className = 'signal-badge ' + data.signal.toLowerCase();

    // Update confidence meter
    const confidencePercent = (data.confidence * 100).toFixed(2);
    document.getElementById('confidenceBar').style.width = confidencePercent + '%';
    document.getElementById('confidenceText').textContent = `${confidencePercent}% Confident`;

    // Update probabilities
    const buyPercent = (data.buy_probability * 100).toFixed(2);
    const sellPercent = (data.sell_probability * 100).toFixed(2);

    document.getElementById('buyProb').textContent = buyPercent + '%';
    document.getElementById('buyBar').style.width = buyPercent + '%';

    document.getElementById('sellProb').textContent = sellPercent + '%';
    document.getElementById('sellBar').style.width = sellPercent + '%';

    // Show prediction result
    predictionResult.style.display = 'block';
}

function showError(message) {
    errorContainer.style.display = 'block';
    document.getElementById('errorMessage').textContent = message;
}

// Initialize on page load
checkHealth();
getModelInfo();
setInterval(checkHealth, 30000); // Check health every 30 seconds
