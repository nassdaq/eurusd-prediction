# EUR/USD AI Prediction System

A complete machine learning system for predicting EUR/USD trading signals built with Rust and the Burn ML framework.

## 🎯 Features

- **Deep Learning Model**: Multi-layer perceptron (MLP) with 98 input features
- **High Performance**: Built with Rust for maximum speed and efficiency
- **REST API**: Full-featured API server with CORS support
- **Modern Frontend**: Beautiful web interface for making predictions
- **CLI Tools**: Command-line interface for training, evaluation, and predictions

## 📊 Model Performance

- **Training Accuracy**: 78.53%
- **Validation Accuracy**: 69.60%
- **Test Accuracy**: 62.85%
- **F1 Score**: 0.6224

## 🏗️ Architecture

### Neural Network
- Input: 98 features (96 technical indicators + hour + dayOfWeek)
- Hidden Layers: 128 → 64 → 32 neurons with ReLU activation
- Dropout: 30% and 20% to prevent overfitting
- Output: 2 classes (BUY/SELL) with Softmax

### Technical Stack
- **Language**: Rust 🦀
- **ML Framework**: Burn 0.19
- **Backend**: NdArray (CPU-optimized)
- **Web Framework**: Axum
- **Frontend**: Vanilla HTML/CSS/JavaScript

## 📚 Documentation

This project includes comprehensive documentation for learning machine learning and model development:

- **[TRAINING_GUIDE.md](TRAINING_GUIDE.md)** - Complete guide to ML concepts, model training, and development
  - Understand neural networks and how they work
  - Learn data preprocessing and normalization
  - Deep dive into the training process
  - Explore advanced topics and optimization

- **[QUICK_START.md](QUICK_START.md)** - Hands-on quick reference guide
  - Get started in 5 minutes
  - Common commands and examples
  - API usage with Python and JavaScript
  - Troubleshooting tips

Perfect for beginners wanting to learn machine learning from scratch!

## 🚀 Quick Start

### Prerequisites

- Rust 1.70+ ([Install Rust](https://rustup.rs/))
- 4479 records of EUR/USD 4-hour data (included: `dataset01_eurusd4h.csv`)

### Installation

```bash
# Clone the repository
cd eurusd-prediction

# The model is already trained! Check the models/ directory
ls models/
# Output: config.json  model.bin
```

## 💻 Usage

### 1. Train a New Model (Optional)

The model is already trained, but if you want to retrain:

```bash
cargo run --bin eurusd-cli --release -- train --data dataset01_eurusd4h.csv --output models
```

Training takes about 5-10 minutes on a modern CPU.

### 2. Make a Single Prediction (CLI)

```bash
cargo run --bin eurusd-cli --release -- predict --model models --features "28.9,31.07,40.01,40.51,39.95,41.98,13.53,29.27,46.8,43.52,41.03,36.07,-0.0005,-0.00045,-0.00015,-0.00015,-0.00018,-0.00013,-0.00037,-0.00034,-0.00022,-0.00022,-0.00024,-0.00022,-0.0003,-0.00028,-0.00022,-0.00022,-0.00023,-0.00022,-1.3362,-0.00022,-0.00019,-0.00019,-0.00019,-0.00019,0.00189,0.00168,0.00158,0.00163,0.00166,0.00169,99.68,99.7,100.08,100.11,100.06,100.11,-0.1,-0.08,0.36,0.37,0.33,0.43,-225.44,-170.11,-33.39,-44.71,-33.96,-4.36,-1.58,-2.74,-0.31,0.55,0.16,0.17,-0.00187,-0.00164,-0.00142,-0.00146,-0.00151,-0.00154,-0.00385,-0.00412,-0.00119,-0.00242,-0.00121,-0.00089,-0.00277,0.00121,0.0013,0.00104,-0.00023,-0.00015,-100,-92.3,-74.34,-68.07,-65.93,-56.09,1.3132,1.3132,1.3132,1.3132,1.3132,1.3132,0,1"
```

### 3. Start the API Server & Web Interface

```bash
cargo run --bin eurusd-server --features server --release
```

The server will start on `http://localhost:3000`

**Available Endpoints:**
- `GET /health` - Health check
- `GET /model-info` - Model architecture information
- `POST /predict` - Make a prediction
- `GET /` - Web interface

### 4. Use the Web Interface

1. Open your browser to `http://localhost:3000`
2. Click "Load Sample Data" to populate the form
3. Click "Get Prediction" to see the results

The interface shows:
- Trading signal (BUY/SELL)
- Confidence percentage
- Probability breakdown
- Visual indicators

## 📡 API Usage

### Make a Prediction

```bash
curl -X POST http://localhost:3000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": [28.9, 31.07, 40.01, ..., 0, 1]
  }'
```

**Response:**
```json
{
  "signal": "BUY",
  "signal_value": 1,
  "confidence": 0.8732,
  "buy_probability": 0.8732,
  "sell_probability": 0.1268
}
```

### Get Model Info

```bash
curl http://localhost:3000/model-info
```

**Response:**
```json
{
  "input_features": 98,
  "output_classes": 2,
  "architecture": [128, 64, 32]
}
```

## 📁 Project Structure

```
eurusd-prediction/
├── Cargo.toml                   # Project dependencies
├── README.md                    # This file
├── dataset01_eurusd4h.csv      # Training data (4479 records)
├── models/                      # Trained model files
│   ├── model.bin               # Model weights
│   └── config.json             # Model configuration
├── frontend/                    # Web interface
│   ├── index.html              # Main HTML page
│   ├── styles.css              # Styling
│   └── app.js                  # JavaScript logic
└── src/
    ├── main.rs                 # CLI application
    ├── server.rs               # API server
    ├── config.rs               # Configuration structs
    ├── data.rs                 # Data loading & preprocessing
    ├── model.rs                # Neural network architecture
    ├── training.rs             # Training logic
    └── inference.rs            # Prediction logic
```

## 🎓 Input Features

The model requires 98 features:

1. **RSI Indicators** (6): Relative Strength Index over multiple periods
2. **Stochastic Oscillators** (6): Momentum indicators
3. **EMA Slopes** (24): Exponential Moving Average slopes (20, 50, 100, 200 periods)
4. **Standard Deviation** (6): Price volatility measures
5. **Momentum** (6): Rate of price change
6. **Bollinger Bands** (6): Volatility bands
7. **CCI** (6): Commodity Channel Index
8. **Force Index** (6): Price and volume momentum
9. **MACD** (6): Moving Average Convergence Divergence
10. **Bears/Bulls Power** (12): Buyer vs seller strength
11. **Williams %R** (6): Momentum oscillator
12. **Close Prices** (6): Historical closing prices
13. **Time Features** (2): Hour of day (0-23) and Day of week (1-7)

## 🔧 Advanced Usage

### Evaluate Model Performance

```bash
cargo run --bin eurusd-cli --release -- evaluate --model models --data dataset01_eurusd4h.csv
```

### Custom Port for API Server

```bash
cargo run --bin eurusd-server --features server --release -- models 8080
```

## ⚠️ Disclaimer

**This project is for educational purposes only.**

- This is NOT financial advice
- Do NOT use this for actual trading without proper risk management
- Past performance does not guarantee future results
- Forex trading involves significant risk

## 📝 Training Details

- **Dataset Size**: 4,479 records
- **Training Set**: 70% (3,135 records)
- **Validation Set**: 15% (671 records)
- **Test Set**: 15% (673 records)
- **Epochs**: 100
- **Batch Size**: 32
- **Optimizer**: Adam (learning rate: 0.001)
- **Loss Function**: Cross-Entropy
- **Training Time**: ~5-10 minutes on modern CPU

## 🤝 Contributing

This is a learning project, but suggestions and improvements are welcome!

## 📄 License

MIT License - Feel free to use this for learning purposes.

## 🙏 Acknowledgments

- Built with [Burn](https://github.com/burn-rs/burn) - Rust ML framework
- Powered by [Axum](https://github.com/tokio-rs/axum) - Rust web framework
- Data preprocessing inspired by common forex technical analysis

---

**Made with 🦀 Rust and ❤️ for Machine Learning**
