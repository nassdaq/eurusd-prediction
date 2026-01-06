# EUR/USD Prediction Model - Complete Training & Development Guide

## Table of Contents

1. [Introduction](#introduction)
2. [Project Overview](#project-overview)
3. [Understanding the Data](#understanding-the-data)
4. [Model Architecture](#model-architecture)
5. [Data Preprocessing](#data-preprocessing)
6. [Training Process](#training-process)
7. [Making Predictions](#making-predictions)
8. [API Server Usage](#api-server-usage)
9. [Getting Started Tutorial](#getting-started-tutorial)
10. [Advanced Topics](#advanced-topics)
11. [Troubleshooting](#troubleshooting)

---

## Introduction

This guide provides a comprehensive introduction to machine learning model training and development using the EUR/USD forex prediction system. The project demonstrates:

- **Binary classification** for trading signals (BUY vs SELL)
- **Deep neural networks** using the Burn ML framework
- **Time series analysis** with technical indicators
- **Production deployment** with REST API

### What You'll Learn

- How to prepare and normalize financial data
- Building neural networks from scratch
- Training models with backpropagation
- Evaluating model performance
- Deploying models as web services

---

## Project Overview

### Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| ML Framework | [Burn](https://burn.dev/) | Neural network training & inference |
| Backend | Rust | High-performance computation |
| Web Server | Axum | REST API for predictions |
| Frontend | Vanilla JS | Interactive prediction UI |
| Data Processing | CSV | Historical forex data |

### Project Structure

```
eurusd-prediction/
├── src/
│   ├── main.rs          # CLI interface (train, predict, evaluate)
│   ├── server.rs        # REST API server
│   ├── model.rs         # Neural network architecture
│   ├── training.rs      # Training loop and metrics
│   ├── data.rs          # Dataset loading and preprocessing
│   ├── config.rs        # Configuration structures
│   └── inference.rs     # Prediction logic
├── frontend/
│   ├── index.html       # Web UI
│   ├── app.js           # Frontend logic
│   └── styles.css       # Styling
├── models/              # Saved model files
├── dataset01_eurusd4h.csv  # Training data
└── Cargo.toml          # Project dependencies
```

---

## Understanding the Data

### Dataset Format

The training data is stored in CSV format with **98 features** per record:

**File**: `dataset01_eurusd4h.csv`

### Feature Categories

#### 1. RSI (Relative Strength Index) - 6 features
```
rsi1, rsi2, rsi3, rsi4, rsi5, rsi6
```
- Momentum oscillator (0-100 range)
- Indicates overbought (>70) or oversold (<30) conditions
- 6 different timeframes for multi-scale analysis

#### 2. Stochastic Oscillator - 6 features
```
stoch1, stoch2, stoch3, stoch4, stoch5, stoch6
```
- Momentum indicator comparing closing price to price range
- Values between 0-100
- Multiple timeframes

#### 3. EMA Slopes (Exponential Moving Averages) - 24 features
```
ema20Slope1-6, ema50Slope1-6, ema100Slope1-6, ema200Slope1-6
```
- Rate of change of EMAs (20, 50, 100, 200 periods)
- Positive slope = uptrend, Negative slope = downtrend
- Different timeframes capture short to long-term trends

#### 4. Standard Deviation - 6 features
```
std1, std2, std3, std4, std5, std6
```
- Measures price volatility
- Higher values indicate more volatile markets

#### 5. Momentum - 6 features
```
mom1, mom2, mom3, mom4, mom5, mom6
```
- Rate of price change over time
- Positive = upward momentum, Negative = downward momentum

#### 6. Bollinger Bands - 6 features
```
BB_up_percen1-6
```
- Price position relative to upper Bollinger Band
- Shows if price is near resistance levels

#### 7. CCI (Commodity Channel Index) - 6 features
```
cci1, cci2, cci3, cci4, cci5, cci6
```
- Identifies cyclical trends
- Typically ranges from -100 to +100

#### 8. Force Index - 6 features
```
force1, force2, force3, force4, force5, force6
```
- Combines price and volume
- Measures buying/selling pressure

#### 9. MACD (Moving Average Convergence Divergence) - 6 features
```
macd1, macd2, macd3, macd4, macd5, macd6
```
- Trend-following momentum indicator
- Shows relationship between two moving averages

#### 10. Bears/Bulls Power - 12 features
```
bearsPower1-6, bullsPower1-6
```
- Measures strength of buyers (bulls) vs sellers (bears)
- Positive = bulls winning, Negative = bears winning

#### 11. WPR (Williams Percent Range) - 6 features
```
WPR1, WPR2, WPR3, WPR4, WPR5, WPR6
```
- Momentum indicator (0 to -100)
- Similar to Stochastic Oscillator

#### 12. Close Prices - 6 features
```
close1, close2, close3, close4, close5, close6
```
- Recent closing prices
- Captures recent price action

#### 13. Time Features - 2 features
```
hour, dayOfWeek
```
- **hour**: Hour of the day (0-23)
- **dayOfWeek**: Day of week (0-6)
- Captures temporal patterns in trading

#### 14. Label - 1 feature
```
tipo
```
- **0** = SELL signal
- **1** = BUY signal
- This is what the model learns to predict

### Example Record

```csv
rsi1,rsi2,rsi3,...,hour,dayOfWeek,tipo
28.9,31.07,40.01,...,14,2,1
```

This record says: "Given these 98 technical indicators, the correct trading decision is BUY (tipo=1)"

---

## Model Architecture

### Neural Network Design

The model is a **feedforward neural network** (also called Multi-Layer Perceptron).

**Location**: `src/model.rs`

```
Input Layer (98 features)
         ↓
   Hidden Layer 1 (128 neurons)
   + ReLU Activation
   + Dropout (30%)
         ↓
   Hidden Layer 2 (64 neurons)
   + ReLU Activation
   + Dropout (20%)
         ↓
   Hidden Layer 3 (32 neurons)
   + ReLU Activation
         ↓
   Output Layer (2 neurons)
   + Softmax Activation
         ↓
   [Sell Probability, Buy Probability]
```

### Layer-by-Layer Explanation

#### 1. Input Layer
```rust
input_size: 98
```
- Receives all 98 normalized features
- Each feature is a number (floating point)

#### 2. First Hidden Layer (fc1)
```rust
fc1: Linear<B> (98 → 128)
```
- **Linear transformation**: Multiplies input by weight matrix
- **128 neurons**: Can learn 128 different patterns
- **ReLU activation**: `max(0, x)` - introduces non-linearity
- **Dropout (30%)**: Randomly drops 30% of neurons during training to prevent overfitting

**What it learns**: Low-level patterns like "high RSI + rising EMA"

#### 3. Second Hidden Layer (fc2)
```rust
fc2: Linear<B> (128 → 64)
```
- Takes 128 features from previous layer
- Compresses to 64 neurons
- ReLU + Dropout (20%)

**What it learns**: Mid-level patterns like "multiple bullish indicators aligning"

#### 4. Third Hidden Layer (fc3)
```rust
fc3: Linear<B> (64 → 32)
```
- Further compresses to 32 neurons
- ReLU activation (no dropout here)

**What it learns**: High-level trading patterns and strategies

#### 5. Output Layer (fc4)
```rust
fc4: Linear<B> (32 → 2)
```
- Produces 2 values: one for SELL, one for BUY
- **Softmax activation**: Converts to probabilities that sum to 1.0
- Output: `[P(Sell), P(Buy)]`

### Why This Architecture?

1. **Progressively Smaller Layers** (128→64→32)
   - Forces model to compress and extract important features
   - Prevents memorization of training data

2. **Dropout Layers**
   - Prevents overfitting by randomly disabling neurons
   - Forces redundant learning paths

3. **ReLU Activation**
   - Allows modeling complex non-linear relationships
   - Faster to train than sigmoid/tanh

4. **Softmax Output**
   - Produces valid probabilities
   - Interpretable: "65% confidence BUY, 35% SELL"

---

## Data Preprocessing

### Why Normalize Data?

Neural networks work best when features have similar scales. Without normalization:

```
close1 = 1.3132    (small values)
cci1 = -225.44     (large negative values)
rsi1 = 28.9        (0-100 range)
```

This causes training instability. After normalization, all features are centered around 0 with similar variance.

### Normalization Process

**Location**: `src/data.rs`, lines 297-326

#### Step 1: Compute Statistics

```rust
// For each feature:
mean = sum(all_values) / count
std = sqrt(sum((value - mean)²) / count)
```

#### Step 2: Z-Score Normalization

```rust
normalized_value = (value - mean) / std
```

**Example**:
```
Original RSI: 28.9
Mean RSI: 50.0
Std RSI: 15.0

Normalized = (28.9 - 50.0) / 15.0 = -1.4067
```

#### Step 3: Apply to All Records

The normalization statistics are computed on the training set and applied to all splits (train/val/test) to prevent data leakage.

### Data Splitting

**Location**: `src/data.rs`, lines 449-488

```rust
train_split: 0.70  // 70% for training
val_split: 0.15    // 15% for validation
test_split: 0.15   // 15% for final testing
```

**Why 3 splits?**

1. **Training Set**: Model learns from this
2. **Validation Set**: Used to tune hyperparameters and select best model
3. **Test Set**: Final evaluation - never seen during training

### Shuffling

**Location**: `src/data.rs`, line 94

```rust
dataset.shuffle(42);  // Fixed seed for reproducibility
```

Randomizes order to prevent temporal bias in training.

---

## Training Process

### Overview

Training is an iterative process where the model gradually learns to make better predictions.

**Location**: `src/training.rs`

### Key Concepts

#### 1. Forward Pass

```
Input features → Neural network → Predictions
```

The model makes predictions for a batch of examples.

#### 2. Loss Calculation

```rust
CrossEntropyLoss(predictions, true_labels)
```

Measures how wrong the predictions are:
- **Low loss**: Predictions close to true labels
- **High loss**: Predictions far from true labels

#### 3. Backward Pass (Backpropagation)

```rust
let grads = loss.backward()
```

Calculates how to adjust each weight to reduce loss.

#### 4. Weight Update

```rust
model = optimizer.step(learning_rate, model, grads)
```

Updates model weights in the direction that reduces loss.

### Training Loop

**Location**: `src/training.rs`, lines 108-146

```rust
for epoch in 1..=100 {
    // 1. Training phase
    for batch in train_data {
        predictions = model.forward(batch)
        loss = compute_loss(predictions, labels)
        gradients = loss.backward()
        model = optimizer.step(gradients)
    }

    // 2. Validation phase
    val_metrics = evaluate(model, val_data)

    // 3. Save best model
    if val_metrics.accuracy > best_accuracy {
        save_model(model)
    }
}
```

### Optimization Algorithm: Adam

**Location**: `src/training.rs`, line 114

```rust
let mut optim = AdamConfig::new().init();
```

**Adam** (Adaptive Moment Estimation):
- Adapts learning rate for each parameter
- Uses momentum for faster convergence
- Industry standard for deep learning

### Hyperparameters

**Location**: `src/config.rs`, lines 33-44

```rust
epochs: 100          // How many times to see full dataset
batch_size: 32       // How many examples per update
learning_rate: 0.001 // Step size for weight updates
```

**Epochs**: More epochs = more learning (but risk overfitting)
**Batch Size**: Larger = faster but needs more memory
**Learning Rate**: Larger = faster learning but less stable

### Metrics Tracking

**Location**: `src/training.rs`, lines 38-87

#### Accuracy
```
accuracy = correct_predictions / total_predictions
```

#### Precision
```
precision = true_positives / (true_positives + false_positives)
```
"Of all BUY predictions, how many were correct?"

#### Recall
```
recall = true_positives / (true_positives + false_negatives)
```
"Of all actual BUY signals, how many did we catch?"

#### F1 Score
```
f1 = 2 × (precision × recall) / (precision + recall)
```
Harmonic mean of precision and recall.

### Training Output Example

```
Epoch 1/100 - Train Loss: 0.6931, Train Acc: 0.5234, Val Acc: 0.5156, Val F1: 0.4892
Epoch 2/100 - Train Loss: 0.6523, Train Acc: 0.6012, Val Acc: 0.5923, Val F1: 0.5734
...
Epoch 47/100 - Train Loss: 0.4234, Train Acc: 0.8123, Val Acc: 0.7456, Val F1: 0.7289
  New best model! Val Accuracy: 0.7456
...
```

---

## Making Predictions

### Inference Process

**Location**: `src/inference.rs`

#### Step 1: Load Trained Model

```rust
let predictor = Predictor::load(
    "models/model.bin",      // Trained weights
    "models/config.json",    // Model architecture + normalization stats
    device
)?;
```

#### Step 2: Prepare Input

```rust
// Raw features (98 values)
let features = vec![
    28.9,    // rsi1
    31.07,   // rsi2
    ...
    14.0,    // hour
    2.0      // dayOfWeek
];

// Model automatically normalizes using saved statistics
```

#### Step 3: Make Prediction

```rust
let result = predictor.predict(features)?;

println!("Signal: {}", result.signal);           // 0 or 1
println!("Confidence: {:.2}%", result.confidence * 100.0);
println!("Buy Prob: {:.2}%", result.buy_prob * 100.0);
println!("Sell Prob: {:.2}%", result.sell_prob * 100.0);
```

#### Example Output

```
Signal: BUY (confidence: 73.45%) | Buy: 73.45%, Sell: 26.55%
```

### Interpreting Predictions

| Buy Probability | Interpretation | Action |
|----------------|----------------|--------|
| > 70% | Strong buy signal | Consider entering long position |
| 50-70% | Weak buy signal | Use caution, check other indicators |
| < 50% | Sell signal | Consider entering short position |

**Confidence**: The probability of the predicted class. Higher = more certain.

---

## API Server Usage

### Starting the Server

```bash
cargo run --bin eurusd-server --features server --release
```

**Output**:
```
EUR/USD Prediction API Server
==============================
API running at: http://localhost:3000
Health check: http://localhost:3000/health
Prediction endpoint: POST http://localhost:3000/predict
Model info: http://localhost:3000/model-info
Frontend: http://localhost:3000/
```

### API Endpoints

#### 1. Health Check

**GET** `/health`

```bash
curl http://localhost:3000/health
```

**Response**:
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

#### 2. Model Information

**GET** `/model-info`

```bash
curl http://localhost:3000/model-info
```

**Response**:
```json
{
  "input_features": 98,
  "output_classes": 2,
  "architecture": [128, 64, 32]
}
```

#### 3. Make Prediction

**POST** `/predict`

**Request**:
```bash
curl -X POST http://localhost:3000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": [
      28.9, 31.07, 40.01, ..., 14, 2
    ]
  }'
```

**Response**:
```json
{
  "signal": "BUY",
  "signal_value": 1,
  "confidence": 0.7345,
  "buy_probability": 0.7345,
  "sell_probability": 0.2655
}
```

### Frontend UI

Access the web interface at `http://localhost:3000/`

Features:
- JSON or CSV input
- Sample data loader
- Real-time predictions
- Model status monitoring

---

## Getting Started Tutorial

### Prerequisites

1. **Install Rust** (1.70+)
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   ```

2. **Clone the repository**
   ```bash
   cd /path/to/eurusd-prediction
   ```

3. **Verify dataset exists**
   ```bash
   ls dataset01_eurusd4h.csv
   ```

### Step 1: Train Your First Model

```bash
cargo run --bin eurusd-cli -- train \
  --data dataset01_eurusd4h.csv \
  --output models
```

**What happens**:
1. Loads CSV dataset
2. Computes normalization statistics
3. Splits into train/val/test sets (70/15/15)
4. Trains for 100 epochs
5. Saves best model to `models/`

**Expected output**:
```
Loading dataset from dataset01_eurusd4h.csv...
Loaded 6789 records from dataset01_eurusd4h.csv
Normalizing data...
Shuffling data...
Split dataset: train=4752, val=1018, test=1019
Creating model...
Starting training...
Epochs: 100
Batch size: 32
Learning rate: 0.001

Epoch 1/100 - Train Loss: 0.6931, Train Acc: 0.5234, Val Acc: 0.5156, Val F1: 0.4892
...
Training completed!
Best validation accuracy: 0.7456

Evaluating on test set...
Test Metrics - Acc: 0.7423, Precision: 0.7356, Recall: 0.7489, F1: 0.7422

Model saved successfully!
```

**Training time**: ~5-10 minutes on CPU

### Step 2: Make a Prediction

```bash
cargo run --bin eurusd-cli -- predict \
  --model models \
  --features "28.9,31.07,40.01,40.51,39.95,41.98,13.53,29.27,46.8,43.52,41.03,36.07,-0.0005,-0.00045,-0.00015,-0.00015,-0.00018,-0.00013,-0.00037,-0.00034,-0.00022,-0.00022,-0.00024,-0.00022,-0.0003,-0.00028,-0.00022,-0.00022,-0.00023,-0.00022,-1.3362,-0.00022,-0.00019,-0.00019,-0.00019,-0.00019,0.00189,0.00168,0.00158,0.00163,0.00166,0.00169,99.68,99.7,100.08,100.11,100.06,100.11,-0.1,-0.08,0.36,0.37,0.33,0.43,-225.44,-170.11,-33.39,-44.71,-33.96,-4.36,-1.58,-2.74,-0.31,0.55,0.16,0.17,-0.00187,-0.00164,-0.00142,-0.00146,-0.00151,-0.00154,-0.00385,-0.00412,-0.00119,-0.00242,-0.00121,-0.00089,-0.00277,0.00121,0.0013,0.00104,-0.00023,-0.00015,-100,-92.3,-74.34,-68.07,-65.93,-56.09,1.3132,1.3132,1.3132,1.3132,1.3132,1.3132,14,2"
```

**Output**:
```
Loading model from models...
Making prediction...

Prediction Result:
Signal: BUY (confidence: 73.45%) | Buy: 73.45%, Sell: 26.55%
```

### Step 3: Evaluate on Test Set

```bash
cargo run --bin eurusd-cli -- evaluate \
  --model models \
  --data dataset01_eurusd4h.csv
```

**Output**:
```
Loading model from models...
Loading dataset from dataset01_eurusd4h.csv...
Evaluating model...

Evaluation Results:
  Accuracy:  0.7423 (74.23%)
  Precision: 0.7356 (73.56%)
  Recall:    0.7489 (74.89%)
  F1 Score:  0.7422 (74.22%)
```

### Step 4: Start the API Server

```bash
cargo run --bin eurusd-server --features server --release
```

Open `http://localhost:3000/` in your browser to use the web interface.

---

## Advanced Topics

### Customizing the Model

#### Change Architecture

Edit `src/config.rs`:

```rust
ModelConfig {
    input_size: 98,
    hidden_sizes: vec![256, 128, 64],  // Deeper network
    output_size: 2,
    dropout_rates: vec![0.4, 0.3],     // More regularization
}
```

#### Adjust Training

```rust
TrainingConfig {
    epochs: 200,           // Train longer
    batch_size: 64,        // Larger batches
    learning_rate: 0.0005, // Smaller steps
    ...
}
```

### Hyperparameter Tuning

**Goal**: Find the best configuration for your specific dataset.

#### Learning Rate

| Value | Effect |
|-------|--------|
| 0.0001 | Very slow learning, more stable |
| 0.001 | Standard choice (default) |
| 0.01 | Faster learning, less stable |

**Tip**: Start with 0.001, reduce if training is unstable.

#### Batch Size

| Value | Effect |
|-------|--------|
| 16 | More updates, noisier gradients |
| 32 | Good balance (default) |
| 64-128 | Faster training, needs more memory |

**Tip**: Increase if you have more RAM.

#### Dropout Rate

| Value | Effect |
|-------|--------|
| 0.1-0.2 | Light regularization |
| 0.3-0.4 | Medium regularization (default) |
| 0.5+ | Heavy regularization, slower learning |

**Tip**: Increase if overfitting (train acc >> val acc).

### Adding New Features

#### Step 1: Update CSV

Add new columns to `dataset01_eurusd4h.csv`:

```csv
rsi1,rsi2,...,volume,atr,tipo
```

#### Step 2: Update Record Structure

In `src/data.rs`:

```rust
#[derive(Debug, Clone, Deserialize)]
pub struct EurusdRecord {
    // ... existing fields ...
    pub volume: f64,
    pub atr: f64,  // Average True Range
}
```

#### Step 3: Update Feature Vector

```rust
pub fn to_features(&self) -> Vec<f64> {
    vec![
        // ... existing features ...
        self.volume,
        self.atr,
    ]
}
```

#### Step 4: Update Input Size

In `src/config.rs`:

```rust
input_size: 100,  // Was 98, now 100
```

#### Step 5: Retrain

```bash
cargo run --bin eurusd-cli -- train --data dataset01_eurusd4h.csv
```

### Preventing Overfitting

**Signs of overfitting**:
- Training accuracy keeps improving
- Validation accuracy plateaus or decreases
- Large gap between train and validation metrics

**Solutions**:

1. **Increase Dropout**
   ```rust
   dropout_rates: vec![0.4, 0.3]  // From [0.3, 0.2]
   ```

2. **Reduce Model Size**
   ```rust
   hidden_sizes: vec![64, 32, 16]  // Smaller network
   ```

3. **Get More Data**
   - Add more historical records
   - Use data augmentation

4. **Early Stopping**
   - Already implemented: saves best validation model
   - Training stops if no improvement

### Model Performance Optimization

#### 1. Use Release Mode

```bash
cargo build --release
./target/release/eurusd-cli train --data dataset01_eurusd4h.csv
```

**Speedup**: 10-50x faster than debug mode

#### 2. Batch Prediction

For multiple predictions:

```rust
let batch_results = predictor.predict_batch(vec![
    features1,
    features2,
    features3,
])?;
```

#### 3. Caching

The server loads the model once and reuses it for all requests.

### Understanding Model Limitations

1. **Not Financial Advice**
   - Model learns patterns, doesn't understand fundamentals
   - Past performance ≠ future results

2. **Data Quality**
   - Model is only as good as training data
   - Garbage in = Garbage out

3. **Market Changes**
   - Market conditions evolve
   - Retrain periodically with new data

4. **Risk Management**
   - Use stop-losses
   - Don't trade with confidence < 60%
   - Consider other indicators

---

## Troubleshooting

### Common Issues

#### 1. Model File Not Found

```
Error: Model file not found: models/model.bin
```

**Solution**: Train a model first
```bash
cargo run --bin eurusd-cli -- train
```

#### 2. Feature Count Mismatch

```
Error: Expected 98 features, got 95
```

**Solution**: Check your input has exactly 98 values
- 96 technical indicators
- 1 hour
- 1 dayOfWeek

#### 3. Port Already in Use

```
Error: Address already in use (os error 48)
```

**Solution**: Kill existing server or use different port
```bash
# Kill process on port 3000
lsof -ti:3000 | xargs kill -9

# Or use different port
cargo run --bin eurusd-server -- models 3001
```

#### 4. Out of Memory

```
Error: cannot allocate memory
```

**Solution**: Reduce batch size in `src/config.rs`
```rust
batch_size: 16,  // Was 32
```

#### 5. Slow Training

**Solution**: Use release mode
```bash
cargo build --release
./target/release/eurusd-cli train
```

#### 6. NaN Loss During Training

```
Epoch 5/100 - Train Loss: NaN
```

**Causes**:
- Learning rate too high
- Exploding gradients

**Solution**: Lower learning rate
```rust
learning_rate: 0.0001,  // Was 0.001
```

### Getting Help

1. Check logs for error details
2. Verify data format matches expected schema
3. Ensure all dependencies are up to date:
   ```bash
   cargo update
   ```
4. Try training with default configuration first

---

## Next Steps

### Beginner Path

1. Train model with default settings
2. Make predictions via CLI
3. Start API server and use web UI
4. Understand metrics and interpret results

### Intermediate Path

1. Experiment with hyperparameters
2. Add new technical indicators
3. Implement cross-validation
4. Visualize training curves

### Advanced Path

1. Try different architectures (LSTM, Transformers)
2. Implement ensemble methods
3. Add backtesting framework
4. Deploy to cloud with Docker

---

## Glossary

- **Epoch**: One complete pass through the training dataset
- **Batch**: Subset of data processed together
- **Loss**: Measure of prediction error
- **Gradient**: Direction to adjust weights
- **Overfitting**: Model memorizes training data, performs poorly on new data
- **Dropout**: Randomly disables neurons to prevent overfitting
- **Softmax**: Converts logits to probabilities
- **Cross-entropy**: Loss function for classification
- **Backpropagation**: Algorithm to compute gradients
- **Learning Rate**: Step size for weight updates
- **Momentum**: Uses previous gradients to accelerate learning
- **ReLU**: Activation function: max(0, x)
- **Normalization**: Scaling features to similar ranges

---

## Resources

### Learning Resources

- [Burn ML Framework](https://burn.dev/)
- [Neural Networks Explained](https://www.youtube.com/watch?v=aircAruvnKk)
- [Deep Learning Book](https://www.deeplearningbook.org/)
- [Technical Analysis Basics](https://www.investopedia.com/technical-analysis-4689657)

### Documentation

- [Rust Programming Language](https://doc.rust-lang.org/book/)
- [Axum Web Framework](https://docs.rs/axum/latest/axum/)
- [Serde for Serialization](https://serde.rs/)

---

## Conclusion

You now have a comprehensive understanding of:

1. How the EUR/USD prediction model works
2. The neural network architecture
3. Data preprocessing and normalization
4. The training process and optimization
5. Making predictions and interpreting results
6. Deploying models as web services

**Remember**: Machine learning is iterative. Start simple, experiment, measure results, and gradually improve.

Happy training!
