# EUR/USD Prediction - Quick Start Guide

A practical, hands-on guide to get you started in 5 minutes.

---

## Prerequisites

```bash
# Verify Rust installation
rustc --version  # Should show 1.70+

# Navigate to project
cd /path/to/eurusd-prediction

# Verify dataset exists
ls -lh dataset01_eurusd4h.csv
```

---

## 1. Train a Model (5 minutes)

```bash
# Train with default settings
cargo run --bin eurusd-cli -- train

# Or specify custom paths
cargo run --bin eurusd-cli -- train \
  --data dataset01_eurusd4h.csv \
  --output my_models
```

**What you'll see:**
```
Loading dataset from dataset01_eurusd4h.csv...
Loaded 6789 records
Normalizing data...
Split dataset: train=4752, val=1018, test=1019

Epoch 1/100 - Train Loss: 0.6931, Train Acc: 0.5234, Val Acc: 0.5156
Epoch 2/100 - Train Loss: 0.6523, Train Acc: 0.6012, Val Acc: 0.5923
...
Epoch 47/100 - Train Loss: 0.4234, Train Acc: 0.8123, Val Acc: 0.7456
  New best model! Val Accuracy: 0.7456
...

Training completed!
Test Metrics - Acc: 0.7423, Precision: 0.7356, Recall: 0.7489
```

**Output files:**
- `models/model.bin` - Trained model weights
- `models/config.json` - Model config + normalization stats

---

## 2. Make Predictions

### CLI Prediction

```bash
# Using sample features
cargo run --bin eurusd-cli -- predict \
  --model models \
  --features "28.9,31.07,40.01,40.51,39.95,41.98,13.53,29.27,46.8,43.52,41.03,36.07,-0.0005,-0.00045,-0.00015,-0.00015,-0.00018,-0.00013,-0.00037,-0.00034,-0.00022,-0.00022,-0.00024,-0.00022,-0.0003,-0.00028,-0.00022,-0.00022,-0.00023,-0.00022,-1.3362,-0.00022,-0.00019,-0.00019,-0.00019,-0.00019,0.00189,0.00168,0.00158,0.00163,0.00166,0.00169,99.68,99.7,100.08,100.11,100.06,100.11,-0.1,-0.08,0.36,0.37,0.33,0.43,-225.44,-170.11,-33.39,-44.71,-33.96,-4.36,-1.58,-2.74,-0.31,0.55,0.16,0.17,-0.00187,-0.00164,-0.00142,-0.00146,-0.00151,-0.00154,-0.00385,-0.00412,-0.00119,-0.00242,-0.00121,-0.00089,-0.00277,0.00121,0.0013,0.00104,-0.00023,-0.00015,-100,-92.3,-74.34,-68.07,-65.93,-56.09,1.3132,1.3132,1.3132,1.3132,1.3132,1.3132,14,2"
```

**Output:**
```
Signal: BUY (confidence: 73.45%) | Buy: 73.45%, Sell: 26.55%
```

---

## 3. Start Web Server

```bash
# Start API server (optimized)
cargo run --bin eurusd-server --features server --release

# Or development mode (faster compile, slower runtime)
cargo run --bin eurusd-server --features server
```

**Server info:**
```
EUR/USD Prediction API Server
==============================
API running at: http://localhost:3000
Frontend: http://localhost:3000/
Health check: http://localhost:3000/health
```

**Access UI:** Open `http://localhost:3000/` in your browser

---

## 4. Use the API

### Check Health

```bash
curl http://localhost:3000/health
```

Response:
```json
{"status":"healthy","model_loaded":true}
```

### Get Model Info

```bash
curl http://localhost:3000/model-info
```

Response:
```json
{
  "input_features": 98,
  "output_classes": 2,
  "architecture": [128, 64, 32]
}
```

### Make Prediction

```bash
curl -X POST http://localhost:3000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": [
      28.9, 31.07, 40.01, 40.51, 39.95, 41.98, 13.53, 29.27, 46.8, 43.52,
      41.03, 36.07, -0.0005, -0.00045, -0.00015, -0.00015, -0.00018, -0.00013,
      -0.00037, -0.00034, -0.00022, -0.00022, -0.00024, -0.00022, -0.0003,
      -0.00028, -0.00022, -0.00022, -0.00023, -0.00022, -1.3362, -0.00022,
      -0.00019, -0.00019, -0.00019, -0.00019, 0.00189, 0.00168, 0.00158,
      0.00163, 0.00166, 0.00169, 99.68, 99.7, 100.08, 100.11, 100.06, 100.11,
      -0.1, -0.08, 0.36, 0.37, 0.33, 0.43, -225.44, -170.11, -33.39, -44.71,
      -33.96, -4.36, -1.58, -2.74, -0.31, 0.55, 0.16, 0.17, -0.00187, -0.00164,
      -0.00142, -0.00146, -0.00151, -0.00154, -0.00385, -0.00412, -0.00119,
      -0.00242, -0.00121, -0.00089, -0.00277, 0.00121, 0.0013, 0.00104,
      -0.00023, -0.00015, -100, -92.3, -74.34, -68.07, -65.93, -56.09,
      1.3132, 1.3132, 1.3132, 1.3132, 1.3132, 1.3132, 14, 2
    ]
  }'
```

Response:
```json
{
  "signal": "BUY",
  "signal_value": 1,
  "confidence": 0.7345,
  "buy_probability": 0.7345,
  "sell_probability": 0.2655
}
```

---

## 5. Evaluate Model

```bash
cargo run --bin eurusd-cli -- evaluate \
  --model models \
  --data dataset01_eurusd4h.csv
```

**Output:**
```
Evaluation Results:
  Accuracy:  0.7423 (74.23%)
  Precision: 0.7356 (73.56%)
  Recall:    0.7489 (74.89%)
  F1 Score:  0.7422 (74.22%)
```

**Interpreting metrics:**
- **Accuracy**: Overall correctness
- **Precision**: When model says BUY, how often is it right?
- **Recall**: How many actual BUY signals did we catch?
- **F1**: Balance between precision and recall

---

## Feature Vector Format

Your prediction input must have **exactly 98 features** in this order:

```
Position  | Features              | Count
----------|-----------------------|------
0-5       | RSI (6 timeframes)    | 6
6-11      | Stochastic            | 6
12-17     | EMA 20 Slope          | 6
18-23     | EMA 50 Slope          | 6
24-29     | EMA 100 Slope         | 6
30-35     | EMA 200 Slope         | 6
36-41     | Standard Deviation    | 6
42-47     | Momentum              | 6
48-53     | Bollinger Bands %     | 6
54-59     | CCI                   | 6
60-65     | Force Index           | 6
66-71     | MACD                  | 6
72-77     | Bears Power           | 6
78-83     | Bulls Power           | 6
84-89     | Williams %R           | 6
90-95     | Close Prices          | 6
96        | Hour (0-23)           | 1
97        | Day of Week (0-6)     | 1
----------|-----------------------|------
Total     |                       | 98
```

---

## Common Commands Cheat Sheet

```bash
# Build release binary (faster execution)
cargo build --release

# Train model (release mode)
./target/release/eurusd-cli train --data dataset01_eurusd4h.csv

# Predict (release mode)
./target/release/eurusd-cli predict --model models --features "..."

# Start server (release mode)
./target/release/eurusd-server

# Run tests
cargo test

# Check code
cargo check

# Format code
cargo fmt

# Lint code
cargo clippy
```

---

## Directory Structure

```
eurusd-prediction/
├── src/
│   ├── main.rs          # CLI entry point
│   ├── server.rs        # API server
│   ├── model.rs         # Neural network
│   ├── training.rs      # Training loop
│   ├── data.rs          # Dataset handling
│   ├── config.rs        # Configuration
│   └── inference.rs     # Prediction logic
├── frontend/
│   ├── index.html       # Web UI
│   ├── app.js           # Frontend JavaScript
│   └── styles.css       # Styling
├── models/              # Saved models (created after training)
│   ├── model.bin        # Model weights
│   └── config.json      # Model config
├── dataset01_eurusd4h.csv  # Training data
├── Cargo.toml           # Project dependencies
├── TRAINING_GUIDE.md    # Comprehensive guide
└── QUICK_START.md       # This file
```

---

## Configuration Files

### models/config.json

After training, this file contains:

```json
{
  "model": {
    "input_size": 98,
    "hidden_sizes": [128, 64, 32],
    "output_size": 2,
    "dropout_rates": [0.3, 0.2]
  },
  "training": {
    "epochs": 100,
    "batch_size": 32,
    "learning_rate": 0.001,
    "train_split": 0.70,
    "val_split": 0.15,
    "test_split": 0.15,
    "seed": 42
  },
  "normalization": {
    "means": [50.123, 51.456, ...],
    "stds": [15.789, 14.234, ...]
  }
}
```

---

## Customization Examples

### Change Model Architecture

Edit `src/config.rs`:

```rust
impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            input_size: 98,
            hidden_sizes: vec![256, 128, 64],  // Bigger network
            output_size: 2,
            dropout_rates: vec![0.4, 0.3],     // More dropout
        }
    }
}
```

### Adjust Training Parameters

```rust
impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            epochs: 200,           // Train longer
            batch_size: 64,        // Larger batches
            learning_rate: 0.0005, // Smaller steps
            train_split: 0.70,
            val_split: 0.15,
            test_split: 0.15,
            seed: 42,
        }
    }
}
```

---

## Troubleshooting Quick Fixes

### Problem: "Model file not found"

```bash
# Solution: Train a model first
cargo run --bin eurusd-cli -- train
```

### Problem: "Feature count mismatch"

```
Error: Expected 98 features, got 95
```

**Solution**: Count your features carefully. Must be exactly 98.

### Problem: Port 3000 already in use

```bash
# Kill process on port 3000
lsof -ti:3000 | xargs kill -9

# Or specify different port
cargo run --bin eurusd-server -- models 3001
```

### Problem: Slow training

```bash
# Use release mode (10-50x faster)
cargo build --release
./target/release/eurusd-cli train
```

### Problem: Out of memory

Edit `src/config.rs`:
```rust
batch_size: 16,  // Reduce from 32
```

### Problem: NaN loss

Edit `src/config.rs`:
```rust
learning_rate: 0.0001,  // Reduce from 0.001
```

---

## Python Integration Example

### Using Requests

```python
import requests
import json

# Prepare features
features = [
    28.9, 31.07, 40.01, ..., 14, 2  # 98 values
]

# Make prediction
response = requests.post(
    'http://localhost:3000/predict',
    json={'features': features}
)

result = response.json()
print(f"Signal: {result['signal']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Buy Probability: {result['buy_probability']:.2%}")
print(f"Sell Probability: {result['sell_probability']:.2%}")
```

### Batch Predictions

```python
import pandas as pd
import requests

# Load your data
df = pd.read_csv('my_forex_data.csv')

# Make predictions for each row
predictions = []
for _, row in df.iterrows():
    features = row.iloc[:98].tolist()  # First 98 columns

    response = requests.post(
        'http://localhost:3000/predict',
        json={'features': features}
    )

    predictions.append(response.json())

# Add predictions to dataframe
df['predicted_signal'] = [p['signal'] for p in predictions]
df['confidence'] = [p['confidence'] for p in predictions]

print(df[['predicted_signal', 'confidence']].head())
```

---

## JavaScript Integration Example

```javascript
async function predictSignal(features) {
    const response = await fetch('http://localhost:3000/predict', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({ features }),
    });

    const result = await response.json();

    console.log(`Signal: ${result.signal}`);
    console.log(`Confidence: ${(result.confidence * 100).toFixed(2)}%`);

    return result;
}

// Usage
const features = [28.9, 31.07, /* ... 98 values total */];
const prediction = await predictSignal(features);
```

---

## Performance Tips

1. **Always use --release for production**
   ```bash
   cargo build --release
   ```

2. **Increase batch size if you have RAM**
   ```rust
   batch_size: 64,  // or 128
   ```

3. **Use caching for repeated predictions**
   - Server keeps model loaded in memory
   - Each request is fast (~1-5ms)

4. **Consider model quantization** (future work)
   - Reduce model size
   - Faster inference

---

## Next Steps

1. Read `TRAINING_GUIDE.md` for deep understanding
2. Experiment with different hyperparameters
3. Try adding your own features
4. Implement backtesting
5. Deploy to production server

---

## Useful Links

- **Burn ML**: https://burn.dev/
- **Rust Book**: https://doc.rust-lang.org/book/
- **Axum Docs**: https://docs.rs/axum/
- **Technical Analysis**: https://www.investopedia.com/technical-analysis-4689657

---

## Getting Help

If you encounter issues:

1. Check error messages carefully
2. Verify data format matches requirements
3. Ensure model is trained before prediction
4. Try with default configuration first
5. Check logs for detailed errors

---

**Ready to start?** Run your first training:

```bash
cargo run --bin eurusd-cli -- train
```

Good luck!
