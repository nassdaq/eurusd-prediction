# Machine Learning Learning Path

A visual guide to understanding the EUR/USD prediction system and machine learning concepts.

---

## Overview: How Everything Fits Together

```
┌─────────────────────────────────────────────────────────────────┐
│                   EUR/USD PREDICTION SYSTEM                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. DATA COLLECTION                                            │
│  ┌──────────────────┐                                          │
│  │ Historical       │                                          │
│  │ EUR/USD data     │ ──► dataset01_eurusd4h.csv              │
│  │ (4479 records)   │                                          │
│  └──────────────────┘                                          │
│            │                                                    │
│            ▼                                                    │
│  2. FEATURE ENGINEERING                                        │
│  ┌──────────────────┐                                          │
│  │ Calculate        │                                          │
│  │ 98 indicators    │ ──► RSI, MACD, EMA, etc.                │
│  │ per record       │                                          │
│  └──────────────────┘                                          │
│            │                                                    │
│            ▼                                                    │
│  3. DATA PREPROCESSING (src/data.rs)                           │
│  ┌──────────────────┐                                          │
│  │ Normalization    │ ──► Z-score: (x - mean) / std           │
│  │ Shuffling        │ ──► Random order                         │
│  │ Splitting        │ ──► Train 70% / Val 15% / Test 15%      │
│  └──────────────────┘                                          │
│            │                                                    │
│            ▼                                                    │
│  4. MODEL ARCHITECTURE (src/model.rs)                          │
│  ┌──────────────────────────────────────────┐                 │
│  │   Input (98 features)                    │                 │
│  │        ↓                                  │                 │
│  │   Linear Layer (98 → 128)                │                 │
│  │        ↓                                  │                 │
│  │   ReLU + Dropout (30%)                   │                 │
│  │        ↓                                  │                 │
│  │   Linear Layer (128 → 64)                │                 │
│  │        ↓                                  │                 │
│  │   ReLU + Dropout (20%)                   │                 │
│  │        ↓                                  │                 │
│  │   Linear Layer (64 → 32)                 │                 │
│  │        ↓                                  │                 │
│  │   ReLU                                    │                 │
│  │        ↓                                  │                 │
│  │   Linear Layer (32 → 2)                  │                 │
│  │        ↓                                  │                 │
│  │   Softmax                                 │                 │
│  │        ↓                                  │                 │
│  │   [P(Sell), P(Buy)]                      │                 │
│  └──────────────────────────────────────────┘                 │
│            │                                                    │
│            ▼                                                    │
│  5. TRAINING LOOP (src/training.rs)                            │
│  ┌──────────────────────────────────────────┐                 │
│  │  For each epoch (100 iterations):        │                 │
│  │                                           │                 │
│  │  For each batch (32 samples):            │                 │
│  │    1. Forward Pass                       │                 │
│  │       - Input → Network → Predictions    │                 │
│  │                                           │                 │
│  │    2. Calculate Loss                     │                 │
│  │       - Compare predictions to labels    │                 │
│  │       - Cross-entropy loss function      │                 │
│  │                                           │                 │
│  │    3. Backward Pass                      │                 │
│  │       - Compute gradients                │                 │
│  │       - Backpropagation algorithm        │                 │
│  │                                           │                 │
│  │    4. Update Weights                     │                 │
│  │       - Adam optimizer                   │                 │
│  │       - Learning rate: 0.001             │                 │
│  │                                           │                 │
│  │  Validate on validation set              │                 │
│  │  Save if best model so far               │                 │
│  └──────────────────────────────────────────┘                 │
│            │                                                    │
│            ▼                                                    │
│  6. SAVE MODEL                                                 │
│  ┌──────────────────┐                                          │
│  │ models/          │                                          │
│  │  ├─ model.bin    │ ──► Trained weights                     │
│  │  └─ config.json  │ ──► Architecture + stats                │
│  └──────────────────┘                                          │
│            │                                                    │
│            ▼                                                    │
│  7. INFERENCE (src/inference.rs)                               │
│  ┌──────────────────┐                                          │
│  │ New data (98     │                                          │
│  │ features)        │ ──► Normalize → Model → Prediction      │
│  │                  │                                          │
│  └──────────────────┘                                          │
│            │                                                    │
│            ▼                                                    │
│  8. DEPLOYMENT                                                 │
│  ┌──────────────────┐     ┌──────────────────┐               │
│  │ CLI Tool         │     │ REST API Server  │               │
│  │ (src/main.rs)    │     │ (src/server.rs)  │               │
│  │                  │     │                  │               │
│  │ - Train          │     │ - GET /health    │               │
│  │ - Predict        │     │ - POST /predict  │               │
│  │ - Evaluate       │     │ - GET /model-info│               │
│  └──────────────────┘     └──────────────────┘               │
│                                    │                            │
│                                    ▼                            │
│                           ┌──────────────────┐                 │
│                           │ Web Frontend     │                 │
│                           │ (frontend/)      │                 │
│                           │                  │                 │
│                           │ - Input features │                 │
│                           │ - Get prediction │                 │
│                           │ - Display signal │                 │
│                           └──────────────────┘                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Key Machine Learning Concepts

### 1. Neural Network Layers

```
What is a layer?
├── A layer is a collection of neurons
├── Each neuron processes input and produces output
└── Layers are stacked to build deep networks

Input Layer (98 neurons)
├── Each neuron receives one feature
├── No computation, just passes data forward
└── Example: neuron[0] = RSI1 value

Hidden Layer (128 neurons)
├── Each neuron computes: output = activation(Σ(weight × input) + bias)
├── ReLU activation: max(0, x)
│   ├── If x > 0: output = x
│   └── If x ≤ 0: output = 0
└── Learns patterns in the data

Output Layer (2 neurons)
├── Neuron 0: Probability of SELL
├── Neuron 1: Probability of BUY
└── Softmax ensures probabilities sum to 1.0
```

### 2. Forward Pass (Prediction)

```
Step 1: Input Layer
  [98 features] → Layer 1

Step 2: First Hidden Layer
  Layer 1: [98] × [98×128 weights] = [128]
  Apply ReLU: [128] → [128 activated]
  Apply Dropout: Randomly set 30% to 0

Step 3: Second Hidden Layer
  Layer 2: [128] × [128×64 weights] = [64]
  Apply ReLU: [64] → [64 activated]
  Apply Dropout: Randomly set 20% to 0

Step 4: Third Hidden Layer
  Layer 3: [64] × [64×32 weights] = [32]
  Apply ReLU: [32] → [32 activated]

Step 5: Output Layer
  Layer 4: [32] × [32×2 weights] = [2]
  Apply Softmax: [2 logits] → [2 probabilities]

Result: [0.35, 0.65] = 35% SELL, 65% BUY → Predict BUY
```

### 3. Backward Pass (Learning)

```
Goal: Adjust weights to reduce prediction error

Step 1: Calculate Loss
  loss = -log(probability_of_correct_class)
  Example: True label = BUY (1)
           Predicted = [0.35, 0.65]
           Loss = -log(0.65) = 0.43

Step 2: Compute Gradients
  For each weight:
    gradient = ∂loss/∂weight  (partial derivative)

  Tells us:
    - Direction to change weight (positive or negative)
    - Magnitude of change (how much)

Step 3: Update Weights
  For each weight:
    new_weight = old_weight - learning_rate × gradient

  Example:
    old_weight = 0.5
    gradient = 0.2
    learning_rate = 0.001
    new_weight = 0.5 - (0.001 × 0.2) = 0.4998

Step 4: Repeat
  Do this for all weights in all layers
  After many iterations, weights converge to good values
```

### 4. Training Process Timeline

```
Epoch 1:
  ├── Batch 1-148: Train on training data
  │   └── Loss: 0.6931 → Accuracy: 52.34%
  ├── Validate on validation set
  │   └── Val Accuracy: 51.56%
  └── Not best model yet, continue...

Epoch 2:
  ├── Batch 1-148: Train with updated weights
  │   └── Loss: 0.6523 → Accuracy: 60.12%
  ├── Validate on validation set
  │   └── Val Accuracy: 59.23%
  └── Improved! Save as best model.

...

Epoch 47:
  ├── Batch 1-148: Train with updated weights
  │   └── Loss: 0.4234 → Accuracy: 81.23%
  ├── Validate on validation set
  │   └── Val Accuracy: 74.56%
  └── New best! Save model.

...

Epoch 100:
  ├── Training complete
  ├── Best validation accuracy: 74.56%
  └── Test on held-out test set: 74.23%
```

---

## Data Flow Diagram

### Training Phase

```
CSV File
  │
  ├─► Load Records (src/data.rs:279)
  │   └─► Vec<EurusdRecord>
  │
  ├─► Compute Statistics (src/data.rs:297)
  │   └─► NormalizationStats { means, stds }
  │
  ├─► Normalize Data (src/data.rs:328)
  │   └─► z = (x - mean) / std
  │
  ├─► Shuffle Records (src/data.rs:444)
  │   └─► Random order with seed=42
  │
  ├─► Split Dataset (src/data.rs:449)
  │   ├─► Train (70%): 3,135 records
  │   ├─► Validation (15%): 671 records
  │   └─► Test (15%): 673 records
  │
  └─► Training Loop (src/training.rs:108)
      │
      ├─► For each epoch:
      │   │
      │   ├─► Training Phase
      │   │   ├─► For each batch:
      │   │   │   ├─► Forward pass
      │   │   │   ├─► Calculate loss
      │   │   │   ├─► Backward pass
      │   │   │   └─► Update weights
      │   │   │
      │   │   └─► Compute metrics
      │   │
      │   ├─► Validation Phase
      │   │   ├─► Evaluate on validation set
      │   │   └─► Calculate metrics
      │   │
      │   └─► Save if best model
      │
      └─► Return best model + metrics
          │
          └─► Save to disk
              ├─► models/model.bin (weights)
              └─► models/config.json (architecture + stats)
```

### Prediction Phase

```
User Input (98 features)
  │
  ├─► Load Model (src/inference.rs:24)
  │   ├─► Read config.json
  │   └─► Load model.bin weights
  │
  ├─► Normalize Features (src/inference.rs:64)
  │   └─► Use saved statistics from training
  │
  ├─► Forward Pass (src/inference.rs:74)
  │   ├─► Input → Hidden1 → Hidden2 → Hidden3 → Output
  │   └─► Get probabilities: [P(Sell), P(Buy)]
  │
  ├─► Determine Signal (src/inference.rs:81)
  │   ├─► If P(Buy) > P(Sell): signal = BUY
  │   └─► Else: signal = SELL
  │
  └─► Return Result
      ├─► signal: BUY or SELL
      ├─► confidence: max(P(Sell), P(Buy))
      ├─► buy_probability: P(Buy)
      └─► sell_probability: P(Sell)
```

---

## Understanding Metrics

### Confusion Matrix

```
                   Predicted
                 SELL    BUY
              ┌────────────────┐
        SELL  │   TN  │   FP   │
Actual        ├────────────────┤
        BUY   │   FN  │   TP   │
              └────────────────┘

TN = True Negative  (Correctly predicted SELL)
TP = True Positive  (Correctly predicted BUY)
FN = False Negative (Predicted SELL, actually BUY)
FP = False Positive (Predicted BUY, actually SELL)
```

### Metric Formulas

```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
  → "What % of predictions were correct?"

Precision = TP / (TP + FP)
  → "When we predict BUY, how often are we right?"

Recall = TP / (TP + FN)
  → "Of all actual BUY signals, how many did we catch?"

F1 Score = 2 × (Precision × Recall) / (Precision + Recall)
  → "Harmonic mean of Precision and Recall"
```

### Example Calculation

```
Results:
  TP = 300 (Correct BUY predictions)
  TN = 250 (Correct SELL predictions)
  FP = 100 (Wrong BUY predictions)
  FN = 50  (Wrong SELL predictions)
  Total = 700

Accuracy  = (300 + 250) / 700 = 0.7857 = 78.57%
Precision = 300 / (300 + 100) = 0.75 = 75%
Recall    = 300 / (300 + 50)  = 0.857 = 85.7%
F1 Score  = 2 × (0.75 × 0.857) / (0.75 + 0.857) = 0.80
```

---

## Learning Path: From Beginner to Advanced

### Level 1: Beginner (Start Here!)

**Goal**: Understand the basics and run the system

1. **Read**: [QUICK_START.md](QUICK_START.md) sections 1-3
2. **Do**: Train your first model
   ```bash
   cargo run --bin eurusd-cli -- train
   ```
3. **Understand**: Watch the training metrics
   - What is an epoch?
   - What is accuracy?
   - Why does validation accuracy differ from training?

4. **Experiment**: Make predictions
   ```bash
   cargo run --bin eurusd-cli -- predict --model models --features "..."
   ```

5. **Check**: Your understanding
   - What are the 98 input features?
   - What does the output mean?
   - How confident is the model?

### Level 2: Intermediate

**Goal**: Understand how the model learns

1. **Read**: [TRAINING_GUIDE.md](TRAINING_GUIDE.md) sections 1-6
2. **Study**: Neural network architecture
   - Open `src/model.rs`
   - Trace the forward pass
   - Understand each layer

3. **Analyze**: Training process
   - Open `src/training.rs`
   - Study the training loop
   - Understand backpropagation

4. **Experiment**: Modify hyperparameters
   - Edit `src/config.rs`
   - Try different learning rates
   - Compare results

5. **Visualize**: Create a spreadsheet
   - Track metrics over epochs
   - Plot training vs validation accuracy
   - Identify overfitting

### Level 3: Advanced

**Goal**: Customize and improve the model

1. **Read**: [TRAINING_GUIDE.md](TRAINING_GUIDE.md) sections 10-11
2. **Implement**: New features
   - Add volume indicators
   - Include news sentiment
   - Try different timeframes

3. **Optimize**: Model architecture
   - Try deeper networks
   - Experiment with different sizes
   - Add batch normalization

4. **Deploy**: Production system
   - Set up CI/CD
   - Monitor model performance
   - Implement A/B testing

5. **Research**: Advanced techniques
   - LSTM for time series
   - Attention mechanisms
   - Ensemble methods

---

## Code Walkthrough

### Key File: src/model.rs

```rust
// This is the neural network definition
#[derive(Module, Debug)]
pub struct PredictionModel<B: Backend> {
    fc1: Linear<B>,        // First layer: 98 → 128
    fc2: Linear<B>,        // Second layer: 128 → 64
    fc3: Linear<B>,        // Third layer: 64 → 32
    fc4: Linear<B>,        // Output layer: 32 → 2
    dropout1: Dropout,     // Dropout after first layer
    dropout2: Dropout,     // Dropout after second layer
}

// Forward pass - how data flows through the network
pub fn forward(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
    // Layer 1: Linear transformation + ReLU + Dropout
    let x = self.fc1.forward(input);          // [batch, 98] → [batch, 128]
    let x = burn::tensor::activation::relu(x); // Apply ReLU
    let x = self.dropout1.forward(x);         // Apply dropout

    // Layer 2: Linear transformation + ReLU + Dropout
    let x = self.fc2.forward(x);              // [batch, 128] → [batch, 64]
    let x = burn::tensor::activation::relu(x); // Apply ReLU
    let x = self.dropout2.forward(x);         // Apply dropout

    // Layer 3: Linear transformation + ReLU
    let x = self.fc3.forward(x);              // [batch, 64] → [batch, 32]
    let x = burn::tensor::activation::relu(x); // Apply ReLU

    // Output layer: Linear transformation + Softmax
    let x = self.fc4.forward(x);              // [batch, 32] → [batch, 2]
    burn::tensor::activation::softmax(x, 1)   // Convert to probabilities
}
```

### Key File: src/training.rs

```rust
// Main training loop
pub fn train(
    mut self,
    train_dataset: EurusdDataset,
    val_dataset: EurusdDataset,
    config: &TrainingConfig,
) -> (PredictionModel<B::InnerBackend>, Metrics) {
    let mut optim = AdamConfig::new().init();  // Create optimizer
    let mut best_val_accuracy = 0.0;
    let mut best_model = self.model.clone().valid();

    // For each epoch (100 iterations)
    for epoch in 1..=config.epochs {
        // Train on training set
        let train_metrics = self.train_epoch(&train_dataset, &mut optim, config);

        // Evaluate on validation set
        let val_metrics = self.validate(&val_dataset, config);

        println!(
            "Epoch {}/{} - Train Loss: {:.4}, Train Acc: {:.4}, Val Acc: {:.4}",
            epoch, config.epochs, train_metrics.loss,
            train_metrics.accuracy, val_metrics.accuracy
        );

        // Save if this is the best model so far
        if val_metrics.accuracy > best_val_accuracy {
            best_val_accuracy = val_metrics.accuracy;
            best_model = self.model.clone().valid();
            println!("  New best model! Val Accuracy: {:.4}", best_val_accuracy);
        }
    }

    (best_model, final_metrics)
}
```

---

## Common Questions

### Q: Why normalize data?

**A**: Neural networks learn best when all features have similar scales.

```
Without normalization:
  close_price = 1.3132     (small)
  cci = -225.44            (large)
  → Network struggles to learn

With normalization:
  close_price = 0.156      (similar scale)
  cci = -0.234             (similar scale)
  → Network learns efficiently
```

### Q: Why use dropout?

**A**: Prevents overfitting by forcing the network to learn redundant representations.

```
Without dropout:
  Train accuracy: 95%
  Val accuracy: 65%
  → Model memorized training data!

With dropout (30%):
  Train accuracy: 82%
  Val accuracy: 74%
  → Model generalizes better!
```

### Q: Why split data into train/val/test?

**A**: To prevent cheating and get honest performance estimates.

```
Training set: Model learns from this
  → Adjust weights to minimize error

Validation set: Tune hyperparameters
  → Select best model checkpoint
  → Not used for weight updates

Test set: Final evaluation
  → Never seen during training
  → Honest estimate of real-world performance
```

### Q: How does the model learn?

**A**: Through gradient descent:

```
1. Make prediction (forward pass)
2. Calculate error (loss function)
3. Compute gradients (backpropagation)
4. Update weights (gradient descent)
5. Repeat thousands of times

Eventually, weights converge to values
that make good predictions!
```

---

## Next Steps

1. **Start with the basics**
   - Read [QUICK_START.md](QUICK_START.md)
   - Train your first model
   - Make predictions

2. **Deepen your understanding**
   - Read [TRAINING_GUIDE.md](TRAINING_GUIDE.md)
   - Study the code
   - Experiment with parameters

3. **Build your intuition**
   - Try different architectures
   - Visualize results
   - Understand when it works and when it doesn't

4. **Expand your knowledge**
   - Learn about other ML techniques
   - Study time series analysis
   - Explore deep learning literature

---

## Resources for Learning

### Books
- **Deep Learning** by Goodfellow, Bengio, Courville
- **Neural Networks and Deep Learning** by Michael Nielsen
- **Hands-On Machine Learning** by Aurélien Géron

### Online Courses
- **Fast.ai** - Practical Deep Learning
- **Coursera** - Deep Learning Specialization (Andrew Ng)
- **3Blue1Brown** - Neural Networks (YouTube)

### Documentation
- **Burn ML Framework**: https://burn.dev/
- **Rust Book**: https://doc.rust-lang.org/book/
- **Neural Network Playground**: https://playground.tensorflow.org/

---

**Remember**: Learning machine learning is a journey. Start simple, experiment often, and build your understanding step by step!

Happy learning!
