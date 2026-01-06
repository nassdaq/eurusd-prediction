#!/bin/bash

echo "🚀 Starting EUR/USD Prediction API Server..."
echo ""

# Check if model exists
if [ ! -f "models/model.bin" ]; then
    echo "❌ Model not found! Please train the model first:"
    echo "   cargo run --bin eurusd-cli --release -- train --data dataset01_eurusd4h.csv --output models"
    exit 1
fi

echo "✅ Model found!"
echo "📦 Starting server..."
echo ""

./target/release/eurusd-server models 3000
