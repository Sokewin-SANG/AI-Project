#!/bin/bash

# Quick Start Script for Khmer Transliteration System

echo "=========================================="
echo "Khmer Transliteration System - Quick Start"
echo "=========================================="
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed"
    exit 1
fi

echo "Step 1: Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "Step 2: Creating dataset..."
python data_preprocessing.py

echo ""
echo "Step 3: Training models..."
echo "This may take a while. Training LSTM baseline..."
python baseline_lstm.py

echo ""
echo "Training Transformer..."
python train_transformer.py

echo ""
echo "Step 4: Evaluating models..."
python evaluate.py

echo ""
echo "Step 5: Generating test examples..."
python generate_test_examples.py

echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "To launch the web demo, run:"
echo "  python gradio_demo.py"
echo ""
echo "Or use the main script:"
echo "  python main.py --step demo"
