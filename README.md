# Khmer Phonetic-to-Script Transliteration System

A deep learning system for converting informal Romanized Khmer text (e.g., "eng tv na?") into proper Khmer script (e.g., "ឯងទៅណា?") with high accuracy, including slang, dialectal variations, and dropped phonemes.

## Features

- **Transformer-based Model**: Fine-tuned MarianMT model for high-accuracy transliteration
- **Baseline Comparison**: Includes LSTM Seq2Seq baseline (~80% accuracy) and rule-based system (~70% accuracy)
- **Real-time Web Demo**: Gradio interface with <1 second latency
- **Comprehensive Evaluation**: Character-level accuracy, word-level accuracy, and BLEU score metrics
- **Dialect Support**: Handles Phnom Penh dialect variations, slang, and abbreviations

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Preprocess Data

Create and split the dataset:

```bash
python data_preprocessing.py
```

This creates:
- `data/khmer_transliteration.csv` (full dataset)
- `data/khmer_transliteration_train.csv` (80%)
- `data/khmer_transliteration_val.csv` (10%)
- `data/khmer_transliteration_test.csv` (10%)

### 2. Train Models

**Train LSTM Baseline:**
```bash
python baseline_lstm.py
```

**Train Transformer:**
```bash
python train_transformer.py
```

**Or train everything:**
```bash
python main.py --step all
```

### 3. Evaluate Models

```bash
python evaluate.py
```

This generates `evaluation_results.csv` with performance metrics for all models.

### 4. Launch Web Demo

```bash
python gradio_demo.py
```

Or:
```bash
python main.py --step demo
```

Open the URL shown (typically http://127.0.0.1:7860) in your browser.

## Project Structure

```
.
├── main.py                      # Main pipeline script
├── data_preprocessing.py        # Dataset creation and preprocessing
├── baseline_lstm.py            # LSTM Seq2Seq baseline model
├── train_transformer.py        # Transformer fine-tuning
├── evaluate.py                 # Evaluation script
├── gradio_demo.py              # Web demo interface
├── generate_test_examples.py   # Test example generator
├── requirements.txt            # Dependencies
├── README.md                   # This file
├── data/                       # Dataset files
│   ├── khmer_transliteration.csv
│   ├── khmer_transliteration_train.csv
│   ├── khmer_transliteration_val.csv
│   └── khmer_transliteration_test.csv
└── models/                     # Trained models
    ├── lstm_baseline.pth
    └── marian_khmer/
```

## Model Specifications

### Transformer Model
- **Base Model**: MarianMT (multilingual)
- **Learning Rate**: 3e-5
- **Batch Size**: 16
- **Epochs**: 10
- **Max Length**: 128 tokens

### LSTM Baseline
- **Architecture**: 2-layer LSTM Seq2Seq
- **Embedding Dim**: 128
- **Hidden Dim**: 256
- **Learning Rate**: 0.001
- **Batch Size**: 32

## Evaluation Metrics

The system evaluates:
- **Character-level Accuracy**: Percentage of correctly predicted characters
- **Word-level Accuracy**: Percentage of correctly predicted words
- **BLEU Score**: Sequence similarity metric

Expected performance:
- Rule-based: ~70% accuracy
- LSTM Baseline: ~80% accuracy
- Transformer: >85% accuracy

## Usage Examples

### Python API

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Load model
tokenizer = AutoTokenizer.from_pretrained('./models/marian_khmer')
model = AutoModelForSeq2SeqLM.from_pretrained('./models/marian_khmer')
model.eval()

# Transliterate
romanized = "eng tv na?"
inputs = tokenizer(romanized, return_tensors='pt', padding=True, truncation=True)
outputs = model.generate(**inputs)
khmer = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"{romanized} → {khmer}")
```

### Command Line

```bash
# Generate test examples
python generate_test_examples.py

# Run specific step
python main.py --step preprocess
python main.py --step train_transformer
python main.py --step evaluate
```

## Dataset

The dataset includes:
- ~10,000 parallel sentence pairs
- Romanized Khmer → Khmer script mappings
- Informal social media text patterns
- Dialectal variations (Phnom Penh)
- Slang and abbreviations
- Dropped phonemes

## Test Examples

Run `generate_test_examples.py` to create 50+ test examples demonstrating:
- Basic greetings and questions
- Negations and confirmations
- Requests and common phrases
- Dropped phonemes (slang)
- Punctuation variations
- Complex combinations

## Performance Comparison

After training and evaluation, check `evaluation_results.csv` for detailed metrics comparing:
1. Rule-based baseline
2. LSTM Seq2Seq
3. Transformer (MarianMT)

## Notes

- **GPU Recommended**: Training is faster on GPU (CUDA)
- **Memory**: Transformer training requires ~8GB GPU memory
- **Dataset**: Current implementation uses synthetic data. For production, collect real social media data
- **Tokenization**: The model handles both Romanized input and Khmer Unicode output

## Troubleshooting

**Model not found error:**
- Ensure you've trained the models first: `python main.py --step all`

**CUDA out of memory:**
- Reduce batch size in `train_transformer.py` (e.g., batch_size=8)

**Dataset not found:**
- Run data preprocessing: `python data_preprocessing.py`

## License

This project is provided as-is for research and educational purposes.

## Citation

If you use this system, please cite:
```
Khmer Phonetic-to-Script Transliteration System
Deep Learning Approach with Transformer Fine-tuning
```
