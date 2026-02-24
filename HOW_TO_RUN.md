# How to Run the Khmer Transliteration System

## Important: Use `python3` (not `python`) on macOS

## ⚠️ CRITICAL: Always Activate Virtual Environment First!

**You MUST activate the virtual environment before running any commands:**

```bash
cd "/Users/macbookpro/Documents/AI Project"
source venv/bin/activate
```

You should see `(venv)` in your terminal prompt. **If you don't see `(venv)`, the commands will fail!**

## Quick Method: Use the Helper Script

Instead of activating manually, you can use the helper script:

```bash
cd "/Users/macbookpro/Documents/AI Project"
./run.sh --step all
./run.sh --step demo
./run.sh --step evaluate
```

## Step-by-Step Instructions

### 1. Activate Virtual Environment

**FIRST, activate the virtual environment:**

```bash
cd "/Users/macbookpro/Documents/AI Project"
source venv/bin/activate
```

**You MUST see `(venv)` in your terminal prompt before proceeding!**

### 2. Install Dependencies (if not already done)

```bash
pip install -r requirements.txt
```

### 3. Run the Program

**Option A: Run everything at once**
```bash
python3 main.py --step all
```

**Option B: Run steps individually**
```bash
# Create dataset
python3 main.py --step preprocess

# Train LSTM baseline
python3 main.py --step train_lstm

# Train Transformer
python3 main.py --step train_transformer

# Evaluate models
python3 main.py --step evaluate

# Launch web demo
python3 main.py --step demo
```

### 4. Launch Web Demo

After training (or if models already exist):

```bash
python3 gradio_demo.py
```

Then open your browser to: `http://127.0.0.1:7860`

## Quick Reference

| Command | What it does |
|---------|-------------|
| `source venv/bin/activate` | **MUST DO FIRST** - Activate virtual environment |
| `./run.sh --step all` | Run complete pipeline (auto-activates venv) |
| `./run.sh --step preprocess` | Create dataset only |
| `./run.sh --step train_lstm` | Train LSTM only |
| `./run.sh --step train_transformer` | Train Transformer only |
| `./run.sh --step evaluate` | Evaluate models only |
| `./run.sh --step demo` | Launch web demo |
| `python3 main.py --step all` | Run complete pipeline (after activating venv) |
| `python3 gradio_demo.py` | Launch demo directly (after activating venv) |
| `deactivate` | Exit virtual environment |

## Notes

- Always activate the virtual environment first: `source venv/bin/activate`
- Use `python3` (not `python`) on macOS
- Training takes 1-2 hours on CPU, faster on GPU
- The web demo works even if only Transformer model is trained

## Troubleshooting

**"command not found: python"**
→ Use `python3` instead

**"ModuleNotFoundError"**
→ Activate virtual environment: `source venv/bin/activate`

**"Dataset not found"**
→ Run preprocessing first: `python3 main.py --step preprocess`
