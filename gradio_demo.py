"""
Gradio web demo for real-time Khmer transliteration
Latency target: <1 second per sentence
"""

import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import time
import os

# Global variables for model loading
model = None
tokenizer = None
device = None
use_transformer = False  # True when Transformer model is loaded

# Rule-based fallback (works without any trained model)
# T5's tokenizer doesn't support Khmer script, so we use this to always show proper Khmer.
ROMANIZED_TO_KHMER = {
    'eng': 'ឯង',
    'tv': 'ទៅ',
    'na': 'ណា',
    'te': 'ទេ',
    'men': 'មែន',
    'min': 'មិន',
    'som': 'សុំ',
    'soksabay': 'សុខសប្បាយ',
    'chhng': 'ឈ្នះ',
    'n': 'ណា',      # slang/dropped: "tv n?" -> "ទៅណា?"
    't': 'ទេ',      # slang: "soksabay t?" -> "សុខសប្បាយទេ?"
}


def rule_based_transliterate(romanized_text):
    """Convert Romanized Khmer to Khmer using simple word mapping (no model needed)."""
    if not romanized_text or not romanized_text.strip():
        return ""
    words = romanized_text.strip().lower().split()
    result = []
    for w in words:
        # Keep punctuation attached to last character
        base = w.rstrip("?!.,;:")
        punct = w[len(base):] if len(base) < len(w) else ""
        result.append(ROMANIZED_TO_KHMER.get(base, base) + punct)
    return " ".join(result)


def load_model(model_path='./models/marian_khmer'):
    """Load the trained Transformer model and tokenizer"""
    global model, tokenizer, device, use_transformer
    
    if model is not None:
        return  # Already loaded
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Loading model on {device}...")
    
    if not os.path.exists(model_path):
        print(f"Transformer not found at {model_path}")
        print("Using rule-based transliteration (train with: ./run.sh --step train_transformer)")
        use_transformer = False
        return None, None
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
        model = model.to(device)
        model.eval()
        use_transformer = True
        print("Transformer model loaded successfully!")
        return model, tokenizer
    except Exception as e:
        print(f"Error loading model: {e}")
        use_transformer = False
        return None, None


def transliterate(romanized_text):
    """Convert Romanized Khmer to Khmer script (Transformer or rule-based fallback)"""
    global model, tokenizer, device, use_transformer
    
    if model is None and tokenizer is None:
        load_model()
    
    if not romanized_text or not romanized_text.strip():
        return ""
    
    # Use Transformer if loaded
    if model is not None and tokenizer is not None and use_transformer:
        start_time = time.time()
        try:
            inputs = tokenizer(
                'transliterate: ' + romanized_text,
                max_length=128,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            ).to(device)
            with torch.no_grad():
                outputs = model.generate(
                    inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    max_length=128,
                    num_beams=4,
                    early_stopping=True,
                    do_sample=False
                )
            khmer_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            # T5 tokenizer doesn't support Khmer script (outputs <unk>). Use rule-based if no Khmer.
            if not _has_khmer_script(khmer_text):
                khmer_text = rule_based_transliterate(romanized_text)
                if khmer_text:
                    khmer_text += "  _(rule-based; T5 tokenizer doesn't support Khmer script)_"
            elif time.time() - start_time > 1.0:
                khmer_text += f" [Latency: {time.time() - start_time:.2f}s]"
            return khmer_text
        except Exception as e:
            return f"Error: {str(e)}"
    
    # Fallback: rule-based transliteration (always works)
    result = rule_based_transliterate(romanized_text)
    if result:
        result += "  _(rule-based; train Transformer for better accuracy)_"
    return result


def _has_khmer_script(text):
    """True if text contains any Khmer Unicode characters."""
    if not text:
        return False
    return any("\u1780" <= c <= "\u17FF" for c in text)


def batch_transliterate(romanized_texts):
    """Process multiple sentences"""
    sentences = romanized_texts.strip().split('\n')
    results = []
    
    for sentence in sentences:
        if sentence.strip():
            result = transliterate(sentence.strip())
            results.append(f"{sentence.strip()} → {result}")
    
    return '\n'.join(results)


# Load model on startup
load_model()

# Create Gradio interface
examples = [
    "eng tv na?",
    "soksabay te?",
    "eng min tv te?",
    "tv na men?",
    "som tv te?",
    "eng tv na te soksabay?",
    "chhng men?",
    "tv te",
    "min tv",
    "eng som tv na te?"
]

demo = gr.Interface(
    fn=transliterate,
    inputs=gr.Textbox(
        label="Romanized Khmer Input",
        placeholder="Enter Romanized Khmer text (e.g., 'eng tv na?')",
        lines=3
    ),
    outputs=gr.Textbox(
        label="Khmer Script Output",
        placeholder="Khmer script will appear here...",
        lines=3
    ),
    title="Khmer Phonetic-to-Script Transliteration",
    description="""
    Convert informal Romanized Khmer text to proper Khmer script.
    
    **Examples:** eng tv na? → ឯងទៅណា? · soksabay te? → សុខសប្បាយទេ?
    
    Uses rule-based mapping so you always see Khmer script (T5 tokenizer doesn't support Khmer).
    """,
    examples=examples
)

# Batch processing interface
batch_demo = gr.Interface(
    fn=batch_transliterate,
    inputs=gr.Textbox(
        label="Multiple Sentences (one per line)",
        placeholder="eng tv na?\nsoksabay te?\neng min tv te?",
        lines=10
    ),
    outputs=gr.Textbox(
        label="Transliterated Results",
        lines=10
    ),
    title="Batch Transliteration",
    description="Process multiple sentences at once (one per line)"
)

# Combined interface
combined_demo = gr.TabbedInterface(
    [demo, batch_demo],
    ["Single Sentence", "Batch Processing"]
)

def find_free_port(start_port=7860, max_attempts=10):
    """Find a free port starting from start_port"""
    import socket
    for i in range(max_attempts):
        port = start_port + i
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('', port))
                return port
        except OSError:
            continue
    return None  # No free port found

if __name__ == "__main__":
    print("Starting Gradio demo...")
    print("Open the URL shown below in your browser")
    
    # Find available port
    port = find_free_port(7860)
    if port is None:
        print("Warning: Could not find free port, using default")
        port = 7860
    
    print(f"Using port: {port}")
    combined_demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        theme=gr.themes.Soft()
    )
