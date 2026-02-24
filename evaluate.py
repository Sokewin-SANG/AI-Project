"""
Evaluation script for Khmer transliteration models
Computes character-level accuracy, word-level accuracy, and BLEU score
"""

import torch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sacrebleu import BLEU
import os
import pickle
from tqdm import tqdm

# Import LSTM model
import sys
sys.path.append('.')
from baseline_lstm import LSTMSeq2Seq, KhmerDataset


def character_accuracy(predicted, target):
    """Calculate character-level accuracy"""
    if len(target) == 0:
        return 1.0 if len(predicted) == 0 else 0.0
    
    # Align sequences
    min_len = min(len(predicted), len(target))
    matches = sum(1 for i in range(min_len) if predicted[i] == target[i])
    
    return matches / len(target) if len(target) > 0 else 0.0


def word_accuracy(predicted, target):
    """Calculate word-level accuracy"""
    pred_words = predicted.split()
    target_words = target.split()
    
    if len(target_words) == 0:
        return 1.0 if len(pred_words) == 0 else 0.0
    
    # Exact word matches
    matches = sum(1 for pw, tw in zip(pred_words, target_words) if pw == tw)
    
    return matches / len(target_words) if len(target_words) > 0 else 0.0


def bleu_score(predictions, references):
    """Calculate BLEU score"""
    bleu = BLEU()
    score = bleu.corpus_score(predictions, [references])
    return score.score


def evaluate_lstm(model_path, test_csv_path, device='cuda'):
    """Evaluate LSTM baseline model"""
    print("Loading LSTM model...")
    
    checkpoint = torch.load(model_path, map_location=device)
    romanized_vocab = checkpoint['romanized_vocab']
    khmer_vocab = checkpoint['khmer_vocab']
    
    # Create reverse mappings
    khmer_idx2char = {v: k for k, v in khmer_vocab.items()}
    
    # Load test dataset
    test_dataset = KhmerDataset(test_csv_path, 
                               romanized_vocab=romanized_vocab,
                               khmer_vocab=khmer_vocab)
    
    # Load model
    model = LSTMSeq2Seq(
        input_vocab_size=len(romanized_vocab),
        output_vocab_size=len(khmer_vocab),
        embed_dim=128,
        hidden_dim=256,
        num_layers=2
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Evaluate
    predictions = []
    references = []
    char_accuracies = []
    word_accuracies = []
    
    test_df = pd.read_csv(test_csv_path)
    
    with torch.no_grad():
        for idx in tqdm(range(len(test_df)), desc="Evaluating LSTM"):
            sample = test_dataset[idx]
            input_seq = sample['input'].unsqueeze(0).to(device)
            
            # Generate prediction
            output = model(input_seq)
            output_ids = output.argmax(dim=-1)[0].cpu().numpy()
            
            # Convert to text
            pred_text = ''.join([khmer_idx2char.get(idx, '') 
                               for idx in output_ids 
                               if idx not in [khmer_vocab['<PAD>'], khmer_vocab['<SOS>'], khmer_vocab['<EOS>']]])
            
            target_text = test_df.iloc[idx]['khmer']
            
            predictions.append(pred_text)
            references.append(target_text)
            
            char_acc = character_accuracy(pred_text, target_text)
            word_acc = word_accuracy(pred_text, target_text)
            
            char_accuracies.append(char_acc)
            word_accuracies.append(word_acc)
    
    # Calculate metrics
    avg_char_acc = np.mean(char_accuracies)
    avg_word_acc = np.mean(word_accuracies)
    bleu = bleu_score(predictions, references)
    
    return {
        'char_accuracy': avg_char_acc,
        'word_accuracy': avg_word_acc,
        'bleu_score': bleu,
        'predictions': predictions,
        'references': references
    }


def evaluate_transformer(model_path, test_csv_path, device='cuda'):
    """Evaluate Transformer model"""
    print("Loading Transformer model...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    model = model.to(device)
    model.eval()
    
    test_df = pd.read_csv(test_csv_path)
    
    predictions = []
    references = []
    char_accuracies = []
    word_accuracies = []
    
    with torch.no_grad():
        for idx in tqdm(range(len(test_df)), desc="Evaluating Transformer"):
            romanized = str(test_df.iloc[idx]['romanized'])
            target = str(test_df.iloc[idx]['khmer'])
            
            # Tokenize input (add task prefix for T5)
            inputs = tokenizer(
                'transliterate: ' + romanized,
                max_length=128,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            ).to(device)
            
            # Generate
            outputs = model.generate(
                inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=128,
                num_beams=4,
                early_stopping=True
            )
            
            # Decode
            pred_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            predictions.append(pred_text)
            references.append(target)
            
            char_acc = character_accuracy(pred_text, target)
            word_acc = word_accuracy(pred_text, target)
            
            char_accuracies.append(char_acc)
            word_accuracies.append(word_acc)
    
    # Calculate metrics
    avg_char_acc = np.mean(char_accuracies)
    avg_word_acc = np.mean(word_accuracies)
    bleu = bleu_score(predictions, references)
    
    return {
        'char_accuracy': avg_char_acc,
        'word_accuracy': avg_word_acc,
        'bleu_score': bleu,
        'predictions': predictions,
        'references': references
    }


def evaluate_rule_based(test_csv_path):
    """Simple rule-based baseline (~70% accuracy)"""
    test_df = pd.read_csv(test_csv_path)
    
    # Simple mapping rules
    rules = {
        'eng': 'ឯង',
        'tv': 'ទៅ',
        'na': 'ណា',
        'te': 'ទេ',
        'men': 'មែន',
        'min': 'មិន',
        'som': 'សុំ',
        'soksabay': 'សុខសប្បាយ',
        'chhng': 'ឈ្នះ',
    }
    
    predictions = []
    references = []
    char_accuracies = []
    word_accuracies = []
    
    for idx, row in test_df.iterrows():
        romanized = str(row['romanized']).lower()
        target = str(row['khmer'])
        
        # Simple word-by-word replacement
        words = romanized.split()
        pred_words = []
        for word in words:
            # Remove punctuation for matching
            word_clean = word.rstrip('?!.,')
            if word_clean in rules:
                pred_words.append(rules[word_clean])
            else:
                pred_words.append(word_clean)
            
            # Add punctuation back
            if word != word_clean:
                pred_words[-1] += word[len(word_clean):]
        
        pred_text = ' '.join(pred_words)
        
        predictions.append(pred_text)
        references.append(target)
        
        char_acc = character_accuracy(pred_text, target)
        word_acc = word_accuracy(pred_text, target)
        
        char_accuracies.append(char_acc)
        word_accuracies.append(word_acc)
    
    avg_char_acc = np.mean(char_accuracies)
    avg_word_acc = np.mean(word_accuracies)
    bleu = bleu_score(predictions, references)
    
    return {
        'char_accuracy': avg_char_acc,
        'word_accuracy': avg_word_acc,
        'bleu_score': bleu,
        'predictions': predictions,
        'references': references
    }


def compare_models(test_csv_path='data/khmer_transliteration_test.csv'):
    """Compare all models and generate performance table"""
    print("=" * 60)
    print("Evaluating all models...")
    print("=" * 60)
    
    results = {}
    
    # Rule-based baseline
    if os.path.exists(test_csv_path):
        print("\n1. Rule-based baseline...")
        results['rule_based'] = evaluate_rule_based(test_csv_path)
    
    # LSTM baseline
    if os.path.exists('models/lstm_baseline.pth'):
        print("\n2. LSTM baseline...")
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        results['lstm'] = evaluate_lstm('models/lstm_baseline.pth', test_csv_path, device)
    else:
        print("LSTM model not found. Skipping...")
    
    # Transformer
    if os.path.exists('models/marian_khmer'):
        print("\n3. Transformer (MarianMT)...")
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        results['transformer'] = evaluate_transformer('models/marian_khmer', test_csv_path, device)
    else:
        print("Transformer model not found. Skipping...")
    
    # Print comparison table
    print("\n" + "=" * 60)
    print("PERFORMANCE COMPARISON")
    print("=" * 60)
    print(f"{'Model':<20} {'Char Acc':<12} {'Word Acc':<12} {'BLEU':<12}")
    print("-" * 60)
    
    for model_name, metrics in results.items():
        print(f"{model_name:<20} {metrics['char_accuracy']*100:>10.2f}%  "
              f"{metrics['word_accuracy']*100:>10.2f}%  {metrics['bleu_score']:>10.2f}")
    
    print("=" * 60)
    
    # Save results
    results_df = pd.DataFrame({
        'Model': list(results.keys()),
        'Char_Accuracy': [r['char_accuracy']*100 for r in results.values()],
        'Word_Accuracy': [r['word_accuracy']*100 for r in results.values()],
        'BLEU_Score': [r['bleu_score'] for r in results.values()]
    })
    results_df.to_csv('evaluation_results.csv', index=False)
    print("\nResults saved to evaluation_results.csv")
    
    return results


if __name__ == "__main__":
    if not os.path.exists('data/khmer_transliteration_test.csv'):
        print("Test dataset not found. Please run data_preprocessing.py first.")
        exit(1)
    
    results = compare_models('data/khmer_transliteration_test.csv')
