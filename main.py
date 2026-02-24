"""
Main script for Khmer Phonetic-to-Script Transliteration System
Run this to execute the full pipeline
"""

import os
import sys
import argparse

def main():
    parser = argparse.ArgumentParser(description='Khmer Transliteration System')
    parser.add_argument('--step', type=str, 
                       choices=['preprocess', 'train_lstm', 'train_transformer', 
                               'evaluate', 'demo', 'all'],
                       default='all',
                       help='Which step to run')
    parser.add_argument('--data_size', type=int, default=10000,
                       help='Number of samples in dataset')
    parser.add_argument('--input', type=str, default=None,
                       help='Path to your parallel dataset (.csv or .txt). If set, preprocessing loads from this file.')
    
    args = parser.parse_args()
    
    if args.step == 'preprocess' or args.step == 'all':
        print("=" * 60)
        print("STEP 1: Data Preprocessing")
        print("=" * 60)
        from data_preprocessing import KhmerDataPreprocessor
        preprocessor = KhmerDataPreprocessor()
        if args.input:
            preprocessor.create_dataset_from_file(args.input, 'data/khmer_transliteration.csv')
        else:
            preprocessor.create_sample_dataset('data/khmer_transliteration.csv', 
                                              num_samples=args.data_size)
        preprocessor.split_dataset('data/khmer_transliteration.csv')
        print("\n")
    
    if args.step == 'train_lstm' or args.step == 'all':
        print("=" * 60)
        print("STEP 2: Training LSTM Baseline")
        print("=" * 60)
        if not os.path.exists('data/khmer_transliteration_train.csv'):
            print("Dataset not found. Run with --step preprocess first.")
            return
        from baseline_lstm import train_lstm, KhmerDataset, LSTMSeq2Seq
        from torch.utils.data import DataLoader
        import torch

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        train_dataset = KhmerDataset('data/khmer_transliteration_train.csv', max_len=50)
        if len(train_dataset) == 0:
            print("Train set has 0 samples. Skip LSTM or run preprocess with more data.")
            return
        val_dataset = KhmerDataset('data/khmer_transliteration_val.csv',
                                  romanized_vocab=train_dataset.romanized_vocab,
                                  khmer_vocab=train_dataset.khmer_vocab, max_len=50)
        batch_size = min(32, max(1, len(train_dataset)))
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=max(1, len(val_dataset)), shuffle=False)
        model = LSTMSeq2Seq(
            input_vocab_size=len(train_dataset.romanized_vocab),
            output_vocab_size=len(train_dataset.khmer_vocab),
            embed_dim=128,
            hidden_dim=256,
            num_layers=2
        )
        train_lstm(model, train_loader, val_loader, num_epochs=10, lr=0.001, device=device)
        print("\n")
    
    if args.step == 'train_transformer' or args.step == 'all':
        print("=" * 60)
        print("STEP 3: Training Transformer (MarianMT)")
        print("=" * 60)
        if not os.path.exists('data/khmer_transliteration_train.csv'):
            print("Dataset not found. Run with --step preprocess first.")
            return
        from train_transformer import train_transformer
        train_transformer(
            train_path='data/khmer_transliteration_train.csv',
            val_path='data/khmer_transliteration_val.csv',
            learning_rate=3e-5,
            batch_size=16,
            num_epochs=10
        )
        print("\n")
    
    if args.step == 'evaluate' or args.step == 'all':
        print("=" * 60)
        print("STEP 4: Evaluation")
        print("=" * 60)
        if not os.path.exists('data/khmer_transliteration_test.csv'):
            print("Test dataset not found. Run with --step preprocess first.")
            return
        from evaluate import compare_models
        compare_models('data/khmer_transliteration_test.csv')
        print("\n")
    
    if args.step == 'demo':
        print("=" * 60)
        print("STEP 5: Launching Gradio Demo")
        print("=" * 60)
        import gradio as gr
        import socket
        from gradio_demo import combined_demo
        
        # Find available port
        def find_free_port(start_port=7860, max_attempts=10):
            for i in range(max_attempts):
                port = start_port + i
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                        s.bind(('', port))
                        return port
                except OSError:
                    continue
            return 7860  # Fallback
        
        port = find_free_port(7860)
        print(f"Using port: {port}")
        combined_demo.launch(server_name="0.0.0.0", server_port=port, share=False, theme=gr.themes.Soft())
    
    if args.step == 'all':
        print("=" * 60)
        print("All steps completed!")
        print("=" * 60)
        print("\nTo launch the web demo, run:")
        print("  python main.py --step demo")
        print("\nOr run directly:")
        print("  python gradio_demo.py")


if __name__ == "__main__":
    main()
