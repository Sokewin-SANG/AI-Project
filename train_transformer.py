"""
Fine-tune Transformer (mT5) for Khmer Transliteration
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
from datasets import Dataset as HFDataset
import pandas as pd
from tqdm import tqdm
import os

class KhmerTransliterationDataset(Dataset):
    """Dataset for Transformer fine-tuning"""
    
    def __init__(self, csv_path, tokenizer, max_length=128):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        romanized = str(self.df.iloc[idx]['romanized'])
        khmer = str(self.df.iloc[idx]['khmer'])
        
        # Tokenize
        inputs = self.tokenizer(
            romanized,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        targets = self.tokenizer(
            khmer,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': inputs['input_ids'].squeeze(),
            'attention_mask': inputs['attention_mask'].squeeze(),
            'labels': targets['input_ids'].squeeze()
        }


def prepare_datasets(train_path, val_path, tokenizer):
    """Prepare HuggingFace datasets"""
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    
    def tokenize_function(examples):
        # Add task prefix for T5 (transliterate: ...)
        inputs = tokenizer(
            ['transliterate: ' + text for text in examples['romanized']],
            max_length=128,
            padding='max_length',
            truncation=True
        )
        targets = tokenizer(
            examples['khmer'],
            max_length=128,
            padding='max_length',
            truncation=True
        )
        
        inputs['labels'] = targets['input_ids']
        return inputs
    
    train_dataset = HFDataset.from_pandas(train_df)
    val_dataset = HFDataset.from_pandas(val_df)
    
    train_dataset = train_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=train_dataset.column_names
    )
    val_dataset = val_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=val_dataset.column_names
    )
    
    return train_dataset, val_dataset


def train_transformer(train_path='data/khmer_transliteration_train.csv',
                     val_path='data/khmer_transliteration_val.csv',
                     model_name='google/mt5-small',
                     output_dir='./models/marian_khmer',
                     learning_rate=3e-5,
                     batch_size=16,
                     num_epochs=10):
    """
    Fine-tune an mT5 model for Khmer transliteration.

    IMPORTANT:
    - Plain `t5-*` tokenizers do NOT support Khmer script (Khmer becomes <unk>).
    - Use `google/mt5-*` (multilingual) so the model can learn and emit Khmer Unicode.
    """
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load tokenizer and model
    # Use multilingual mT5 so Khmer script is representable in the tokenizer vocab.
    print("Loading model and tokenizer...")
    
    try:
        print(f"Loading {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    except Exception as e:
        fallback = 'google/mt5-base'
        print(f"Error loading {model_name}: {e}")
        print(f"Trying fallback: {fallback}...")
        model_name = fallback
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    # Add special tokens if needed
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"Model: {model_name}")
    print(f"Vocab size: {len(tokenizer)}")
    
    # Prepare datasets
    print("Preparing datasets...")
    train_dataset, val_dataset = prepare_datasets(train_path, val_path, tokenizer)
    if len(train_dataset) == 0:
        raise ValueError(
            "Train dataset has 0 rows. Check that train CSV has rows and columns 'romanized', 'khmer'. "
            "If using dictKH-Romanized.csv, ensure CSV has columns Khmer and Romanization."
        )
    
    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True
    )
    
    # Training arguments (remove_unused_columns=False so Trainer keeps input_ids, attention_mask, labels)
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=min(500, max(0, len(train_dataset) // 10)),
        weight_decay=0.01,
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        report_to="none",
        remove_unused_columns=False,
    )
    
    # Trainer (use processing_class instead of tokenizer in newer transformers)
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        processing_class=tokenizer
    )
    
    # Train
    print("Starting training...")
    trainer.train()
    
    # Save final model
    print(f"Saving model to {output_dir}...")
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    
    print("Training completed!")
    return model, tokenizer


if __name__ == "__main__":
    # Check if data files exist
    if not os.path.exists('data/khmer_transliteration_train.csv'):
        print("Dataset not found. Please run data_preprocessing.py first.")
        exit(1)
    
    # Train transformer
    model, tokenizer = train_transformer(
        train_path='data/khmer_transliteration_train.csv',
        val_path='data/khmer_transliteration_val.csv',
        learning_rate=3e-5,
        batch_size=16,
        num_epochs=10
    )
