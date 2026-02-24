"""
Baseline LSTM Seq2Seq Model for Khmer Transliteration
Expected accuracy: ~80%
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from tqdm import tqdm
import os
import pickle

class KhmerDataset(Dataset):
    """Dataset for Khmer transliteration"""
    
    def __init__(self, csv_path, romanized_vocab=None, khmer_vocab=None, max_len=50):
        self.df = pd.read_csv(csv_path)
        self.max_len = max_len
        
        # Build vocabularies
        if romanized_vocab is None or khmer_vocab is None:
            self.romanized_vocab, self.khmer_vocab = self._build_vocab()
        else:
            self.romanized_vocab = romanized_vocab
            self.khmer_vocab = khmer_vocab
        
        # Add special tokens
        self.romanized_vocab = {'<PAD>': 0, '<UNK>': 1, **self.romanized_vocab}
        self.khmer_vocab = {'<PAD>': 0, '<SOS>': 1, '<EOS>': 2, '<UNK>': 3, **self.khmer_vocab}
        
        # Reverse vocabularies
        self.romanized_idx2char = {v: k for k, v in self.romanized_vocab.items()}
        self.khmer_idx2char = {v: k for k, v in self.khmer_vocab.items()}
    
    def _build_vocab(self):
        """Build character-level vocabularies"""
        romanized_chars = set()
        khmer_chars = set()
        
        for _, row in self.df.iterrows():
            romanized_chars.update(row['romanized'])
            khmer_chars.update(row['khmer'])
        
        romanized_vocab = {char: idx + 2 for idx, char in enumerate(sorted(romanized_chars))}
        khmer_vocab = {char: idx + 4 for idx, char in enumerate(sorted(khmer_chars))}
        
        return romanized_vocab, khmer_vocab
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        romanized = self.df.iloc[idx]['romanized']
        khmer = self.df.iloc[idx]['khmer']
        
        # Convert to indices
        romanized_idx = [self.romanized_vocab.get(c, self.romanized_vocab['<UNK>']) 
                        for c in romanized]
        khmer_idx = [self.khmer_vocab['<SOS>']] + \
                   [self.khmer_vocab.get(c, self.khmer_vocab['<UNK>']) for c in khmer] + \
                   [self.khmer_vocab['<EOS>']]
        
        # Pad sequences
        romanized_idx = romanized_idx[:self.max_len]
        khmer_idx = khmer_idx[:self.max_len]
        
        romanized_padded = romanized_idx + [self.romanized_vocab['<PAD>']] * (self.max_len - len(romanized_idx))
        khmer_padded = khmer_idx + [self.khmer_vocab['<PAD>']] * (self.max_len - len(khmer_idx))
        
        return {
            'input': torch.tensor(romanized_padded, dtype=torch.long),
            'target': torch.tensor(khmer_padded, dtype=torch.long),
            'input_len': len(romanized_idx),
            'target_len': len(khmer_idx)
        }


class LSTMSeq2Seq(nn.Module):
    """LSTM-based Seq2Seq model"""
    
    def __init__(self, input_vocab_size, output_vocab_size, embed_dim=128, 
                 hidden_dim=256, num_layers=2, dropout=0.2):
        super(LSTMSeq2Seq, self).__init__()
        
        self.input_vocab_size = input_vocab_size
        self.output_vocab_size = output_vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Encoder
        self.encoder_embedding = nn.Embedding(input_vocab_size, embed_dim)
        self.encoder_lstm = nn.LSTM(embed_dim, hidden_dim, num_layers, 
                                    batch_first=True, dropout=dropout if num_layers > 1 else 0)
        
        # Decoder
        self.decoder_embedding = nn.Embedding(output_vocab_size, embed_dim)
        self.decoder_lstm = nn.LSTM(embed_dim, hidden_dim, num_layers,
                                    batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.decoder_fc = nn.Linear(hidden_dim, output_vocab_size)
        
    def forward(self, input_seq, target_seq=None, teacher_forcing_ratio=0.5):
        batch_size = input_seq.size(0)
        
        # Encode
        input_embedded = self.encoder_embedding(input_seq)
        encoder_outputs, (hidden, cell) = self.encoder_lstm(input_embedded)
        
        # Decode
        if target_seq is not None and self.training:
            # Teacher forcing
            target_embedded = self.decoder_embedding(target_seq)
            decoder_outputs, _ = self.decoder_lstm(target_embedded, (hidden, cell))
            output = self.decoder_fc(decoder_outputs)
            return output
        else:
            # Inference
            outputs = []
            decoder_input = torch.zeros(batch_size, 1, dtype=torch.long, device=input_seq.device)
            decoder_input[:, 0] = 1  # <SOS>
            
            for _ in range(input_seq.size(1)):
                decoder_embedded = self.decoder_embedding(decoder_input)
                decoder_output, (hidden, cell) = self.decoder_lstm(decoder_embedded, (hidden, cell))
                output = self.decoder_fc(decoder_output)
                outputs.append(output)
                
                # Use predicted token
                top1 = output.argmax(2)
                decoder_input = top1
            
            return torch.cat(outputs, dim=1)


def train_lstm(model, train_loader, val_loader, num_epochs=10, lr=0.001, device='cuda'):
    """Train LSTM model"""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore <PAD>
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            input_seq = batch['input'].to(device)
            target_seq = batch['target'].to(device)
            
            # Prepare target (shift by 1 for teacher forcing)
            decoder_input = target_seq[:, :-1]
            decoder_target = target_seq[:, 1:]
            
            optimizer.zero_grad()
            output = model(input_seq, decoder_input)
            
            # Ensure output and target have matching sequence lengths
            seq_len = min(output.size(1), decoder_target.size(1))
            output = output[:, :seq_len, :]
            decoder_target = decoder_target[:, :seq_len]
            
            # Reshape for loss calculation
            output = output.reshape(-1, output.size(-1))
            decoder_target = decoder_target.reshape(-1)
            
            loss = criterion(output, decoder_target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                input_seq = batch['input'].to(device)
                target_seq = batch['target'].to(device)
                
                decoder_input = target_seq[:, :-1]
                decoder_target = target_seq[:, 1:]
                
                output = model(input_seq, decoder_input)
                
                # Ensure output and target have matching sequence lengths
                seq_len = min(output.size(1), decoder_target.size(1))
                output = output[:, :seq_len, :]
                decoder_target = decoder_target[:, :seq_len]
                
                output = output.reshape(-1, output.size(-1))
                decoder_target = decoder_target.reshape(-1)
                
                loss = criterion(output, decoder_target)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs('models', exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'romanized_vocab': train_loader.dataset.romanized_vocab,
                'khmer_vocab': train_loader.dataset.khmer_vocab,
            }, 'models/lstm_baseline.pth')
            print(f"Saved best model with val loss: {avg_val_loss:.4f}")


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load datasets
    train_dataset = KhmerDataset('data/khmer_transliteration_train.csv', max_len=50)
    val_dataset = KhmerDataset('data/khmer_transliteration_val.csv', 
                              romanized_vocab=train_dataset.romanized_vocab,
                              khmer_vocab=train_dataset.khmer_vocab, max_len=50)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Create model
    model = LSTMSeq2Seq(
        input_vocab_size=len(train_dataset.romanized_vocab),
        output_vocab_size=len(train_dataset.khmer_vocab),
        embed_dim=128,
        hidden_dim=256,
        num_layers=2
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train
    train_lstm(model, train_loader, val_loader, num_epochs=10, lr=0.001, device=device)
