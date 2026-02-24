"""
Data Collection and Preprocessing for Khmer Transliteration Dataset
Handles data cleaning, normalization, and dataset creation
"""

import pandas as pd
import re
import numpy as np
from typing import List, Tuple
import os
import argparse

class KhmerDataPreprocessor:
    """Preprocesses Romanized Khmer to Khmer script pairs"""
    
    def __init__(self):
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        self.emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map symbols
            "\U0001F1E0-\U0001F1FF"  # flags
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "]+", flags=re.UNICODE
        )
    
    def clean_text(self, text: str) -> str:
        """Remove URLs, emojis, and normalize whitespace"""
        if pd.isna(text) or not isinstance(text, str):
            return ""
        
        # Remove URLs
        text = self.url_pattern.sub('', text)
        
        # Remove emojis
        text = self.emoji_pattern.sub('', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove non-printable characters except Khmer Unicode range
        text = re.sub(r'[^\x20-\x7E\u1780-\u17FF\u19E0-\u19FF]', '', text)
        
        return text
    
    def is_mixed_language(self, text: str, khmer_text: str) -> bool:
        """Check if text contains mixed languages (more than 30% non-Khmer)"""
        if not text or not khmer_text:
            return True
        
        # Check Romanized text for excessive English
        words = text.split()
        if len(words) == 0:
            return True
        
        khmer_unicode_chars = len(re.findall(r'[\u1780-\u17FF]', text))
        total_chars = len(text.replace(' ', ''))
        
        # If Romanized text has Khmer Unicode, it's mixed
        if khmer_unicode_chars > 0:
            return True
        
        # Check Khmer text for excessive non-Khmer
        khmer_chars = len(re.findall(r'[\u1780-\u17FF]', khmer_text))
        total_khmer_chars = len(khmer_text.replace(' ', ''))
        
        if total_khmer_chars == 0:
            return True
        
        khmer_ratio = khmer_chars / total_khmer_chars if total_khmer_chars > 0 else 0
        return khmer_ratio < 0.7
    
    def normalize_romanized(self, text: str) -> str:
        """Normalize common spelling variants in Romanized Khmer"""
        text = text.lower().strip()
        
        # Common variations
        replacements = {
            r'\beng\b': 'eng',  # ឯង
            r'\btv\b': 'tv',    # ទៅ
            r'\bna\b': 'na',    # ណា
            r'\bsoksabay\b': 'soksabay',  # សុខសប្បាយ
            r'\bsom\b': 'som',  # សុំ
            r'\bte\b': 'te',    # ទេ
            r'\bmin\b': 'min',  # មិន
            r'\bmen\b': 'men',  # មែន
            r'\bchhng\b': 'chhng',  # ឈ្នះ
            r'\bchhng\b': 'chhng',  # ឈ្នះ
        }
        
        # Normalize repeated characters (e.g., "naaa" -> "na")
        text = re.sub(r'(.)\1{2,}', r'\1', text)
        
        return text

    def load_parallel_pairs(self, input_path: str) -> pd.DataFrame:
        """
        Load parallel romanized->khmer pairs from:
        - CSV: must have columns romanized, khmer (or first 2 columns)
        - TXT: one pair per line, separated by TAB or '|||'
               example: eng tv na?\\tឯងទៅណា?
               example: eng tv na?|||ឯងទៅណា?
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(
                f"Input file not found: {input_path}\n"
                "Tip: pass the real absolute path, e.g.\n"
                "  ./run.sh --step preprocess --input \"/Users/macbookpro/Downloads/khmer_pairs.csv\""
            )
        ext = os.path.splitext(input_path)[1].lower()
        if ext == ".csv":
            df = pd.read_csv(input_path)
            lower_cols = {c.lower().strip(): c for c in df.columns}
            # Support: romanized/romanization (input) and khmer (output)
            roman_col = lower_cols.get("romanized") or lower_cols.get("romanization")
            khmer_col = lower_cols.get("khmer")
            if roman_col and khmer_col:
                # Correct order: romanized (Romanization) -> input, khmer (Khmer script) -> target
                df = df[[roman_col, khmer_col]].copy()
                df.columns = ["romanized", "khmer"]
                return df
            if df.shape[1] >= 2:
                # Guess by content: column with Khmer script (U+1780–17FF) is khmer
                c0, c1 = df.iloc[:, 0].astype(str), df.iloc[:, 1].astype(str)
                has_khmer_0 = c0.str.contains(r"[\u1780-\u17FF]", regex=True).any()
                has_khmer_1 = c1.str.contains(r"[\u1780-\u17FF]", regex=True).any()
                if has_khmer_0 and not has_khmer_1:
                    df = df.iloc[:, [1, 0]].copy()  # col0=Khmer, col1=Romanization
                else:
                    df = df.iloc[:, :2].copy()
                df.columns = ["romanized", "khmer"]
                return df
            raise ValueError("CSV must contain romanized/romanization and khmer columns (or at least 2 columns).")

        # TXT parsing (tab or |||)
        pairs = []
        with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if "\t" in line:
                    a, b = line.split("\t", 1)
                elif "|||" in line:
                    a, b = line.split("|||", 1)
                else:
                    # Unsupported line format; skip
                    continue
                pairs.append((a.strip(), b.strip()))
        if not pairs:
            raise ValueError("No pairs found in TXT. Use TAB or '|||' as delimiter per line.")
        return pd.DataFrame(pairs, columns=["romanized", "khmer"])

    def preprocess_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean, normalize, deduplicate a romanized/khmer DataFrame."""
        if "romanized" not in df.columns or "khmer" not in df.columns:
            raise ValueError("DataFrame must have columns: romanized, khmer")

        df = df[["romanized", "khmer"]].copy()
        df["romanized"] = df["romanized"].astype(str)
        df["khmer"] = df["khmer"].astype(str)

        # Clean
        df["romanized"] = df["romanized"].apply(self.clean_text)
        df["khmer"] = df["khmer"].apply(self.clean_text)

        # Remove mixed-language / broken rows
        df["is_mixed"] = df.apply(
            lambda row: self.is_mixed_language(row["romanized"], row["khmer"]),
            axis=1,
        )
        df = df[~df["is_mixed"]].drop(columns=["is_mixed"])

        # Normalize romanized text
        df["romanized"] = df["romanized"].apply(self.normalize_romanized)

        # Remove empty
        df = df[(df["romanized"].str.len() > 0) & (df["khmer"].str.len() > 0)]

        # Remove duplicates
        df = df.drop_duplicates(subset=["romanized", "khmer"]).reset_index(drop=True)
        return df

    def create_dataset_from_file(self, input_path: str, output_path: str) -> pd.DataFrame:
        """Load your file (csv/txt), preprocess, and save as CSV (romanized,khmer)."""
        df = self.load_parallel_pairs(input_path)
        df = self.preprocess_df(df)
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        df.to_csv(output_path, index=False, encoding="utf-8")
        print(f"Loaded {len(df)} cleaned pairs from {input_path}")
        print(f"Saved cleaned dataset to {output_path}")
        return df
    
    def create_sample_dataset(self, output_path: str = 'data/khmer_transliteration.csv', 
                             num_samples: int = 10000):
        """
        Create a sample dataset with common Romanized Khmer patterns.
        In production, this would scrape from social media APIs.
        """
        # Common Romanized Khmer to Khmer script mappings
        # Based on Phnom Penh dialect and informal usage
        sample_pairs = [
            # Greetings and common phrases
            ("soksabay te?", "សុខសប្បាយទេ?"),
            ("soksabay na?", "សុខសប្បាយណា?"),
            ("eng tv na?", "ឯងទៅណា?"),
            ("eng tv na te?", "ឯងទៅណាទេ?"),
            ("tv na?", "ទៅណា?"),
            ("tv na te?", "ទៅណាទេ?"),
            ("eng tv na men?", "ឯងទៅណាមែន?"),
            ("tv na men?", "ទៅណាមែន?"),
            
            # Questions
            ("eng min tv te?", "ឯងមិនទៅទេ?"),
            ("min tv te", "មិនទៅទេ"),
            ("eng tv te?", "ឯងទៅទេ?"),
            ("tv te?", "ទៅទេ?"),
            ("eng som tv te?", "ឯងសុំទៅទេ?"),
            ("som tv te?", "សុំទៅទេ?"),
            
            # Responses
            ("tv men", "ទៅមែន"),
            ("tv te", "ទៅទេ"),
            ("min tv", "មិនទៅ"),
            ("tv", "ទៅ"),
            ("te", "ទេ"),
            ("men", "មែន"),
            ("min", "មិន"),
            
            # Common words
            ("eng", "ឯង"),
            ("som", "សុំ"),
            ("soksabay", "សុខសប្បាយ"),
            ("chhng", "ឈ្នះ"),
            ("chhng men?", "ឈ្នះមែន?"),
            ("chhng te?", "ឈ្នះទេ?"),
            
            # Longer sentences
            ("eng tv na te soksabay?", "ឯងទៅណាទេសុខសប្បាយ?"),
            ("eng min tv na te?", "ឯងមិនទៅណាទេ?"),
            ("eng som tv na te?", "ឯងសុំទៅណាទេ?"),
            ("tv na men soksabay?", "ទៅណាមែនសុខសប្បាយ?"),
            
            # Variations with dropped phonemes
            ("eng tv n?", "ឯងទៅណា?"),
            ("tv n?", "ទៅណា?"),
            ("eng tv n te?", "ឯងទៅណាទេ?"),
            ("soksabay t?", "សុខសប្បាយទេ?"),
            ("soksabay n?", "សុខសប្បាយណា?"),
            
            # Slang and abbreviations
            ("eng tv na?", "ឯងទៅណា?"),
            ("tv na?", "ទៅណា?"),
            ("eng min tv", "ឯងមិនទៅ"),
            ("min tv", "មិនទៅ"),
            
            # More complex sentences
            ("eng tv na te soksabay men?", "ឯងទៅណាទេសុខសប្បាយមែន?"),
            ("eng som tv na te soksabay?", "ឯងសុំទៅណាទេសុខសប្បាយ?"),
            ("eng min tv na te soksabay?", "ឯងមិនទៅណាទេសុខសប្បាយ?"),
            
            # Numbers and common phrases
            ("eng tv na te?", "ឯងទៅណាទេ?"),
            ("tv na men?", "ទៅណាមែន?"),
            ("eng tv te?", "ឯងទៅទេ?"),
            ("tv te men?", "ទៅទេមែន?"),
        ]
        
        # Expand dataset with variations
        expanded_pairs = []
        
        # Add original pairs
        expanded_pairs.extend(sample_pairs)
        
        # Generate variations
        for romanized, khmer in sample_pairs:
            # Add with different punctuation
            expanded_pairs.append((romanized.replace('?', ''), khmer.replace('?', '')))
            expanded_pairs.append((romanized.replace('?', '!'), khmer.replace('?', '!')))
            
            # Add with extra spaces normalized
            expanded_pairs.append((' '.join(romanized.split()), ' '.join(khmer.split())))
        
        # Add more dialectal variations
        dialect_variations = [
            ("eng tv na?", "ឯងទៅណា?"),
            ("eng tv na te?", "ឯងទៅណាទេ?"),
            ("eng tv na men?", "ឯងទៅណាមែន?"),
            ("tv na te?", "ទៅណាទេ?"),
            ("tv na men?", "ទៅណាមែន?"),
            ("eng min tv te?", "ឯងមិនទៅទេ?"),
            ("min tv te?", "មិនទៅទេ?"),
            ("eng som tv te?", "ឯងសុំទៅទេ?"),
            ("som tv te?", "សុំទៅទេ?"),
            ("soksabay te?", "សុខសប្បាយទេ?"),
            ("soksabay na?", "សុខសប្បាយណា?"),
            ("soksabay men?", "សុខសប្បាយមែន?"),
        ]
        
        expanded_pairs.extend(dialect_variations)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_pairs = []
        for pair in expanded_pairs:
            if pair not in seen:
                seen.add(pair)
                unique_pairs.append(pair)
        
        # Repeat to reach target size
        while len(unique_pairs) < num_samples:
            # Add variations of existing pairs
            base_pairs = unique_pairs[:len(sample_pairs)]
            for romanized, khmer in base_pairs:
                # Add slight variations
                if len(unique_pairs) >= num_samples:
                    break
                unique_pairs.append((romanized, khmer))
                
                # Add with different capitalization
                if len(unique_pairs) >= num_samples:
                    break
                unique_pairs.append((romanized.upper(), khmer))
        
        # Trim to exact size
        unique_pairs = unique_pairs[:num_samples]
        
        # Create DataFrame
        df = pd.DataFrame(unique_pairs, columns=['romanized', 'khmer'])
        
        # Clean data
        df['romanized'] = df['romanized'].apply(self.clean_text)
        df['khmer'] = df['khmer'].apply(self.clean_text)
        
        # Remove mixed language pairs
        df['is_mixed'] = df.apply(
            lambda row: self.is_mixed_language(row['romanized'], row['khmer']), 
            axis=1
        )
        df = df[~df['is_mixed']].drop(columns=['is_mixed'])
        
        # Normalize Romanized text
        df['romanized'] = df['romanized'].apply(self.normalize_romanized)
        
        # Remove empty rows
        df = df[(df['romanized'].str.len() > 0) & (df['khmer'].str.len() > 0)]
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['romanized', 'khmer'])
        
        # Reset index
        df = df.reset_index(drop=True)
        
        # Create output directory
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        
        # Save to CSV
        df.to_csv(output_path, index=False, encoding='utf-8')
        
        print(f"Created dataset with {len(df)} samples")
        print(f"Saved to {output_path}")
        
        return df
    
    def split_dataset(self, csv_path: str, train_ratio: float = 0.8, 
                     val_ratio: float = 0.1, test_ratio: float = 0.1):
        """Split dataset into train, validation, and test sets"""
        df = pd.read_csv(csv_path)
        if len(df) == 0:
            raise ValueError(f"No data rows in {csv_path}. Check preprocessing and column names (romanized/romanization, khmer).")

        # Shuffle
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        n = len(df)
        train_end = max(1, int(n * train_ratio))
        val_end = min(n, train_end + max(1, int(n * val_ratio)))
        train_df = df[:train_end]
        val_df = df[train_end:val_end]
        test_df = df[val_end:]
        
        # Save splits
        base_path = csv_path.replace('.csv', '')
        train_df.to_csv(f'{base_path}_train.csv', index=False, encoding='utf-8')
        val_df.to_csv(f'{base_path}_val.csv', index=False, encoding='utf-8')
        test_df.to_csv(f'{base_path}_test.csv', index=False, encoding='utf-8')
        
        print(f"Train: {len(train_df)} samples")
        print(f"Val: {len(val_df)} samples")
        print(f"Test: {len(test_df)} samples")
        
        return train_df, val_df, test_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khmer transliteration dataset builder")
    parser.add_argument("--input", type=str, default=None,
                        help="Path to your dataset (.csv with romanized,khmer columns OR .txt with TAB/||| delimiter).")
    parser.add_argument("--output", type=str, default="data/khmer_transliteration.csv",
                        help="Where to save the cleaned CSV (romanized,khmer).")
    parser.add_argument("--num_samples", type=int, default=10000,
                        help="If --input is not provided, generate this many synthetic samples.")
    args = parser.parse_args()

    preprocessor = KhmerDataPreprocessor()

    if args.input:
        preprocessor.create_dataset_from_file(args.input, args.output)
    else:
        preprocessor.create_sample_dataset(args.output, num_samples=args.num_samples)

    # Split dataset
    preprocessor.split_dataset(args.output)
