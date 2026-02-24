"""
Generate 50+ test examples demonstrating dialect/slang handling
"""

import pandas as pd
import random

def generate_test_examples():
    """Generate comprehensive test examples"""
    
    test_examples = [
        # Basic greetings and questions
        ("eng tv na?", "ឯងទៅណា?"),
        ("eng tv na te?", "ឯងទៅណាទេ?"),
        ("tv na?", "ទៅណា?"),
        ("tv na te?", "ទៅណាទេ?"),
        ("soksabay te?", "សុខសប្បាយទេ?"),
        ("soksabay na?", "សុខសប្បាយណា?"),
        ("soksabay men?", "សុខសប្បាយមែន?"),
        
        # Negations
        ("eng min tv te?", "ឯងមិនទៅទេ?"),
        ("min tv te?", "មិនទៅទេ?"),
        ("eng min tv", "ឯងមិនទៅ"),
        ("min tv", "មិនទៅ"),
        ("min", "មិន"),
        
        # Confirmations
        ("tv men", "ទៅមែន"),
        ("tv te", "ទៅទេ"),
        ("men", "មែន"),
        ("te", "ទេ"),
        ("eng tv men?", "ឯងទៅមែន?"),
        ("tv men?", "ទៅមែន?"),
        
        # Requests
        ("eng som tv te?", "ឯងសុំទៅទេ?"),
        ("som tv te?", "សុំទៅទេ?"),
        ("eng som tv na te?", "ឯងសុំទៅណាទេ?"),
        ("som tv na te?", "សុំទៅណាទេ?"),
        ("som", "សុំ"),
        
        # Common words
        ("eng", "ឯង"),
        ("tv", "ទៅ"),
        ("na", "ណា"),
        ("soksabay", "សុខសប្បាយ"),
        ("chhng", "ឈ្នះ"),
        ("chhng men?", "ឈ្នះមែន?"),
        ("chhng te?", "ឈ្នះទេ?"),
        
        # Longer sentences
        ("eng tv na te soksabay?", "ឯងទៅណាទេសុខសប្បាយ?"),
        ("eng min tv na te?", "ឯងមិនទៅណាទេ?"),
        ("eng som tv na te soksabay?", "ឯងសុំទៅណាទេសុខសប្បាយ?"),
        ("tv na men soksabay?", "ទៅណាមែនសុខសប្បាយ?"),
        ("eng tv na men soksabay?", "ឯងទៅណាមែនសុខសប្បាយ?"),
        
        # Dropped phonemes (slang variations)
        ("eng tv n?", "ឯងទៅណា?"),
        ("tv n?", "ទៅណា?"),
        ("eng tv n te?", "ឯងទៅណាទេ?"),
        ("tv n te?", "ទៅណាទេ?"),
        ("soksabay t?", "សុខសប្បាយទេ?"),
        ("soksabay n?", "សុខសប្បាយណា?"),
        ("eng min tv t?", "ឯងមិនទៅទេ?"),
        ("min tv t?", "មិនទៅទេ?"),
        
        # Punctuation variations
        ("eng tv na!", "ឯងទៅណា!"),
        ("tv na!", "ទៅណា!"),
        ("soksabay te!", "សុខសប្បាយទេ!"),
        ("eng tv na", "ឯងទៅណា"),
        ("tv na", "ទៅណា"),
        ("soksabay te", "សុខសប្បាយទេ"),
        
        # Complex combinations
        ("eng tv na te soksabay men?", "ឯងទៅណាទេសុខសប្បាយមែន?"),
        ("eng min tv na te soksabay?", "ឯងមិនទៅណាទេសុខសប្បាយ?"),
        ("eng som tv na te soksabay men?", "ឯងសុំទៅណាទេសុខសប្បាយមែន?"),
        ("tv na men soksabay te?", "ទៅណាមែនសុខសប្បាយទេ?"),
        
        # Dialectal variations (Phnom Penh)
        ("eng tv na te?", "ឯងទៅណាទេ?"),
        ("tv na te men?", "ទៅណាទេមែន?"),
        ("eng tv te soksabay?", "ឯងទៅទេសុខសប្បាយ?"),
        ("tv te soksabay na?", "ទៅទេសុខសប្បាយណា?"),
        
        # Abbreviations and slang
        ("eng tv n te?", "ឯងទៅណាទេ?"),
        ("tv n te?", "ទៅណាទេ?"),
        ("soksabay t n?", "សុខសប្បាយទេណា?"),
        ("eng min tv t?", "ឯងមិនទៅទេ?"),
        
        # Edge cases
        ("tv", "ទៅ"),
        ("na", "ណា"),
        ("te", "ទេ"),
        ("men", "មែន"),
        ("min", "មិន"),
        ("som", "សុំ"),
        ("eng", "ឯង"),
    ]
    
    # Ensure we have at least 50 examples
    while len(test_examples) < 50:
        # Duplicate and vary existing examples
        base_example = random.choice(test_examples[:30])
        test_examples.append(base_example)
    
    # Trim to exactly 50+ (keeping all unique ones)
    unique_examples = []
    seen = set()
    for example in test_examples:
        if example not in seen:
            seen.add(example)
            unique_examples.append(example)
    
    # Add a few more to ensure we have 50+
    if len(unique_examples) < 50:
        # Add variations
        variations = [
            ("eng tv na te soksabay?", "ឯងទៅណាទេសុខសប្បាយ?"),
            ("tv na te soksabay men?", "ទៅណាទេសុខសប្បាយមែន?"),
            ("eng min tv na te soksabay?", "ឯងមិនទៅណាទេសុខសប្បាយ?"),
            ("eng som tv na te soksabay?", "ឯងសុំទៅណាទេសុខសប្បាយ?"),
            ("tv na men soksabay te?", "ទៅណាមែនសុខសប្បាយទេ?"),
        ]
        for var in variations:
            if var not in seen:
                unique_examples.append(var)
                seen.add(var)
    
    return unique_examples[:60]  # Return 60 examples


def save_test_examples(output_path='test_examples.csv'):
    """Save test examples to CSV"""
    examples = generate_test_examples()
    
    df = pd.DataFrame(examples, columns=['romanized', 'khmer'])
    df.to_csv(output_path, index=False, encoding='utf-8')
    
    print(f"Generated {len(examples)} test examples")
    print(f"Saved to {output_path}")
    
    # Print sample
    print("\nSample examples:")
    for i, (romanized, khmer) in enumerate(examples[:10], 1):
        print(f"{i}. '{romanized}' → '{khmer}'")
    
    return df


if __name__ == "__main__":
    df = save_test_examples('test_examples.csv')
