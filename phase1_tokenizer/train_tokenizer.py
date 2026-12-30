import os
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

def train_tokenizer(corpus_path, vocab_size=100):
    print(f"Training tokenizer on {corpus_path}...")
    
    # Initialize a BPE tokenizer
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    
    # Initialize the trainer
    trainer = BpeTrainer(
        vocab_size=vocab_size, 
        special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"]
    )
    
    # Train the tokenizer
    files = [corpus_path]
    tokenizer.train(files, trainer)
    
    # Save the tokenizer
    output_path = "tokenizer.json"
    tokenizer.save(output_path)
    print(f"Tokenizer trained and saved to {output_path}")
    return output_path

if __name__ == "__main__":
    corpus_file = "data/corpus.txt"
    if os.path.exists(corpus_file):
        train_tokenizer(corpus_file)
    else:
        print(f"Error: {corpus_file} not found.")
