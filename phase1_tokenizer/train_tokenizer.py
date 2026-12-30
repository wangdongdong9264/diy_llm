import os
import sys
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

# Add parent directory to path to import config
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

def train_tokenizer(corpus_path, vocab_size=config.VOCAB_SIZE):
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
    output_path = config.TOKENIZER_PATH
    tokenizer.save(output_path)
    print(f"Tokenizer trained and saved to {output_path}")
    return output_path

if __name__ == "__main__":
    if os.path.exists(config.CORPUS_PATH):
        train_tokenizer(config.CORPUS_PATH)
    else:
        print(f"Error: {config.CORPUS_PATH} not found.")
