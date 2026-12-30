from tokenizers import Tokenizer
import os

tokenizer_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tokenizer.json"))
tokenizer = Tokenizer.from_file(tokenizer_path)

print(f"Vocab size: {len(tokenizer.model.vocab)}")
# Print some samples from vocab
vocab = tokenizer.model.vocab
sorted_vocab = sorted(vocab.items(), key=lambda x: x[1])
for k, v in sorted_vocab[:50]:
    print(f"{k}: {v}")
