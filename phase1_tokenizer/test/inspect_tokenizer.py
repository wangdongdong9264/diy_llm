from tokenizers import Tokenizer
import os

tokenizer_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tokenizer.json"))
tokenizer = Tokenizer.from_file(tokenizer_path)

print(f"Tokenizer object: {tokenizer}")
print(f"Available methods: {dir(tokenizer)}")
