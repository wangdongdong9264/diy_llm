from tokenizers import Tokenizer
import os

tokenizer_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tokenizer.json"))
tokenizer = Tokenizer.from_file(tokenizer_path)

# The tokenizer is ready to use immediately after loading.
text = "Hello world"
encoded = tokenizer.encode(text)

print(f"Text: {text}")
print(f"Tokens: {encoded.tokens}")
print(f"IDs: {encoded.ids}")
