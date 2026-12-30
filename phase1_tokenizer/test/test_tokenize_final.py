from tokenizers import Tokenizer
import os

tokenizer_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tokenizer.json"))
tokenizer = Tokenizer.from_file(tokenizer_path)
compiled = tokenizer.compile()

text = "Hello world"
tokens = compiled.tokenize(text)

print(f"Text: {text}")
print(f"Tokens: {tokens}")

encoded = compiled.encode(text)
print(f"IDs: {encoded.ids}")
