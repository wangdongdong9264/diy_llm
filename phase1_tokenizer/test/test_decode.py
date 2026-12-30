from tokenizers import Tokenizer
import os

tokenizer_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tokenizer.json"))
tokenizer = Tokenizer.from_file(tokenizer_path)
compiled = tokenizer.compile()

text = "Hello world"
encoded = compiled.encode(text)
ids = encoded.ids

print(f"IDs: {ids}")
decoded_text = compiled.decode(ids)
print(f"Decoded text: {decoded_text}")
