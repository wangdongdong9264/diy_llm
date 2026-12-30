from tokenizers import Tokenizer
import os

tokenizer_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tokenizer.json"))
tokenizer = Tokenizer.from_file(tokenizer_path)
compiled = tokenizer.compile()

text = "Hello world"
encoded = compiled.encode(text)

print(f"Text: {text}")
print(f"IDs: {encoded.ids}")
print(f"Decoded tokens: {compiled.decode_tokens(encoded.ids)}")
