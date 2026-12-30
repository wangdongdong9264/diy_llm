from tokenizers import Tokenizer
import os

tokenizer_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tokenizer.json"))
tokenizer = Tokenizer.from_file(tokenizer_path)
compiled = tokenizer.compile()

print(f"Available methods: {dir(tokenizer)}")

try:
    encoded_list = compiled.encode_batch(["Hello world"])
    print(f"encode_batch result: {encoded_list}")
    print(f"First encoding tokens: {compiled.decode_tokens(encoded_list[0].ids)}")
    print(f"First encoding IDs: {encoded_list[0].ids}")
except Exception as e:
    print(f"encode_batch failed: {e}")
