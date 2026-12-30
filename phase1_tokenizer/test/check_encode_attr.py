from tokenizers import Tokenizer
import os

tokenizer_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tokenizer.json"))
tokenizer = Tokenizer.from_file(tokenizer_path)

print(f"Has encode: {'encode' in dir(tokenizer)}")
try:
    print(f"encode type: {type(getattr(tokenizer, 'encode'))}")
except Exception as e:
    print(f"Error getting encode: {e}")
