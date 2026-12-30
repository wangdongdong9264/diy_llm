
try:
    from tokenizers import Tokenizer
    print("Direct import successful")
except Exception as e:
    print(f"Direct import failed: {e}")

try:
    from tokenizers.tokenizers import Tokenizer
    print("Submodule import successful")
except Exception as e:
    print(f"Submodule import failed: {e}")

try:
    import tokenizers.trainers
    print("Trainers import successful")
except Exception as e:
    print(f"Trainers import failed: {e}")
