import os

# Get the project root directory
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__)))

# Paths
TOKENIZER_PATH = os.path.join(PROJECT_ROOT, "phase1_tokenizer", "tokenizer.json")
CORPUS_PATH = os.path.join(PROJECT_ROOT, "phase1_tokenizer", "data", "corpus.txt")
MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "phase3_training", "llama_model.pth")

# Tokenizer Config
VOCAB_SIZE = 100

# Model Architecture Config
DIM = 128
N_LAYERS = 4
N_HEADS = 4
INTERMEDIATE_DIM = 512
MAX_SEQ_LEN = 64

# Training Config
BATCH_SIZE = 8
LR = 1e-3
EPOCHS = 10
