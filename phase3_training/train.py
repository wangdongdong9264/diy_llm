import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import sys
import os

# Add parent directories to path to import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from phase2_model.model import LLaMA
from phase3_training.dataset import TextDataset
from tokenizers import Tokenizer

def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"

def train():
    # Hyperparameters
    VOCAB_SIZE = 100  # Should match tokenizer
    DIM = 128
    N_LAYERS = 4
    N_HEADS = 4
    INTERMEDIATE_DIM = 512
    MAX_SEQ_LEN = 64
    BATCH_SIZE = 8
    LR = 1e-3
    EPOCHS = 10
    
    device = get_device()
    print(f"Using device: {device}")

    # 1. Load Tokenizer
    tokenizer_path = "../phase1_tokenizer/tokenizer.json"
    if not os.path.exists(tokenizer_path):
        print("Error: Tokenizer not found. Please run phase1 first.")
        return
    tokenizer = Tokenizer.from_file(tokenizer_path)

    # 2. Load Dataset
    corpus_path = "../phase1_tokenizer/data/corpus.txt"
    dataset = TextDataset(tokenizer, corpus_path, MAX_SEQ_LEN)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 3. Initialize Model
    model = LLaMA(
        vocab_size=VOCAB_SIZE,
        dim=DIM,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        intermediate_dim=INTERMEDIATE_DIM,
        max_seq_len=MAX_SEQ_LEN
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    # 4. Training Loop
    model.train()
    print("Starting training...")
    for epoch in range(EPOCHS):
        total_loss = 0
        for batch_idx, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            logits = model(x)
            
            # logits shape: [B, S, V]
            # target shape: [B, S]
            loss = criterion(logits.view(-1, VOCAB_SIZE), y.view(-1))
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {avg_loss:.4f}")

    # 5. Save Model
    torch.save(model.state_dict(), "llama_model.pth")
    print("Training complete. Model saved to llama_model.pth")

if __name__ == "__main__":
    train()
