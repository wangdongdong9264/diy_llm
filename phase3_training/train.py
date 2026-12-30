import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import sys
from torch.utils.tensorboard import SummaryWriter

# Add parent directories to path to import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import config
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
    device = get_device()
    print(f"Using device: {device}")

    # 0. TensorBoard Setup
    log_dir = os.path.join(os.path.dirname(__file__), "runs")
    writer = SummaryWriter(log_dir=log_dir)

    # 1. Load Tokenizer
    if not os.path.exists(config.TOKENIZER_PATH):
        print(f"Error: Tokenizer not found at {config.TOKENIZER_PATH}. Please run phase1 first.")
        return
    tokenizer = Tokenizer.from_file(config.TOKENIZER_PATH)

    # 2. Load Dataset
    dataset = TextDataset(tokenizer, config.CORPUS_PATH, config.MAX_SEQ_LEN)
    dataloader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)

    # 3. Initialize Model
    model = LLaMA(
        vocab_size=config.VOCAB_SIZE,
        dim=config.DIM,
        n_layers=config.N_LAYERS,
        n_heads=config.N_HEADS,
        intermediate_dim=config.INTERMEDIATE_DIM,
        max_seq_len=config.MAX_SEQ_LEN
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=config.LR)
    criterion = nn.CrossEntropyLoss()

    # 4. Training Loop
    model.train()
    print("Starting training...")
    for epoch in range(config.EPOCHS):
        total_loss = 0
        for batch_idx, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            logits = model(x)
            
            # logits shape: [B, S, V]
            # target shape: [B, S]
            loss = criterion(logits.view(-1, config.VOCAB_SIZE), y.view(-1))
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{config.EPOCHS}], Loss: {avg_loss:.4f}")
        writer.add_scalar("Loss/train", avg_loss, epoch)

    # 5. Save Model
    torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
    print(f"Training complete. Model saved to {config.MODEL_SAVE_PATH}")
    writer.close()

if __name__ == "__main__":
    train()
