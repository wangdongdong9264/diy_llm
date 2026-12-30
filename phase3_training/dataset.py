import torch
from torch.utils.data import Dataset

class TextDataset(Dataset):
    def __init__(self, tokenizer, text_file, max_seq_len):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        with open(text_file, 'r', encoding='utf-8') as f:
            text = f.read()
        
        self.encoded = tokenizer.encode(text).ids
        
    def __len__(self):
        return len(self.encoded) - self.max_seq_len

    def __getitem__(self, idx):
        chunk = self.encoded[idx : idx + self.max_seq_len + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y
