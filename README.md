# DIY LLM: From Scratch to LLaMA Architecture

This project is a hands-on implementation of the core principles of Large Language Models (LLMs), specifically following the **LLaMA 2 architecture** as described in the *Happy-LLM* tutorial by Datawhale.

The goal is to understand how to build, tokenize, and train a small-scale language model from the ground up using PyTorch.

## 🚀 Project Roadmap

The implementation is divided into three distinct phases:

### Phase 1: Tokenizer Training
Before a model can process text, we need to convert raw text into numerical tokens.
- **Mechanism**: Byte Pair Encoding (BPE).
- **Task**: Train a tokenizer on a custom corpus to generate a `tokenizer.json` file.
- **Location**: `phase1_tokenizer/`

### Phase 2: Model Architecture
Implementing the mathematical "soul" of the LLaMA architecture.
- **Key Components**:
    - **RMSNorm**: Root Mean Square Layer Normalization for efficient training.
    - **RoPE (Rotary Positional Embedding)**: To inject relative positional information.
    - **SwiGLU**: An advanced activation function for improved non-linearity.
    - **Multi-Head Attention**: The core mechanism for capturing dependencies.
- **Location**: `phase2_model/`

### Phase 3: Training Loop
Bringing everything together to teach the model how to predict the next token.
- **Mechanism**: Causal Language Modeling (Next Token Prediction).
- **Hardware Auto-detection**: Automatically switches between `CUDA` (NVIDIA), `MPS` (Apple Silicon), and `CPU`.
- **Location**: `phase3_training/`

---

## 🛠️ Setup & Installation

### Prerequisites
- Python 3.15+
- PyTorch (with CUDA or MPS support recommended)
- `tokenizers` library

### Environment Setup
```bash
# Create and activate environment
conda create -n diy_llm python=3.15.3 -y
conda activate diy_llm

# Install dependencies
pip install torch tokenizers
```

## 🏃 How to Reproduce

Follow these steps in order:

### 1. Train the Tokenizer
```bash
cd phase1_tokenizer
python train_tokenizer.py

# test
python ./test/test_tokenizer_encode_fixed.py
```

### 2. Run the Training Pipeline
This will load the tokenizer, initialize the LLaMA-style model, and start the training loop.
```bash
cd ../phase3_training
python train.py

# tensorboard ( use the `tensorboard` package installed in your current environment )
/opt/anaconda3/envs/diy_llm/bin/python -m tensorboard.main --logdir=phase3_training/runs
```

## 📊 Hardware Requirements
| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **GPU** | 4GB VRAM | 8GB+ VRAM (RTX 3060+) |
| **Memory** | 8GB RAM | 16GB+ RAM |
| **Storage** | 500MB | 2GB+ |

## 📜 License
This project is for educational purposes. Inspired by the [Datawhale Happy-LLM](https://github.com/datawhalechina/happy-llm) project.
