# 🧠 Small Language Model (SLM) — From Scratch

A fully functional, minimal Small Language Model built from scratch in pure PyTorch.
No magic frameworks — just clear, readable code so you can see exactly how it works.

---

## 📁 Project Structure

```
slm_project/
│
├── model.py          ← Transformer architecture (attention, FFN, blocks)
├── tokenizer.py      ← Character-level tokenizer with special tokens
├── dataset.py        ← Data loading, tokenizing, train/val split
├── trainer.py        ← Training loop, LR schedule, checkpointing
├── train.py          ← Main entry point for training
├── generate.py       ← Text generation / inference
│
├── data/             ← Put your .txt training files here
├── checkpoints/      ← Saved model weights go here
├── logs/             ← Loss history JSON files
│
└── requirements.txt
```

---

## ⚙️ Setup

```bash
# 1. Create a virtual environment
python -m venv venv
source venv/bin/activate      # Linux/Mac

conda create --name myenv python==3.10
conda init zsh
conda activate myenv

# venv\Scripts\activate       # Windows

# 2. Install dependencies
pip install -r requirements.txt

conda install --file requirements.txt
```

---

## 🚀 Quick Start

### Train on built-in sample text (Shakespeare)

```bash
python train.py
```

### Train on your own text

```bash
python train.py --data_dir my_project/
python train.py --data_files a.pdf b.yaml c.java d.json
python train.py --data_dir src/ --ext .java .json
```

### Generate text after training

```bash
# Interactive mode
python generate.py

# Single prompt
python generate.py --prompt "To be or not"

# More creative (high temp)
python generate.py --prompt "Once upon a time" --temp 1.2

# More focused (low temp)
python generate.py --prompt "The meaning of life" --temp 0.3
```

---

## 🎛️ Training Options

```
--data         Path to your .txt training file
--epochs       Number of training epochs (default: 10)
--batch_size   Batch size (default: 32)
--lr           Learning rate (default: 3e-4)
--d_model      Embedding size (default: 256)
--n_layers     Transformer layers (default: 6)
--n_heads      Attention heads (default: 8)
--seq_len      Context window length (default: 128)
--resume       Resume from checkpoint path
```

### Example: Train a bigger model

```bash
python train.py --data data/my_text.txt --d_model 512 --n_layers 12 --n_heads 8 --epochs 20
```

---

## M1

Recommended settings for M1:
Model sizeCommand

Fast experiment
python train.py --d_model 128 --n_layers 4
Balanced
python train.py --d_model 256 --n_layers 6 (default)
Full quality
python train.py --d_model 512 --n_layers 12 --batch_size 64

## 🏗️ Architecture Overview

```
Input Token IDs  (B, T)
       │
       ▼
Token Embedding  +  Positional Embedding
       │
       ▼
┌─────────────────────────┐
│   Transformer Block  ×N  │
│                         │
│  ┌─ RMSNorm            │
│  ├─ Causal Self-Attention│  ← "How do tokens relate?"
│  └─ Residual Add        │
│                         │
│  ┌─ RMSNorm            │
│  ├─ Feed-Forward (FFN)  │  ← "What does each token mean?"
│  └─ Residual Add        │
└─────────────────────────┘
       │
       ▼
  RMSNorm → Linear Head
       │
       ▼
  Logits  (B, T, vocab_size)
       │
       ▼
  Next Token Probabilities
```

---

## 📊 Model Size Guide

| Config               | Params | GPU Needed  | Train Time |
|----------------------|--------|-------------|------------|
| Tiny  (d=128, L=4)   | ~3M    | CPU / Colab | Minutes    |
| Small (d=256, L=6)   | ~10M   | Any GPU     | 30–60 min  |
| Medium (d=512, L=12) | ~50M   | RTX 3060+   | Few hours  |
| Large (d=768, L=12)  | ~117M  | RTX 3090+   | Many hours |

---

## 💡 Tips for Custom Domain SLMs

### Coding assistant

```bash
# Collect Python files, concatenate into one big text file
find . -name "*.py" | xargs cat > data/python_code.txt
python train.py --data data/python_code.txt --seq_len 256
```

### Documentation / Q&A bot

```bash
# Export your docs to plain text
python train.py --data data/docs.txt --d_model 384 --n_layers 8
```

### Creative writing

```bash
# Use books, stories, scripts
python train.py --data data/stories.txt --epochs 20
```

---

## 🔬 Key Concepts in the Code

| File           | Key Concept                                             |
|----------------|---------------------------------------------------------|
| `model.py`     | `CausalSelfAttention` — how tokens attend to each other |
| `model.py`     | `RMSNorm` — stabilizes training                         |
| `model.py`     | `generate()` — temperature + top-k sampling             |
| `trainer.py`   | `cosine_lr_schedule()` — warm up then decay LR          |
| `dataset.py`   | Sliding window over tokens                              |
| `tokenizer.py` | Character → integer mapping                             |

---

## 📚 Learn More

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Original transformer paper
- [Andrej Karpathy's nanoGPT](https://github.com/karpathy/nanoGPT) — Minimalist GPT
- [Andrej Karpathy's makemore](https://github.com/karpathy/makemore) — Building up LMs step by step
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — Visual explanation

---

## 🧪 Experiment Ideas

1. **Change the dataset** — train on code, song lyrics, recipes, etc.
2. **Scale up** — increase `d_model` and `n_layers` to see quality improve
3. **Tune temperature** — experiment with 0.3 vs 0.8 vs 1.5 during generation
4. **Add top-p sampling** — modify `generate()` in `model.py`
5. **Swap tokenizer** — replace CharTokenizer with HuggingFace's BPE tokenizer

---

Happy training! 🎉

/opt/homebrew/Caskroom/miniconda/base/envs/pytorch_env/bin/python3 train.py --d_model 512 --n_layers 12 --batch_size 64
--data_dir data/