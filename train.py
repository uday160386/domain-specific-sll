"""
train.py — Main entry point to train the Small Language Model.

Usage:
    python train.py                                    # Train on built-in sample text
    python train.py --data my_text.txt                 # Train on a plain text file
    python train.py --data_dir my_project/             # Train on a whole folder (PDF, Java, YAML, JSON...)
    python train.py --data_files a.pdf b.yaml c.java   # Train on specific mixed files
    python train.py --data_dir src/ --ext .java .yaml  # Only certain types from a folder

Run `python train.py --help` for all options.
"""

import argparse
from pathlib import Path

from dataset import prepare_data, load_text, get_sample_text
from model import SmallLanguageModel, SLMConfig
from tokenizer import CharTokenizer
from trainer import Trainer, TrainConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Train a Small Language Model from scratch")

    # Data source (pick one)
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument("--data", type=str, default=None,
                            help="Path to a pre-prepared .txt training file")
    data_group.add_argument("--data_dir", type=str, default=None,
                            help="Directory to scan for training files (PDF, Java, YAML, JSON...)")
    data_group.add_argument("--data_files", nargs="+", default=None,
                            help="Specific files to ingest (any supported format)")

    parser.add_argument("--ext", nargs="+", default=None,
                        help="Extensions to include with --data_dir e.g. --ext .java .yaml .json")

    # Model architecture
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=128)

    # Training
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--resume", type=str, default=None)

    return parser.parse_args()


def load_training_text(args) -> str:
    """Load text from whichever data source was specified."""
    if args.data:
        return load_text(args.data)

    if args.data_dir or args.data_files:
        from data_ingestion import DataIngestionPipeline
        pipeline = DataIngestionPipeline()

        if args.data_dir:
            extensions = args.ext
            if extensions:
                extensions = [e if e.startswith(".") else f".{e}" for e in extensions]
            pipeline.ingest_directory(args.data_dir, extensions=extensions)
        else:
            pipeline.ingest_files(args.data_files)

        if not pipeline.documents:
            raise ValueError("No text extracted from provided files/directory.")

        pipeline.print_summary()
        Path("data").mkdir(exist_ok=True)
        pipeline.save("data/combined_training.txt")
        return pipeline.combined_text()

    # Default: built-in sample
    print("[Data] No source provided. Using built-in Shakespeare sample.")
    print("[Data] Pass --data file.txt  OR  --data_dir folder/  OR  --data_files a.pdf b.java\n")
    return get_sample_text()


def main():
    args = parse_args()

    print("\n" + "=" * 60)
    print("        Small Language Model — Training")
    print("=" * 60 + "\n")

    # 1. Load text
    text = load_training_text(args)
    print(f"\n[Data] Total characters: {len(text):,}\n")

    # 2. Tokenizer
    Path("checkpoints").mkdir(exist_ok=True)
    tokenizer = CharTokenizer()
    tokenizer.train(text)
    tokenizer.save("checkpoints/tokenizer.json")

    # 3. DataLoaders
    train_cfg = TrainConfig(
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seq_len=args.seq_len,
    )

    train_loader, val_loader = prepare_data(
        text=text,
        tokenizer=tokenizer,
        seq_len=train_cfg.seq_len,
        val_split=train_cfg.val_split,
        batch_size=train_cfg.batch_size,
    )

    # 4. Model
    model_cfg = SLMConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        max_seq_len=args.seq_len,
    )

    model = SmallLanguageModel(model_cfg)
    n_params = model_cfg.num_params(model)
    print(f"\n[Model] Layers={model_cfg.n_layers}  d={model_cfg.d_model}  "
          f"heads={model_cfg.n_heads}  vocab={model_cfg.vocab_size}  params={n_params}\n")

    # 5. Train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        train_config=train_cfg,
        tokenizer=tokenizer,
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    trainer.train()

    print("\nDone! Model saved in checkpoints/")
    print("Generate text: python generate.py\n")


if __name__ == "__main__":
    main()
