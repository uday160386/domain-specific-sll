"""
generate.py — Load a trained SLM checkpoint and generate text.

Usage:
    python generate.py                                    # Interactive mode
    python generate.py --prompt "To be or not"           # Single generation
    python generate.py --prompt "Hello" --temp 1.2       # More creative
    python generate.py --prompt "Hello" --temp 0.3       # More focused
    python generate.py --checkpoint checkpoints/best_model.pt
"""

import argparse
import torch
from pathlib import Path

from tokenizer import CharTokenizer
from model import SmallLanguageModel, SLMConfig


def load_model_and_tokenizer(checkpoint_path: str, tokenizer_path: str, device: torch.device):
    """Load a saved model checkpoint and tokenizer."""
    # Load tokenizer
    tokenizer = CharTokenizer()
    tokenizer.load(tokenizer_path)

    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg_dict = ckpt["model_config"]
    model_cfg = SLMConfig(**cfg_dict)

    model = SmallLanguageModel(model_cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    step = ckpt.get("global_step", "?")
    val_loss = ckpt.get("best_val_loss", "?")
    print(f"[Generate] Loaded checkpoint (step={step}, val_loss={val_loss:.4f})")

    return model, tokenizer


def generate_text(
        model: SmallLanguageModel,
        tokenizer: CharTokenizer,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        device: torch.device,
) -> str:
    """Generate text from a prompt."""
    prompt_ids = tokenizer.encode(prompt, add_bos=False)
    if not prompt_ids:
        prompt_ids = [tokenizer.bos_id]

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_id=tokenizer.eos_id,
        )

    full_output = tokenizer.decode(output_ids[0].tolist(), skip_special=True)
    return full_output


def interactive_mode(model, tokenizer, args, device):
    """Run an interactive generation loop."""
    print("\n" + "=" * 60)
    print("  Small Language Model — Interactive Generation")
    print("  Type your prompt and press Enter. Ctrl+C to quit.")
    print("=" * 60 + "\n")

    while True:
        try:
            prompt = input("Prompt> ").strip()
            if not prompt:
                continue

            print("\nGenerating...\n")
            result = generate_text(
                model, tokenizer, prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temp,
                top_k=args.top_k,
                device=device,
            )
            print("-" * 60)
            print(result)
            print("-" * 60 + "\n")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break


def parse_args():
    parser = argparse.ArgumentParser(description="Generate text with a trained SLM")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--tokenizer", type=str, default="checkpoints/tokenizer.json")
    parser.add_argument("--prompt", type=str, default=None,
                        help="Text prompt. If not given, runs interactive mode.")
    parser.add_argument("--max_tokens", type=int, default=300,
                        help="Maximum tokens to generate (default: 300)")
    parser.add_argument("--temp", type=float, default=0.8,
                        help="Sampling temperature: 0.3=focused, 1.2=creative (default: 0.8)")
    parser.add_argument("--top_k", type=int, default=50,
                        help="Top-k sampling: 0=disabled (default: 50)")
    parser.add_argument("--n", type=int, default=1,
                        help="Number of samples to generate (default: 1)")
    return parser.parse_args()


def main():
    args = parse_args()
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"[Generate] Device: {device}")

    # Check files exist
    if not Path(args.checkpoint).exists():
        print(f"❌ Checkpoint not found: {args.checkpoint}")
        print("   Train first with: python train.py")
        return
    if not Path(args.tokenizer).exists():
        print(f"❌ Tokenizer not found: {args.tokenizer}")
        return

    model, tokenizer = load_model_and_tokenizer(args.checkpoint, args.tokenizer, device)

    if args.prompt:
        # Single generation mode
        for i in range(args.n):
            if args.n > 1:
                print(f"\n--- Sample {i + 1} ---")
            result = generate_text(
                model, tokenizer, args.prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temp,
                top_k=args.top_k,
                device=device,
            )
            print(result)
    else:
        # Interactive mode
        interactive_mode(model, tokenizer, args, device)


if __name__ == "__main__":
    main()
