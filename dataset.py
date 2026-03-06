"""
dataset.py — Dataset utilities for training the SLM.

Handles:
  - Loading raw text files
  - Tokenizing and chunking into fixed-length sequences
  - PyTorch Dataset + DataLoader setup
"""

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
from tokenizer import CharTokenizer


class TextDataset(Dataset):
    """
    Sliding window dataset over tokenized text.
    Each sample is a (input, target) pair of length `seq_len`.
    Target is input shifted by 1 (next-token prediction).
    """

    def __init__(self, token_ids: list[int], seq_len: int):
        self.seq_len = seq_len
        self.data = torch.tensor(token_ids, dtype=torch.long)
        # Total number of complete windows
        self.n_samples = max(0, len(self.data) - seq_len)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        chunk = self.data[idx: idx + self.seq_len + 1]
        x = chunk[:-1]  # input tokens
        y = chunk[1:]  # target tokens (shifted by 1)
        return x, y


def load_text(path: str) -> str:
    """Load a plain text file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Text file not found: {path}")
    text = p.read_text(encoding="utf-8")
    print(f"[Dataset] Loaded '{path}' — {len(text):,} characters")
    return text


def prepare_data(
        text: str,
        tokenizer: CharTokenizer,
        seq_len: int,
        val_split: float = 0.1,
        batch_size: int = 32,
        num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """
    Tokenize text and return train/val DataLoaders.

    Args:
        text:       raw text string
        tokenizer:  trained CharTokenizer
        seq_len:    context window length
        val_split:  fraction of data for validation
        batch_size: training batch size
        num_workers: DataLoader workers
    Returns:
        (train_loader, val_loader)
    """
    token_ids = tokenizer.encode(text)
    print(f"[Dataset] Tokenized: {len(token_ids):,} tokens")

    dataset = TextDataset(token_ids, seq_len)
    print(f"[Dataset] Total samples: {len(dataset):,}")

    # Train / val split
    val_size = max(1, int(len(dataset) * val_split))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    print(f"[Dataset] Train: {len(train_ds):,}  |  Val: {len(val_ds):,}")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader


def get_sample_text() -> str:
    """
    Returns a built-in sample text (Shakespeare) for quick experiments.
    Replace this with your own domain text for a custom SLM!
    """
    return """To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die—to sleep,
No more; and by a sleep to say we end
The heartache and the thousand natural shocks
That flesh is heir to: 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep, perchance to dream—ay, there's the rub:
For in that sleep of death what dreams may come
When we have shuffled off this mortal coil
Must give us pause.

Friends, Romans, countrymen, lend me your ears;
I come to bury Caesar, not to praise him.
The evil that men do lives after them;
The good is oft interred with their bones;
So let it be with Caesar. The noble Brutus
Hath told you Caesar was ambitious:
If it were so, it was a grievous fault,
And grievously hath Caesar answer'd it.

All the world's a stage,
And all the men and women merely players;
They have their exits and their entrances,
And one man in his time plays many parts,
His acts being seven ages. At first, the infant,
Mewling and puking in the nurse's arms.
Then the whining schoolboy, with his satchel
And shining morning face, creeping like snail
Unwillingly to school. And then the lover,
Sighing like furnace, with a woeful ballad
Made to his mistress' eyebrow.

What a piece of work is a man! How noble in reason,
how infinite in faculty! In form and moving how
express and admirable! In action how like an angel!
In apprehension how like a god! The beauty of the world.
The paragon of animals. And yet, to me, what is
this quintessence of dust?

The quality of mercy is not strained;
It droppeth as the gentle rain from heaven
Upon the place beneath. It is twice blest:
It blesseth him that gives and him that takes.
'Tis mightiest in the mightiest; it becomes
The throned monarch better than his crown.
His sceptre shows the force of temporal power,
The attribute to awe and majesty,
Wherein doth sit the dread and fear of kings;
But mercy is above this sceptred sway,
It is enthroned in the hearts of kings,
It is an attribute to God himself.

Now is the winter of our discontent
Made glorious summer by this sun of York;
And all the clouds that lour'd upon our house
In the deep bosom of the ocean buried.
Now are our brows bound with victorious wreaths;
Our bruised arms hung up for monuments;
Our stern alarums changed to merry meetings,
Our dreadful marches to delightful measures.

Cowards die many times before their deaths;
The valiant never taste of death but once.
Of all the wonders that I yet have heard,
It seems to me most strange that men should fear;
Seeing that death, a necessary end,
Will come when it will come.

Life's but a walking shadow, a poor player
That struts and frets his hour upon the stage
And then is heard no more: it is a tale
Told by an idiot, full of sound and fury,
Signifying nothing.

We are such stuff as dreams are made on,
and our little life is rounded with a sleep.

This above all: to thine own self be true,
And it must follow, as the night the day,
Thou canst not then be false to any man.

The course of true love never did run smooth.

Good night, good night! Parting is such sweet sorrow,
That I shall say good night till it be morrow.

What's in a name? That which we call a rose
By any other name would smell as sweet.

The lady doth protest too much, methinks.

Something is rotten in the state of Denmark.

To thine own self be true.
""" * 20  # repeat to get more training data
