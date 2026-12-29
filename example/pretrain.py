"""Train on the small synthetic corpus shipped with the repository."""

from pathlib import Path

from tritkit import pretrain

if __name__ == "__main__":
    run = pretrain(Path(__file__).with_name("smoke-corpus.txt"))
    print(run.gguf_path)
