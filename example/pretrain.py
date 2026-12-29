"""Train a small ternary model from a streamed Thai corpus."""

from tritkit import pretrain

if __name__ == "__main__":
    run = pretrain(
        "aisingapore/WangchanLION-Curated",
        tokens=1_000_000,
    )
    print(run.gguf_path)
