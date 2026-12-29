"""Train a small ternary model from a streamed Thai corpus."""

from tritkit import pretrain

if __name__ == "__main__":
    run = pretrain("aisingapore/WangchanLION-Curated")
    print(run.gguf_path)
