"""CPU smoke run using the Thai corpus from the Bonsai notebook."""

from tritkit import DatasetConfig, pretrain

if __name__ == "__main__":
    result = pretrain(
        DatasetConfig("aisingapore/WangchanLION-Curated", thai=True),
        tokens=100_000,
        output="runs/thai",
    )
    print(result.checkpoint)
