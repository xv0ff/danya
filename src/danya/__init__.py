from danya.ingestion.writer import write_games
from danya.training.data.builder import LDatasetBuilder


def main() -> None:
    write_games()
    LDatasetBuilder.build()
