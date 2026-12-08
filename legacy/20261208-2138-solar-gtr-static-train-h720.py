"""Use serial data loading for Solar GTR H=720 on a standard Colab T4."""
import argparse
import importlib.util
from pathlib import Path

HORIZON = 720
TRAINER = "20261208-2138-solar-gtr-static-train.py"


def run(root):
    source = Path(__file__).with_name(TRAINER)
    spec = importlib.util.spec_from_file_location("solar_gtr_trainer", source)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    official_argv = trainer.official_argv

    def with_serial_loader(repo, horizon):
        original = official_argv(repo, horizon)
        assert "--num_workers" not in original
        return [*original, "--num_workers", "0"]

    trainer.official_argv = with_serial_loader
    trainer.run_training(root, HORIZON)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
