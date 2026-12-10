import argparse
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", choices=["text", "face"], required=True)
    args, rest = parser.parse_known_args()
    if args.modality == "text":
        from src.train_proposed_text import main as run
    else:
        try:
            from src.train_proposed_face import main as run
        except ImportError:
            raise SystemExit("src/train_proposed_face.py abhi maujood nahi hai (face team ki file).")
    sys.argv = [sys.argv[0]] + rest
    run()


if __name__ == "__main__":
    main()
