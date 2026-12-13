import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", choices=["text", "face"], required=True)
    args = parser.parse_args()
    if args.modality == "text":
        from src.ablation_text import main as run
    else:
        try:
            from src.ablation_face import main as run
        except ImportError:
            raise SystemExit("src/ablation_face.py abhi maujood nahi hai (face team ki file).")
    run()


if __name__ == "__main__":
    main()
