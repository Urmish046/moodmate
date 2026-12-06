# MoodMate

AI-powered mood analysis system that detects emotions from text and facial images.
AIC380 semester project, COMSATS University Islamabad, Attock Campus.

## Structure
- `configs/` : hyperparameters, seed, paths
- `src/` : data pipeline, baselines, metrics
- `saved_models/` : preprocessors, trained weights, manifest
- `experiments/` : result tables, curves, confusion matrices


## Quick start (reproduce and demo)

```bash
git clone https://github.com/Urmish046/moodmate.git && cd moodmate
pip install -r requirements.txt
python scripts/download_weights.py      # RoBERTa weights (>100 MB) from Google Drive
python -m src.verify_weights            # every checkpoint in the manifest must reload ([OK])
python -m src.evaluate_bilstm           # test-set evaluation on the locked split
python -m src.evaluate_roberta
python -m src.evaluate_face
```

Splits are stratified 70/15/15 with seed 42 and their indices are locked in
`saved_models/preprocessors/{text,face}/split_indices.json` (reused unchanged in Lab 4).
Results table: `experiments/lab3_baselines_table.csv`.
