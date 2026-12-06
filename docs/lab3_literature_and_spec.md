# MoodMate - Lab 3: Literature Survey and Problem Specification

## 1. Literature table (2024-2026)

| # | Reference | Dataset | Architecture | Metrics and result | Our baseline |
|---|---|---|---|---|---|
| 1 | B. Khan, M. Usman, M. Binsawad, "A novel hybrid model for emotion detection in text through sequential and transformer-based approaches: LSTM enhanced RoBERTa (LER)," Sci. Rep. 16, 2224, 2026. doi:10.1038/s41598-025-31984-1 | ISEAR, 7,473 samples, 7 classes | RoBERTa-base + BiLSTM (hidden 256), lr 2e-5, batch 16 | Accuracy 88%, Precision 86.03, Recall 85.21, F1 86.9 | BiLSTM, RoBERTa |
| 2 | I. Bashynska, M. Sarafanov, O. Manikaeva, "Research and Development of a Modern Deep Learning Model for Emotional Analysis Management of Text Data," Appl. Sci. 14(5), 1952, 2024. doi:10.3390/app14051952 | GoEmotions, 54,263 Reddit comments, 27 emotions (multi-label) | Small BERT (2 layers, 128 hidden), sigmoid + BCE | Macro-F1 0.507 (emotions), 0.735 (sentiment) | RoBERTa (BERT family) |
| 3 | Q. Zhu, H. Zhuang, M. Zhao, S. Xu, R. Meng, "A study on expression recognition based on improved MobileNetV2 network," Sci. Rep., 2024. doi:10.1038/s41598-024-58736-x | FER2013, CK+ | MobileNetV2 + reverse fusion + SE attention + SELU (3.26 M params) | Accuracy 68.62% (FER2013), 95.96% (CK+); plain MobileNetV2 67.90% | MobileNetV2 |
| 4 | C. Qian, J. A. L. Marques, A. R. de Alexandria, S. J. Fong, "Application of Multiple Deep Learning Architectures for Emotion Classification Based on Facial Expressions," Sensors 25(5), 1478, 2025. doi:10.3390/s25051478 | FER2013 | 10 CNNs (VGG, ResNet, DenseNet, EfficientNetV2, ...) | EfficientNetV2 68.7%, ResNet50 68.1%, DenseNet 67.6%; fear and disgust weakest | DenseNet-121 |

Note: Papers 1 and 2 use ISEAR and GoEmotions; we use dair-ai/emotion (6 classes, single-label tweets). Paper 2 is multi-label (sigmoid + BCE); we adapt it to single-label softmax + cross-entropy. LER reports RoBERTa at 73.04% in its main table but 85.2% in its ablation table; we quote only LER's own 88%.

## 2. Problem specification

| Item | Text branch | Face branch |
|---|---|---|
| Dataset | dair-ai/emotion, 19,948 samples (52 duplicates removed) | FER2013, 35,887 images, 48x48 grayscale |
| Input tensor | BiLSTM: int64 ids (B, 64). RoBERTa: input_ids (B, 64) | float32 (B, 3, 96, 96), resized from 48x48 |
| Output space | 6 classes: sadness, joy, love, anger, fear, surprise | 7 classes: angry, disgust, fear, happy, neutral, sad, surprise |
| Loss | Cross-entropy (softmax, single-label) | Cross-entropy (softmax, single-label) |
| Split | Stratified 70/15/15, seed 42, locked indices | Stratified 70/15/15, seed 42, locked indices |
| Model selection | Validation Macro-F1, early stopping | Validation Macro-F1, early stopping |

## 3. Dataset split verification

Text (dair-ai/emotion): train 13,962 / val 2,993 / test 2,993. Vocabulary (6,770 tokens) fitted on train only; indices disjoint; no sentence appears in two splits.

| Split | sadness | joy | love | anger | fear | surprise |
|---|---|---|---|---|---|---|
| Train | 4,055 | 4,717 | 1,140 | 1,892 | 1,658 | 500 |
| Val | 869 | 1,011 | 245 | 405 | 356 | 107 |
| Test | 869 | 1,011 | 245 | 406 | 355 | 107 |

Face (FER2013): train 25,120 / val 5,383 / test 5,384 (70.0 / 15.0 / 15.0 %), seed 42, stratified. Official train and test folders were merged and re-split, which differs from the papers' official split.

| Split | angry | disgust | fear | happy | neutral | sad | surprise |
|---|---|---|---|---|---|---|---|
| Train | 3,467 | 383 | 3,585 | 6,292 | 4,338 | 4,253 | 2,802 |
| Val | 743 | 82 | 768 | 1,348 | 930 | 912 | 600 |
| Test | 743 | 82 | 768 | 1,349 | 930 | 912 | 600 |
