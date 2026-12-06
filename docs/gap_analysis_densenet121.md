# DenseNet-121 Gap Analysis (Member D)

**DenseNet-121 Gap Analysis.** Fine-tuned DenseNet-121 reaches 67.48% accuracy and 0.6514 Macro-F1 on the locked FER2013 test set (5,384 images), compared with 60.87% / 0.5716 for MobileNetV2, at 6.96 M parameters (28.5 MB) and about 14.4 ms/sample.

1. *Confusable-class cluster:* errors concentrate among fear, angry, neutral and sad. Of 768 fear samples, 136 (17.7%) are predicted as sad and 71 (9.2%) as neutral, giving fear the lowest recall (0.518) and F1 (0.535). Sad acts as a sink class: it is predicted 1,054 times against 912 true samples (precision 0.529), absorbing 173 neutral, 136 fear and 122 angry samples.
2. *Minority class:* disgust (82 test samples) has precision 0.784 but recall only 0.488, so the model is conservative on it. With so few samples this estimate is noisy.
3. *Mild overfitting:* training loss fell to about 0.11 while validation Macro-F1 plateaued near 0.66 (best epoch 27 of 33), so extra capacity mostly fits the training set.
4. *Cost:* relative to MobileNetV2, DenseNet gains about 8 Macro-F1 points for about 3x the parameters and about 3x the latency.
5. *Lab 4 target:* beat Macro-F1 0.6514 and raise recall on fear, angry and disgust (for example with class-balanced or focal loss, or attention modules as in IAE-Net) without a large latency increase.

These differences come from a single run with seed 42, so they should not be over-interpreted. The causes proposed above are hypotheses; no ablation was run to confirm them.
