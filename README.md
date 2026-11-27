# VisionLab: Image Classification Using PyTorch

A convolutional neural network built **from scratch in PyTorch** to classify images from CIFAR-10, plus a small experiment comparing augmentation and transfer learning. The project covers the full workflow: data loading, preprocessing, model design, training, evaluation, and error analysis.

## Results

| Metric | Value |
|---|---|
| Test accuracy (10,000 unseen images) | **77.9%** |
| Trainable parameters | 620,810 |
| Epochs | 15 |
| Optimizer / learning rate | Adam, 1e-3 |
| Batch size | 128 |
| Split | 45,000 train / 5,000 validation / 10,000 test |

The checkpoint with the best validation accuracy is saved and used for the final test evaluation.

![Training curves](training_curves.png)

### Per-class recall (test set)

| Class | Recall | Class | Recall |
|---|---|---|---|
| ship | 91.9% | deer | 75.9% |
| frog | 88.4% | airplane | 74.3% |
| truck | 87.7% | dog | 70.9% |
| car | 86.8% | cat | 60.4% |
| horse | 84.2% | bird | 58.7% |

![Confusion matrix](confusion_matrix.png)

## Findings

- **Hardest classes: cat and bird.** The most common errors were cat predicted as dog (174 cases), dog predicted as cat (155), bird as frog (103), bird as deer (99), airplane as ship (86) and cat as frog (83). These are visually similar classes at 32x32 resolution. Vehicles and ships were easiest.
- **Confident mistakes are mostly ambiguous images.** Among the most confident wrong predictions are an antique car labelled as a truck, a grey airplane in a hazy sky labelled as a ship, and close-up animals with little context. Several of these are hard even for a person at this resolution.
- **The model is undertrained, not overfit.** Validation accuracy sits above training accuracy throughout, because dropout and augmentation are active during training but not during validation. Both loss curves were still falling at epoch 15, so more epochs or a learning-rate schedule would likely improve accuracy.

![Sample predictions](sample_predictions.png)
![Most confident misclassifications](misclassified.png)

## Experiments: augmentation and transfer learning

`VisionLab_Experiments.ipynb` compares three runs on the same data split and seed:

| Run | Model | Augmentation | Epochs | Parameters | Best val acc | **Test acc** | Final train acc | Train-val gap | Time (min) |
|---|---|---|---|---|---|---|---|---|---|
| A | My CNN | No | 15 | 620,810 | 79.30% | **78.74%** | 86.79% | +8.27% | 22.7 |
| B | My CNN | Random crop + flip | 15 | 620,810 | 78.22% | **78.20%** | 74.61% | -3.61% | 23.9 |
| C | ResNet18 (ImageNet-pretrained, fine-tuned) | Random crop + flip | 4 | 11,181,642 | 89.40% | **88.81%** | 91.46% | +2.68% | 54.6 |

Times are wall-clock training times on my local machine. Train-val gap is final train accuracy minus final validation accuracy; train accuracy for B is measured with augmentation and dropout active, which is why it is lower.

![Experiment comparison](experiment_comparison.png)

- **Augmentation changed how the model fit, not how well it scored.** Without it, the CNN began to overfit (train accuracy 86.8% vs about 79% validation). With it, that gap disappeared, but test accuracy was essentially unchanged (78.74% vs 78.20%). A difference of about half a point is within run-to-run variation: the same configuration as run B scored 77.9% in the main notebook. Run B's curves were still improving at epoch 15, so longer training might let it pull ahead, but I did not test that.
- **Transfer learning was far more effective.** The fine-tuned ResNet18 reached 88.81% test accuracy in 4 epochs, about 10 points above the best from-scratch CNN trained for 15. The cost is about 18x more parameters, inputs upscaled to 64x64, and about 2.4x the training time.
- **Limitation:** each configuration was run once with one seed, so small differences should not be over-interpreted.

## Model architecture

```
Input (3x32x32)
 -> [Conv3x3(32)  -> BatchNorm -> ReLU -> MaxPool]  -> 32x16x16
 -> [Conv3x3(64)  -> BatchNorm -> ReLU -> MaxPool]  -> 64x8x8
 -> [Conv3x3(128) -> BatchNorm -> ReLU -> MaxPool]  -> 128x4x4
 -> Flatten -> Linear(256) -> ReLU -> Dropout(0.5) -> Linear(10)
```

## Key concepts demonstrated

- **Preprocessing:** tensor conversion, per-channel normalization, data augmentation (random crop, horizontal flip)
- **CNNs:** convolution (learned local feature detectors), pooling (downsampling and translation invariance)
- **Training:** cross-entropy loss, Adam optimizer, backpropagation, best-checkpoint saving
- **Generalization:** train/validation/test split, loss curves, dropout, batch norm
- **Evaluation:** accuracy, per-class metrics, confusion matrix, error analysis
- **Experimentation:** controlled comparison (same split and seed) of augmentation and transfer learning

## Run it

**Locally:**
```bash
pip install torch torchvision numpy matplotlib scikit-learn pandas tabulate jupyter
jupyter notebook VisionLab_CIFAR10_CNN.ipynb
```

**Google Colab:** upload the notebooks, set *Runtime > Change runtime type > GPU*, then *Run all*.

CIFAR-10 downloads automatically into `./data` on first run (about 170 MB). Training is much faster on a GPU.

## Project structure

```
├── VisionLab_CIFAR10_CNN.ipynb     # main pipeline
├── VisionLab_Experiments.ipynb     # augmentation + transfer learning comparison
├── visionlab_cnn.pth               # trained weights (best validation checkpoint)
├── training_curves.png
├── confusion_matrix.png
├── sample_predictions.png
├── misclassified.png
├── experiment_comparison.png
└── README.md
```

## Possible improvements

Learning-rate scheduling, longer training (to test whether augmentation pays off with more epochs), deeper architectures with residual connections, and multiple seeds to put error bars on the experiment comparison.
