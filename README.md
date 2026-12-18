# DeepFake Detective

An end-to-end Deep Learning application that assesses whether uploaded videos contain AI-generated or manipulated facial content. The project implements an original custom CNN and MobileNetV2 transfer learning, frame sampling, OpenCV face detection, Streamlit visualization, metric evaluation, and PDF reporting.

> Predictions are model-based assessments, not proof of authenticity or manipulation.

## Technology

- Python 3.10+
- TensorFlow/Keras
- OpenCV
- NumPy, Pandas, scikit-learn
- Streamlit, Plotly, Matplotlib, Seaborn
- ReportLab

## Project Structure

```text
deepfake-detective/
├── app.py
├── config.py
├── requirements.txt
├── models/
├── preprocessing/
├── evaluation/
├── utils/
├── dataset/{train,validation,test}/{real,fake}/
├── saved_models/
├── outputs/{extracted_frames,reports,evaluation}/
└── notebooks/
```

## Dataset Preparation

Use an appropriately licensed dataset such as FaceForensics++, Celeb-DF, or DFDC. Extract facial frames and organize them by source-video group. **Do not split frames from one source video across train, validation, and test.**

```text
dataset/
  train/real/
  train/fake/
  validation/real/
  validation/fake/
  test/real/
  test/fake/
```

Supported image types are JPG, JPEG, PNG, BMP, and WebP. The loader validates that every required directory exists and reports class counts. A dataset is never automatically downloaded.

## Installation

```bash
cd /Users/gunjanmishra/deepfake-detective
conda create -n deepfake-detective python=3.12 pip -y
conda activate deepfake-detective
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

TensorFlow GPU support is optional. Colab users should select a GPU runtime and run the same commands.

## Training

Train the custom CNN:

```bash
python -m models.train_model --model custom --epochs 30 --batch-size 32
```

Train MobileNetV2:

```bash
python -m models.train_model --model mobilenet --epochs 30 --batch-size 32
```

Optional fine-tuning after the classification head is trained:

```bash
python -m models.train_model --model mobilenet --epochs 30 --fine-tune
```

Train both architectures:

```bash
python -m models.train_model --model both --epochs 30 --batch-size 32
```

## Evaluation

```bash
python -m evaluation.evaluate_model \
  --model saved_models/mobilenet_v2.keras \
  --dataset dataset \
  --batch-size 32 \
  --image-size 128
```

The command calculates accuracy, precision, recall, F1, ROC-AUC, the confusion matrix, and classification report using the independent test split. Only actual predictions are written to `outputs/evaluation/*_metrics.json`; no metrics are fabricated.

## Run the Application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit. Video inference is enabled only after a `.keras` model exists in `saved_models/`.

## Video Prediction

The application:

1. Reads MP4, AVI, MOV, or MKV input.
2. Samples frames at a configurable interval.
3. Uses an OpenCV Haar Cascade to locate faces.
4. Crops and resizes faces to 128 x 128.
5. Passes faces through the trained sigmoid model.
6. Uses the arithmetic mean of face-level FAKE scores as the video-level FAKE score.
7. Labels the video FAKE at a 0.5 mean-score threshold and REAL below it.

Sigmoid outputs indicate model confidence scores, not calibrated probabilities. The app does not claim that the result definitively proves manipulation.

## Deep Learning Concepts

### Deep learning and neural networks
Deep learning learns layered representations from data. A neural network applies affine transformations and nonlinear activation functions; training adjusts weights to reduce a loss.

### CNN convolution
For a kernel `W` and input patch `x`, convolution is approximately `sum(W * x) + b`. Convolutional filters detect edges and textures that become more complex in deeper layers.

### Pooling
Pooling reduces spatial dimensions and sensitivity to small translations. This project uses max pooling and global average pooling.

### Forward propagation
Input pixels flow through convolution, normalization, pooling, and dense layers until the final sigmoid score is produced.

### Sigmoid
For logit `z`, `sigmoid(z) = 1 / (1 + exp(-z))`. It maps a scalar to `(0, 1)`. Here it is used as the model's face-level FAKE score.

### Backpropagation and gradient descent
Backpropagation applies the chain rule to compute gradients of binary cross-entropy with respect to every weight. Adam performs gradient descent with adaptive parameter updates.

### Binary cross-entropy
`L = -[y log(p) + (1-y) log(1-p)]`, where `y` is the label and `p` is the predicted FAKE score.

### Transfer learning
MobileNetV2 starts with ImageNet weights and adds a binary head. The pretrained base is initially frozen; later, selected top layers can optionally be unfrozen for fine-tuning. ImageNet pretraining does not itself detect deepfakes; the model is trained on labelled real/fake facial images.

### Regularization
Dropout randomly disables activations during training. Batch normalization normalizes intermediate activations and can stabilize optimization. L2 regularization penalizes large MobileNetV2 classifier weights.

### Overfitting
Overfitting occurs when a model memorizes training examples instead of learning general patterns. Augmentation, dropout, early stopping, validation monitoring, and source-video split isolation reduce it.

## Evaluation Interpretation

- Accuracy: proportion correctly classified.
- Precision: of predicted fake images, the proportion actually fake.
- Recall: of actual fake images, the proportion detected.
- F1: harmonic mean of precision and recall.
- ROC-AUC: discrimination across thresholds.
- Confusion matrix: actual versus predicted real/fake counts.

## Limitations

- Dataset quality and diversity strongly affect generalization.
- Face-detection errors or absent faces produce no result.
- Compression, resolution, and unseen generation methods can reduce accuracy.
- Real/fake labels should remain balanced and source-video leakage-free.
- A sigmoid threshold is not a calibrated forensic probability.

## Future Scope

- Temporal consistency and optical-flow features
- Face-tracking and frame-level face associations
- Attention visualization and Grad-CAM
- Calibrated uncertainty estimation
- Multi-model ensemble and model-card reporting
- Dataset and source-video provenance validation
