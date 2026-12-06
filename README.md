# Face Mask Image Classification

An image classification project that trains a convolutional neural network (CNN) to distinguish images of people wearing face masks from images of people without masks.

## Project Overview

`MLTask5(tab_1).ipynb` downloads an image dataset with KaggleHub, previews sample images, preprocesses and augments them, trains a CNN, and evaluates predictions with accuracy, a confusion matrix, and a classification report.

## Dataset

The notebook downloads `omkargurav/face-mask-dataset` from Kaggle. The image folders are `with_mask` and `without_mask`. In the saved run, the notebook loaded 7,553 images: 5,288 for training and 2,265 for validation.

Review the dataset's license and terms before redistributing its images or adding the dataset to a public repository. The notebook downloads the data at runtime, so the image files do not need to be committed if the download works in your environment.

## Model and Workflow

- Resize images to 128 × 128 pixels and use batches of 32
- Rescale pixel values and augment images with rotations, zoom, shear, and horizontal flips
- Use a 70/30 training/validation split
- Train a CNN with three convolution and max-pooling blocks, a dense layer, dropout, and a sigmoid output
- Train for 10 epochs with Adam and binary cross-entropy
- Plot learning curves and calculate validation metrics

## Recorded Results

The saved notebook reports **94.9% validation accuracy** from `model.evaluate`. A later classification report shows about **50% accuracy**, which conflicts with that evaluation. The validation generator uses random augmentation and shuffling, and the prediction cell does not reset the generator before comparing predictions with labels. Re-run evaluation with a separate, non-augmented validation generator and `shuffle=False` before reporting a final score.

## Requirements

- Python 3.9 or later
- Jupyter Notebook or Google Colab
- TensorFlow
- KaggleHub
- NumPy
- Matplotlib
- Pillow
- scikit-learn

Install packages locally with:

```bash
pip install tensorflow kagglehub numpy matplotlib pillow scikit-learn jupyter
```

## Run the Notebook

1. Clone this repository and change into its folder:

   ```bash
   git clone [repository URL]
   cd [repository folder]
   ```

2. Open `MLTask5(tab_1).ipynb` in Jupyter or Google Colab.
3. Run the cells from top to bottom. The notebook downloads the dataset through KaggleHub; internet access and any Kaggle authentication needed by KaggleHub must be configured.

## Repository Contents

```text
.
└── MLTask5(tab_1).ipynb
```

## Author

Rahul P Trivedi
