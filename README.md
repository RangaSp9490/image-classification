# Image Classification into 6 Categories

This project trains a deep-learning model to classify images into six predefined classes (`0` through `5`). It follows the project brief in `PRAICP-1005-Image_classification_into_6_categories.docx`.

## Project structure

```text
.
├── data/
│   ├── images.csv
│   └── images/images/*.jpg
├── image_classification.ipynb
├── requirements.txt
└── README.md
```

The CSV has two columns:

| Column | Description |
|---|---|
| `image_name` | JPG filename in `data/images/images/` |
| `label` | Integer class from 0 to 5 |

## Requirements

- Python 3.9 or newer
- VS Code with the Jupyter extension
- Recommended: a GPU for faster training; CPU also works but will take longer
- About 14,034 JPG images available under `data/images/images/`
- Internet access on the first run if ImageNet weights for MobileNetV2 need to be downloaded

Install the Python packages from the project folder:

```bash
python -m pip install -r requirements.txt
```

## Run in VS Code

1. Open this folder in VS Code.
2. Install or select a Python 3.9+ interpreter.
3. Open `image_classification.ipynb` and select that interpreter as the kernel.
4. Run the cells from top to bottom.

The notebook creates stratified train/validation/test splits, previews the data, trains a MobileNetV2 transfer-learning model, reports test accuracy and per-class metrics, plots a confusion matrix, and demonstrates prediction for one image.

## Outputs

After training, the notebook saves:

- `best_image_classifier.keras` — best checkpoint selected using validation accuracy
- `image_classifier_final.keras` — final trained model

These generated model files are not required to reproduce the notebook and can be excluded from version control if they are large.

## Notes

- The labels are treated as categorical class IDs, not as image pixel values.
- The default input size is 160 × 160 pixels to balance accuracy and training time.
- Random horizontal flips, rotations, and zooms are applied during training only.
- For a stronger final model, the frozen MobileNetV2 base can be fine-tuned at a lower learning rate after the initial training stage.
