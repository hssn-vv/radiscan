# RadiScan

RadiScan is a BS Artificial Intelligence semester project. It takes a chest X-ray and says whether a traditional machine learning model flags a pneumonia pattern.

It is an educational prototype. It is not a medical device and must not be used for diagnosis.

## What the app does

- Opens a JPG or PNG chest X-ray and rejects pictures that are plainly not X-rays
- Finds the lung area with image processing and crops to it
- Shows the model's score and an overlay of what influenced it
- Lets you add notes and download a short text report

## How the model works

The image is cropped to the lungs, resized to 128 x 128, turned into HOG features (8,100 numbers), scaled, reduced with PCA and classified with logistic regression. It was trained on 800 images of young children.

## Results

| Images tested | Accuracy | Recall | Specificity | ROC-AUC |
|---|---:|---:|---:|---:|
| Official test set (200) | 83.5% | 95.0% | 72.0% | 0.935 |
| Other images from the test folder (418) | 89.0% | 93.7% | 78.6% | 0.947 |
| NIH sample (2,376) | 52.4% | 72.8% | 40.4% | 0.585 |

## Limitations

- On the NIH sample the model is close to guessing. Do not expect it to work on adults or on X-rays from another source.
- The shape of the detected lung outline predicts the class by itself (cross-validation ROC-AUC 0.89). Part of the score may come from this shortcut and not from the lungs' texture.
- Both test sets from the children's data had been looked at before, so neither is a fresh test.
- The lung finder was tuned by eye on 40 samples and has no measured accuracy.

## Run it

Tested with Python 3.14.6 on Windows. In PowerShell, from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Then open http://localhost:8501.

Only load `.pkl` model files you trust, because loading one can run code.

## Training scripts

The other Python files show how the data was prepared and the models were trained and tested. The X-ray dataset and some intermediate files are not in this repository, so these scripts will not run from a fresh clone. The app does not need them.
