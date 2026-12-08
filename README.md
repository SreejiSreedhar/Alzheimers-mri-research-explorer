# Alzheimer's MRI Classification

Educational computer vision project extending an original CNN implementation through transfer learning, MobileNetV2 fine-tuning, class imbalance handling and multiclass performance evaluation. This project is not a clinically validated diagnostic system.


## Live Application

[Launch Alzheimer's MRI Research Explorer](https://alzheimers-mri-research-explorer.streamlit.app/)

The application presents experimental medical imaging research results alongside an independent PyTorch CNN demonstration trained on synthetic geometric shapes.

The original MRI classification model is not deployed. This application is intended exclusively for educational purposes and is not a clinical diagnostic tool.

## Workflow
- 6,400 labelled images; exact pixel duplicate checks; stratified image-level split (4,480 / 960 / 960).
- Custom CNN, frozen MobileNetV2 and fine-tuned MobileNetV2; training-only class weights and augmentation.
- Selection by validation macro F1; reserved image-level test evaluation; Grad-CAM exploration.

## Results
| Model | Validation macro F1 |
|---|---:|
| Majority baseline | 0.1667 |
| Custom CNN | 0.3855 |
| Frozen MobileNetV2 | 0.4230 |
| Fine-tuned MobileNetV2 | 0.5437 |

Selected model test accuracy 60.94%, balanced accuracy 56.24%, macro F1 0.6005, macro one-vs-rest ROC-AUC 0.8430. Majority baseline test accuracy 50%, macro F1 0.1667. Moderate Demented recall 5/9; Mild Demented recall 55/135.

## Dataset and Licensing

- **Dataset:** Alzheimer MRI Preprocessed Dataset
- **Authors:** Sachin Kumar and Sourabh Shastri
- **Repository:** Mendeley Data, Version 1 (2025)
- **Dataset source:** https://doi.org/10.17632/3r8hw8wmmk.1
- **Listed licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Licence URL:** https://creativecommons.org/licenses/by/4.0/
- **Total images:** 6,400
- **Image dimensions:** 128 × 128 pixels
- **Number of classes:** 4

### Dataset Verification

The original dataset used in this project was compared against the Mendeley Data archive using SHA-256 file hashes and decoded pixel hashes. All 6,400 corresponding images matched exactly.

The research applies image preprocessing, data splitting, training-time augmentation, deep learning classification and statistical evaluation.

The original download history, upstream collection provenance and underlying third-party rights have not been independently established.

Raw MRI images and trained medical classification model weights are not redistributed in this repository. The deployed CNN inference demonstration uses independently generated, nonmedical geometric images.

### Dataset Citation

Kumar, Sachin; Shastri, Sourabh (2025). *Alzheimer MRI Preprocessed Dataset*. Mendeley Data, V1. DOI: 10.17632/3r8hw8wmmk.1.



## Limitations and Responsible Use

- The dataset exhibits class imbalance, particularly for the Moderate Demented category.
- Evaluation uses image-level rather than patient-level splitting.
- Exact duplicate checks do not eliminate the possibility of related or augmented images appearing across different splits.
- Model performance has not been independently validated using external clinical datasets.
- Performance varies across dementia categories, particularly those with fewer training examples.
- The model is an educational prototype and is not suitable for clinical diagnosis or treatment decisions.
- The exact provenance and prior augmentation history of the supplied MRI dataset could not be independently verified. Although exact duplicate checks were performed, visually similar or previously augmented versions of images may exist across the training, validation and test subsets. Consequently, reported performance should be interpreted as exploratory experimental results rather than evidence of clinical generalisability.

## Reproduction
Use Google Colab with a GPU. Obtain the original dataset lawfully and place `Alzheimer_s Dataset.zip` in `/content` (expected extracted folder `Dataset` with four class folders). Run notebook in order. ImageNet weights require internet access. Reports are saved in `/content/alzheimers_project_outputs`. The notebook outputs have been cleared; aggregate reports from the completed run are in this repository. Raw images, individual predictions and model weights are excluded. Results may vary by runtime. The exported run was reviewed, not independently retrained.

## Research Explorer and nonmedical CNN demo
Run `pip install -r requirements.txt` and `streamlit run app.py` (Python 3.11, Linux CPU deployment). The dashboard displays existing aggregate research reports; it does not deploy the MRI model or accept patient images. A separate PyTorch CNN classifies generated circles, squares and triangles. Its 900 training and 300 test images use disjoint random seeds. The synthetic test accuracy is 100%, not a medical result. The demo weights are generated from scratch and contain no MRI training data. Reproduce with `python train_demo.py`; run tests with `pip install -r requirements-dev.txt` and `python -m pytest -q`. The demo and dashboard were developed with AI assistance. The original notebook uses `requirements-notebook.txt`. Streamlit browser execution has not been independently tested in the packaging environment.
