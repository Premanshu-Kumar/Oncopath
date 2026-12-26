# Results

**These files do not measure pancreatic cancer detection.** The images in `data/processed` are not pancreas scans with cancer labels: the `.jpeg` files are hand, chest and head images, and the `.png` files are computer-generated patterns.

| File | What it is |
| :--- | :--- |
| `resnet50_test_metrics.json` | Recorded ResNet50 run on 310 test images from the dataset above |
| `resnet50_training_history.json`, `logs/` | Training curves for that model |
| `plots/` | Confusion matrix, ROC, precision-recall and training plots |
| `dataset_validation_report.json` | Dataset check: 2 blank images and 70 duplicates |

Known limits:

- A later re-run of the saved checkpoint did not reproduce `resnet50_test_metrics.json` (67 of 310 correct with ResNet `preprocess_input`).
- With the `/255` scaling the web app used at the time, the model predicted "Cancerous" for all 310 test images.
- The test set shares 70 identical images with the validation set.

Earlier cross-validation and throughput files were removed, along with the cross-validation script. Its values were generated from random numbers, not from training, and no script in the repository produces the throughput figures.
