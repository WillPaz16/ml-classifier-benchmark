# ML Classifier Benchmark

Benchmarks ten classification algorithms on a windowed, multi-sensor motion dataset (accelerometer, gyroscope, magnetometer, and pressure readings), comparing how feature-window size (100–500 samples) and window overlap (0%, 50%) affect predictive performance for each model.

Built for CSE 432 (Machine Learning), Spring 2025, Miami University.

## Models compared

Logistic Regression · KNN · Gaussian Naive Bayes · SVM · Decision Tree · Random Forest · AdaBoost · Gradient Boosting · XGBoost · ANN (MLP)

Each model is hyperparameter-tuned via grid search, evaluated with stratified cross-validation across two train/test splits (80/20 and 70/30), and scored on accuracy, precision, recall, F1-macro, and ROC-AUC — repeated across all 10 window/overlap feature sets.

## Results

On the `W100_Olap0` feature set (100-sample windows, no overlap), the results for all ten models, ranked by cross-validated accuracy (80/20 split), were:

| Model | CV Accuracy | ROC-AUC |
|---|---|---|
| **XGBoost** | **0.736** | **0.966** |
| Gradient Boosting | 0.731 | 0.960 |
| Random Forest | 0.721 | 0.961 |
| KNN | 0.666 | 0.911 |
| ANN (MLP) | 0.631 | 0.937 |
| SVM | 0.631 | 0.934 |
| Decision Tree | 0.589 | 0.817 |
| Logistic Regression | 0.409 | 0.841 |
| AdaBoost | 0.335 | 0.822 |
| Naive Bayes | 0.198 | 0.698 |

XGBoost, Gradient Boosting, and Random Forest were the top three models in every window/overlap configuration tested. Full per-model tuning, cross-validation, and confusion-matrix results for all window sizes are in the final report notebook.

**Note on overlap:** accuracy is higher on the 50%-overlap feature sets, but part of that gain may be leakage. Overlapping windows share raw samples, and the random train/test splits and cross-validation folds can place them on both sides. The table above uses non-overlapping windows; splitting by recording would be a stricter test.

## Structure

```
notebooks/
  Will_Paz_CSE432_FinalReport.ipynb    final report: tuning, CV, and results for all 10 models
  Will_Paz_CSE432_MidTermReport.ipynb  midterm checkpoint
reports/                               rendered PDF/HTML versions of the above
data/
  Feature_W*_Olap*.csv                 extracted feature sets (window size x overlap)
figures/confusion_matrices/            per-model confusion matrices, all configurations
```

## Running it

```bash
pip install pandas scikit-learn xgboost matplotlib seaborn
jupyter notebook notebooks/Will_Paz_CSE432_FinalReport.ipynb
```

## Notes

Built as a course final project — not a maintained package. Feature data was collected and pre-extracted as part of the course assignment.
