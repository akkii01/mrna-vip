# Module 1 — Clinical Risk Classifier Evaluation Report

## Logistic Regression

- **Test F1:** `0.7021` | **Precision:** `0.7333` | **Recall:** `0.6735` | **ROC-AUC:** `0.7671`

```text
               precision    recall  f1-score   support

 Low Risk (0)       0.71      0.76      0.74        51
High Risk (1)       0.73      0.67      0.70        49

     accuracy                           0.72       100
    macro avg       0.72      0.72      0.72       100
 weighted avg       0.72      0.72      0.72       100
```

Confusion Matrix: `[[39, 12], [16, 33]]`


## Random Forest

- **Test F1:** `0.6667` | **Precision:** `0.6809` | **Recall:** `0.6531` | **ROC-AUC:** `0.7499`

```text
               precision    recall  f1-score   support

 Low Risk (0)       0.68      0.71      0.69        51
High Risk (1)       0.68      0.65      0.67        49

     accuracy                           0.68       100
    macro avg       0.68      0.68      0.68       100
 weighted avg       0.68      0.68      0.68       100
```

Confusion Matrix: `[[36, 15], [17, 32]]`

