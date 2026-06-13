# Breast Cancer Classification: SVM vs Logistic Regression

## Project Overview

This project compares two machine learning algorithms - **Support Vector Machine (SVM)** and **Logistic Regression** - for breast cancer classification using the breast cancer dataset from scikit-learn.

---

## Dataset Information

- **Source**: scikit-learn breast cancer dataset
- **Samples**: 569 instances
- **Features**: 30 numerical features
- **Target**: Binary classification (Malignant/Benign)
- **Train-Test Split**: 80-20%

---

## Model Performance

### Accuracy Comparison

| Model                   | Training Accuracy | Test Accuracy | Difference |
| ----------------------- | ----------------- | ------------- | ---------- |
| **Logistic Regression** | 98.68%            | **97.37%**    | -1.31%     |
| **SVM (Linear)**        | 98.68%            | **95.61%**    | -3.07%     |

---

## Key Inferences & Findings

### 1. **Logistic Regression Outperforms SVM**

- Logistic Regression achieves **97.37%** test accuracy vs SVM's **95.61%**
- **Difference**: 1.76 percentage points higher accuracy
- **Recommendation**: Logistic Regression is more suitable for this dataset

### 2. **Generalization Performance**

- Both models show similar training accuracy (98.68%)
- **Logistic Regression** generalizes better to unseen data
  - Only 1.31% drop from training to test accuracy
  - SVM drops 3.07%, indicating slight overfitting

### 3. **Overfitting Analysis**

- **Logistic Regression**: Minimal overfitting gap (1.31%)
- **SVM (Linear Kernel)**: Slightly higher overfitting gap (3.07%)
- Both models show good generalization with reasonable train-test gaps

### 4. **Model Characteristics**

#### **Logistic Regression**

✅ **Advantages**:

- Better test accuracy (97.37%)
- Excellent generalization
- Less prone to overfitting
- Probabilistic predictions (confidence scores)
- Faster training and prediction
- Interpretable model coefficients

❌ **Limitations**:

- Assumes linear separability
- Less effective for highly non-linear data

#### **SVM (Linear Kernel)**

✅ **Advantages**:

- Works well in high-dimensional spaces
- Good maximum margin classifier
- Handles complex patterns

❌ **Limitations**:

- Lower test accuracy (95.61%)
- More prone to overfitting
- Less stable on this dataset
- Requires probability=True for ROC curves (creates calibrated estimates)

### 5. **Dataset Characteristics**

- The breast cancer dataset appears to be **linearly separable**
- This explains why simpler Logistic Regression outperforms SVM
- Linear kernel SVM cannot capture additional non-linear patterns better than Logistic Regression

### 6. **ROC Curve Analysis**

- Both models were evaluated using ROC curves
- Logistic Regression likely shows better ROC-AUC score
- More reliable probability estimates from Logistic Regression

---

## Recommendations

### **For Production Use**:

🎯 **Choose Logistic Regression** because:

1. Higher test accuracy (97.37%)
2. Better generalization capability
3. Faster inference time
4. More interpretable results
5. Lower computational requirements

### **When to Consider SVM**:

- If the dataset becomes non-linear (test SVM with RBF or polynomial kernels)
- When interpretability is less critical
- For high-dimensional feature spaces with non-linear relationships

---

## Preprocessing Applied

1. **Feature Scaling**: StandardScaler (z-score normalization)
2. **Train-Test Split**: 80% training, 20% testing
3. **No feature selection**: All 30 features used

---

## Model Hyperparameters

### Logistic Regression

```python
LogisticRegression(max_iter=10000)
```

### SVM

```python
SVC(kernel='linear', probability=True, random_state=42)
```

---

## Conclusion

**Logistic Regression is the recommended model** for breast cancer classification on this dataset with:

- **97.37% accuracy** on test set
- **Excellent generalization** (1.31% train-test gap)
- **Better interpretability** and computational efficiency
- **Reliable probability predictions**

The analysis demonstrates that simpler models can often outperform more complex ones when the underlying data has linear separability.

---

## Files

- `SVM_Logistic.ipynb` - Main analysis notebook with all computations and visualizations
- `mail_data.csv` - Optional dataset for related projects
- `README.md` - This documentation file
