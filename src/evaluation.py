#IMPORTS
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_validate, StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns
import time
import pandas as pd
import numpy as np


def train_and_evaluate(x_train, x_test, y_train, y_test, model, test_name="Model") -> tuple:
    """
    Trains and evaluates a model, printing the metrics in a classification report

    Args:
        x_train: The training set features.
        x_test: The test set features.
        y_train: The training set target.
        y_test: The test set target.
        model: The model instance to train and evaluate.
        test_name: The name of the model for reporting purposes.

    Returns:
        tuple: A tuple containing the trained model and the predictions.
    """

    # Time
    start_time = time.time()
    
    # Training and prediction
    model.fit(x_train, y_train)
    total_time = (time.time() - start_time) / 60 
    y_pred = model.predict(x_test)

    print(f"Completed in {total_time:.2f} minutes")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, digits=6))

    return model, y_pred


def validate_cross_validation(x_train, y_train, model, test_name="Model", cv=5):
    """
    Validates the model using cross-validation and prints the results.

    Args:
        x_train: The training set features.
        y_train: The training set target.
        model: The model instance to validate.
        test_name: The name of the model for reporting purposes.
        cv: The number of cross-validation folds.

    Returns:
        None
    """

    # Stratified K-Fold maintains the attack/normal class ratio across all folds
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    # Metrics to evaluate
    metrics = ['accuracy', 'f1_weighted', 'precision_weighted', 'recall_weighted', 'f1_macro']

    # Run cross-validation
    cv_results = cross_validate(model, x_train, y_train, cv=skf, scoring=metrics, n_jobs=-1)

    # Create a DataFrame with Mean and Standard Deviation
    df_cv = pd.DataFrame({
        'Metric': ['Overall Accuracy', 'F1-Score (Weighted)', 'Precision (Weighted)', 'Recall (Weighted)', 'F1-Score (Macro)'],
        'Mean': [
            np.mean(cv_results['test_accuracy']),
            np.mean(cv_results['test_f1_weighted']),
            np.mean(cv_results['test_precision_weighted']),
            np.mean(cv_results['test_recall_weighted']),
            np.mean(cv_results['test_f1_macro'])
        ],
        'Standard Deviation (+/-)': [
            np.std(cv_results['test_accuracy']),
            np.std(cv_results['test_f1_weighted']),
            np.std(cv_results['test_precision_weighted']),
            np.std(cv_results['test_recall_weighted']),
            np.std(cv_results['test_f1_macro'])
        ]
    })

    print(f"=== CROSS-VALIDATION RESULTS: {test_name} ===")
    print(df_cv.to_string(index=False))
    print("-" * 50)



def plot_confusion_matrix(
    y_true,
    y_pred,
    labels=None,
    title="Confusion Matrix",
    save_path="confusion_matrix.png",
) -> None:
    """
    Plots and saves a row-normalized (Recall-based) confusion matrix heatmap.

    Normalizes color intensities across rows so that high recall on low-support
    attack classes is visually prominent. Each cell displays both the raw sample
    count and the recall percentage.

    Args:
        y_true: Ground truth target labels.
        y_pred: Estimated targets as returned by a classifier.
        labels: List of class display labels to index the matrix.
        title: Title of the generated chart.
        save_path: Output image path. The file is overwritten on each call.
    """
    # Calculates the confusion matrix
    cf_matrix = confusion_matrix(y_true, y_pred)

    # Normalize by row (Recall) to define color intensity
    # This ensures that small classes appear bright if the model classifies them correctly
    cf_percent = cf_matrix.astype("float") / cf_matrix.sum(axis=1)[:, np.newaxis]

    # Texts (Count + Percentage)
    group_counts = ["{0:0.0f}".format(value) for value in cf_matrix.flatten()]
    group_percentages = ["({0:.1%})".format(value) for value in cf_percent.flatten()]

    annotation_labels = [
        f"{v1}\n{v2}" for v1, v2 in zip(group_counts, group_percentages)
    ]
    annotation_labels = np.asarray(annotation_labels).reshape(cf_matrix.shape)

    # Plotting
    plt.figure(figsize=(10, 8))
    sns.set(font_scale=1.2)

    # vmin=0, vmax=1 ensures that black represents 0% and orange/white represents 100%
    ax = sns.heatmap(
        cf_percent,
        annot=annotation_labels,
        fmt="",
        cmap="rocket",
        cbar=True,
        xticklabels=labels,
        yticklabels=labels,
        vmin=0.0,
        vmax=1.0,  # Locks the scale from 0 to 100%
    )

    # Final adjustments
    plt.title(title, fontsize=18, color="#333333", pad=20)
    plt.xlabel("Predicted Class", fontsize=14, weight="bold")
    plt.ylabel("True Class", fontsize=14, weight="bold")
    plt.xticks(rotation=0, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    # Save the image
    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    # Show the image
    plt.show()
