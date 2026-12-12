import matplotlib.pyplot as plt
import numpy as np
import shap


def explain_instance(
    target_id,
    explainer,
    x_test_xai,
    x_test,
    preprocessor,
    log_cols=None,
    title="Local Explanation",
    save_path="local_analysis.png",
):
    """
    Generates a SHAP waterfall plot using original feature scales by reversing preprocessing 
    transformations (StandardScaler and log transformation).
    
    Args:
        target_id: The index of the instance to explain.
        explainer: A SHAP explainer object fitted on the model.
        x_test_xai: The preprocessed test set used for SHAP explanations (after feature selection).
        x_test: The original preprocessed test set (before feature selection).
        preprocessor: The fitted preprocessor (e.g., StandardScaler).
        log_cols: List of columns that were log-transformed
    """
    # Reverse StandardScaler
    scaler = preprocessor.named_transformers_["num"]
    scaled_cols = scaler.feature_names_in_

    log_instance = x_test.loc[[target_id]].copy()
    log_instance[scaled_cols] = scaler.inverse_transform(
        log_instance[scaled_cols]
    )

    # Reverse log transformation (expm1)
    if log_cols:
        for col in log_cols:
            if col in log_instance.columns:
                log_instance[col] = np.expm1(log_instance[col])

    # Align features with the XAI model input
    features = x_test_xai.columns
    real_instance = log_instance[features].values

    # Compute SHAP and inject real-world values
    shap_values = explainer(x_test_xai.loc[[target_id]])
    shap_values.data = real_instance

    # Render Waterfall plot
    shap.plots.waterfall(shap_values[0], max_display=15, show=False)
    plt.gcf().set_size_inches(12, 6)
    plt.title(f"{title} (ID: {target_id})", fontsize=14, pad=15)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()

    # Print clean terminal output
    print(f"\nReal Feature Values (ID: {target_id}):")
    print(
        log_instance[features].T.to_string(
            header=False, float_format=lambda x: f"{x:.2f}"
        )
    )