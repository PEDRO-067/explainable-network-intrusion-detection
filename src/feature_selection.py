import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import f1_score
from sklearn.inspection import permutation_importance
from sklearn.base import clone  


class ShapFeatureSelection:
    """
    Evaluates global feature importance using SHAP values.

    Args:
        model: The trained classifier instance (e.g., HistGradientBoostingClassifier).
        X_train: A sample of the preprocessed training dataset used as reference for computing
            Shapley values.

    """

    def __init__(self, model, x_train) -> None:
        self.model = model
        self.x_train = x_train
        self._shap_exp = None

    def _compute_shap_values(self) -> shap.Explanation:
        """
        Computes SHAP explanation values for the reduced training dataset.

        Returns:
            The calculated SHAP explanation object.
        """
        if self._shap_exp is None:
            explainer = shap.Explainer(self.model)
            self._shap_exp = explainer(self.x_train)
        return self._shap_exp

    def shap_importance(self) -> pd.DataFrame:
        """
        Calculates the mean absolute SHAP value for each feature across all instances.

        Returns:
            A DataFrame containing feature names and their corresponding mean
            SHAP importance scores, sorted in descending order.
        """
        shap_vals = self._compute_shap_values().values
        mean_importance = np.abs(shap_vals).mean(axis=0)

        return pd.DataFrame({
            "Feature": self.x_train.columns,
            "Importance": mean_importance,
        }).sort_values(by="Importance", ascending=False).reset_index(drop=True)

    def plot_beeswarm(self):
        """
        Generates and displays a SHAP beeswarm plot for global feature evaluation.
        """
        shap.plots.beeswarm(self._compute_shap_values())



class LocoFeatureSelection:
    """
    Evaluates global feature importance using Leave-One-Covariate-Out (LOCO).

    LOCO measures feature importance by removing
    one feature, retraining the model, and comparing the resulting performance
    with the original model.

    Args:
        model: The classifier instance (e.g., HistGradientBoostingClassifier).
        x_train: A reduced training subsample derived from the original preprocessed X_train.
        y_train: Target labels corresponding to the reduced training subsample.
        x_test: A reduced validation subsample derived from the original preprocessed X_train.
        y_test: Target labels corresponding to the reduced validation subsample.
        metric: The evaluation metric function.
    """
    def __init__(self, model, x_train, y_train, x_test, y_test, metric=f1_score):
        self.model = model
        self.x_train = x_train
        self.y_train = y_train
        self.x_test = x_test    
        self.y_test = y_test   
        self.metric = metric

    def loco_importance(self) -> pd.DataFrame:        
        """
        Executes the LOCO retraining loop and calculates feature importance scores.

        Returns:
            A DataFrame containing feature names and their corresponding LOCO
            importance score sorted in descending order.
        """

        # Creates and trains a local baseline model, 
        # ensuring the use of a clean and impartial instance of the model for LOCO evaluation.
        local_baseline_model = clone(self.model)
        local_baseline_model.fit(self.x_train, self.y_train)
        
        # Baseline score evaluated on the test set
        baseline_score = self.metric(self.y_test, local_baseline_model.predict(self.x_test), average='macro')
        
        loco_importances = []
        features = list(self.x_train.columns)

        print(f"Retraining the model {len(features)} times...")
        
        for feature in features:
            # Dropping feature from training and test sets
            x_train_loco = self.x_train.drop(columns=[feature])
            x_test_loco  = self.x_test.drop(columns=[feature])

            model_clone = clone(self.model)
            model_clone.fit(x_train_loco, self.y_train)

            # Evaluate test performance on the reduced feature space
            reduced_score = self.metric(self.y_test, model_clone.predict(x_test_loco), average='macro')
            importance = baseline_score - reduced_score
            loco_importances.append(importance)

        return pd.DataFrame({
            "Feature": features,
            "Importance": loco_importances,
        }).sort_values(by="Importance", ascending=False).reset_index(drop=True)



class PfiFeatureSelection:
    """
    Evaluates global feature importance using Permutation Feature Importance (PFI).

    PFI estimates the feature importance by randomly shuffling its values in the test set 
    and evaluating the resulting decrease in the model's predictive performance. A larger 
    performance drop indicates a more important feature.

    Args:
        model: The trained classifier instance (e.g., HistGradientBoostingClassifier).
        x_test: A reduced validation subsample derived from the original preprocessed X_train.
        y_test: Target labels corresponding to the reduced validation subsample.
        metric: The evaluation metric used to score performance drops (defaults to 'f1_macro').
    """
    def __init__(self, model, x_test, y_test, metric='f1_macro'):    
        self.model = model
        self.x_test = x_test
        self.y_test = y_test
        self.metric = metric

    
    def compute_pfi(self, n_repeats=5, random_state=42) -> pd.DataFrame:
        """
        Executes the Permutation Feature Importance calculation.

        Args:
            n_repeats: Number of times to permute a feature.
            random_state: Pseudo-random number generator state for shuffling.

        Returns:
            A DataFrame containing feature names, their mean importance scores,
            and the standard deviation of importance over repeats, sorted
            in descending order.
        """
        result = permutation_importance(
            self.model,
            self.x_test,
            self.y_test,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=None,
            scoring=self.metric
        )

        return pd.DataFrame({
            "Feature": self.x_test.columns,
            "Importance": result.importances_mean,
            "Importance Std": result.importances_std
        }).sort_values(by="Importance", ascending=False).reset_index(drop=True)
    


# ------------------------------------------------------------------------------

def calculate_ranking(df_list) -> pd.DataFrame:
    """
    Calculates the output of the final selected features based on their importance scores 
    across the multiple individual DataFrames each provided by the XAI methods (SHAP, LOCO, PFI). 
    The score is calculated based on the position of the feature in each DataFrame, with higher 
    positions receiving higher scores. The final ranking is a DataFrame that lists the features 
    and their cumulative scores across all provided DataFrames.

    Args:
        df_list: A list of DataFrames containing feature importance scores.

    Returns:
        pd.DataFrame: A DataFrame with the final ranking of features.
    """
    scores = {}

    for df in df_list:
        n = len(df)
        for position, feature in enumerate(df["Feature"]):
            points = n - position
            scores[feature] = scores.get(feature, 0) + points

    ranking = (
        pd.DataFrame(scores.items(), columns=["Feature", "Score"])
        .sort_values(by="Score", ascending=False)
        .reset_index(drop=True)
    )

    return ranking



def plot_xai_importance(df, title="Feature Importance", top_n=15, x_col="Importance", y_col="Feature"):
    """
    Plot the feature importance scores provided by the XAI methods (SHAP, LOCO, PFI) in a bar plot.

    Args:
        df: A DataFrame containing feature importance scores.
        title: The title of the plot.
        top_n: The number of top features to display.
        x_col: The column name for the x-axis (importance scores).
        y_col: The column name for the y-axis (feature names).

    Returns:
        None
    """

    top_features = df.head(top_n)

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=top_features,
        x=x_col,
        y=y_col,
        hue=y_col,
        palette="viridis",
        legend=False,
    )

    plt.title(f"{title} (Top {top_n})", fontsize=14, fontweight="bold")
    plt.xlabel("Importance Score", fontsize=12)
    plt.ylabel("Features", fontsize=12)

    plt.tight_layout()

    plt.show()
    plt.close()

