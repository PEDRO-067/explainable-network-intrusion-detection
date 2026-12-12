import time
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.stats import loguniform, randint

def get_model(model_name, params=None, categorical_features=None):
    """
    Returns an instance of the requested model.
    If params are provided, applies the hyperparameters 

    Args:
        model_name: The name of the model to retrieve.
        params: A dictionary of hyperparameters to set for the model.

    Returns:
        sklearn.base.BaseEstimator: An instance of the requested model.
    """
    models = {
        'HGBC': HistGradientBoostingClassifier(
            random_state=42,
            class_weight='balanced',
            categorical_features = categorical_features,
            early_stopping=True,
            )
        # 'RandomForest': ...
    }

    if model_name not in models:
        raise ValueError(f"Model {model_name} is not available.")

    model = models[model_name]

    # If the best parameters already exist,
    # set_params updates the Scikit-Learn instance instantly:
    if params:
        model.set_params(**params)

    return model


def get_search_space(model_name) -> dict:
    """
    Returns the specific hyperparameter distribution dictionary 
    for RandomizedSearchCV based on the selected model.

    Args: 
        model_name: The name of the model to retrieve the search space for.

    Returns:
        dict: A dictionary containing the hyperparameter distributions for RandomizedSearchCV.
    """
    spaces = {
        'HGBC': {
            'learning_rate': loguniform(0.01, 0.2),
            'max_iter': randint(100, 300),
            'max_depth': [None, 5, 10, 15, 20],
            'l2_regularization': loguniform(1e-4, 10.0),
            'min_samples_leaf': randint(10, 50)
        }
    }

    if model_name not in spaces:
        raise ValueError(f"Search space for {model_name} is not defined.")

    return spaces[model_name]


def optimize_hyperparameters(x_train, y_train, model, params_space, n_iter=20, cv=5) -> dict:
    """
    Optimizes model hyperparameters using RandomizedSearchCV.

    Args:
        x_train: The training set features.
        y_train: The training set target.
        model: The model instance to optimize.
        params_space: The hyperparameter search space.
        n_iter: The number of parameter settings that are sampled.
        cv: The number of cross-validation folds.

    Returns:
        dict: A dictionary containing the best hyperparameters found.
    """

    start_time = time.time()

    optimizer = RandomizedSearchCV(
        estimator=model,                  # passed as parameter
        param_distributions=params_space, # passed as parameter
        n_iter=n_iter,
        cv=cv,
        scoring='f1_macro',  # Focuses on f1_macro considering class imbalance
        n_jobs=-1,
        random_state=42
    )

    # Train the optimizer
    optimizer.fit(x_train, y_train)

    total_time = (time.time() - start_time) / 60
    print(f"Optimization completed in {total_time:.2f} minutes")
    print(f"Best F1-Macro found in CV: {optimizer.best_score_:.4f}")
    print("Best Parameters:")

    for param, value in optimizer.best_params_.items():
        print(f"   - {param}: {value}")

    # Return the dictionary with the best parameters
    return optimizer.best_params_