#IMPORTS
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
import numpy as np

def split_dataset(df, target) -> tuple:
    """
    Split the dataset into training and testing sets.

    Args:
        df: The specific-preprocessed UNSW-NB15 dataset.
        target: The name of the target column.

    Returns:
        tuple: A tuple containing the training and testing sets for features and labels.
    """

    # X = features, y = target (the goal is to identify whether it is normal or an attack
    # where 0 = Normal and 1 = Attack)
    y = df[target]
    X = df.drop(target, axis=1)

    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,       # 20% for testing
        random_state=42,     # Ensures the same split every time
        stratify=y           # Ensures the same attack proportion in both training and testing sets
    )

    return X_train, X_test, y_train, y_test



def encode_categorical_features(X_train, X_test):
    """
    Encode categorical features using OrdinalEncoder.

    Args:
        X_train: Training feature set.
        X_test: Testing feature set.

    Returns:
        tuple: Encoded X_train, X_test and fitted encoder.
    """

    categorical_features = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        dtype=int
    )

    X_train[categorical_features] = encoder.fit_transform(
        X_train[categorical_features]
    )

    X_test[categorical_features] = encoder.transform(
        X_test[categorical_features]
    )

    return X_train, X_test, encoder



def apply_log_transformation(X_train, X_test):
    """
    Apply logarithmic transformation to highly skewed numerical features.

    Args: 
        X_train: The training set features.
        X_test: The testing set features.

    Returns:
        tuple: A tuple containing the transformed training and testing sets, 
        and a list of columns that were log-transformed.
    """

    # Select only numerical features from the training set for analysis
    categorical_features = ["proto", "service", "state"]
    numerical_features = [
        c for c in X_train.columns
        if c not in categorical_features
    ]

    # Define skewness threshold
    skew_limit = 1.0
    cols_to_log = []

    for col in numerical_features:
        # Calculate skewness only on the training set
        skewness = X_train[col].skew()

        if skewness > skew_limit and X_train[col].min() >= 0:
            # Do not transform negative skewness
            if X_train[col].min() >= 0:
                cols_to_log.append(col)

    print(f"Highly skewed features detected: {len(cols_to_log)}")
    print(f"List: {cols_to_log}")

    # Apply transformation to the training set
    X_train[cols_to_log] = np.log1p(X_train[cols_to_log])

    # Apply transformation to the test set (using the list defined by training)
    # If the test set contains negative values where the training set did not,
    # it may cause an error.
    # clip(lower=0) means that negative values in the test set are replaced by 0 before applying log.
    X_test[cols_to_log] = np.log1p(X_test[cols_to_log].clip(lower=0))

    return X_train, X_test, cols_to_log



def apply_standard_scaling(X_train, X_test):
    """
    Apply StandardScaler transformation to numerical features.

    Args:
        X_train: The training set features.
        X_test: The testing set features.

    Returns:
        tuple: A tuple containing the transformed training and testing sets, and the fitted preprocessor.
    """

    # Select only numerical features from the training set
    categorical_features = ["proto", "service", "state"]
    numerical_features = [
        c for c in X_train.columns
        if c not in categorical_features
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features)
        ],
        remainder='passthrough'
    )

    # Make sklearn return a DataFrame automatically
    preprocessor.set_output(transform="pandas")

    # Fit on training data
    preprocessor.fit(X_train)

    # Transform training and test data
    X_train = preprocessor.transform(X_train)
    X_test = preprocessor.transform(X_test)

    # Fix column names
    X_train.columns = (
        X_train.columns
        .str.replace('num__', '')
        .str.replace('remainder__', '')
    )

    X_test.columns = (
        X_test.columns
        .str.replace('num__', '')
        .str.replace('remainder__', '')
    )

    return X_train, X_test, preprocessor

