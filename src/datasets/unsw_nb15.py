# IMPORTS
import pandas as pd
from pathlib import Path

def load_unsw(data_dir: Path) -> pd.DataFrame:
    """ Loads, concatenates and cleans the UNSW-NB15 raw dataset partitions.

    Read the four csv files that make up the UNSW-NB15 dataset and concatenate them into a single shuffled Dataframe
    along with the column names. As well as cleaning the dataset by standardizing the attack category labels and 
    handling mistyped classes and missing values in the attack_cat column.

    Args:
        data_dir: Path to the directory containing the UNSW-NB15 CSV files
            ('UNSW-NB15_1.csv' through 'UNSW-NB15_4.csv' and 'UNSW-NB15_features.csv').

    Returns:
        pd.DataFrame: The complete, cleaned, and shuffled dataset ready for
            the UNSW-especific preprocessing pipeline.
    
    """

    # Loading dataset files
    df1 = pd.read_csv(data_dir / 'UNSW-NB15_1.csv', sep=',', header=None)
    df2 = pd.read_csv(data_dir /'UNSW-NB15_2.csv', sep=',', header=None)
    df3 = pd.read_csv(data_dir /'UNSW-NB15_3.csv', sep=',', header=None)
    df4 = pd.read_csv(data_dir /'UNSW-NB15_4.csv', sep=',', header=None)

    # Loading column names
    df_features = pd.read_csv(
        data_dir / 'UNSW-NB15_features.csv',
        encoding='latin1'
    )

    # Concatenating dataset files
    df = pd.concat([df1, df2, df3, df4], ignore_index=True)

    # Shuffle the dataset to ensure reproducible results
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Assign column names to the dataset
    features = df_features['Name'].to_list()

    # Fix the column name "ct_src_ ltm"
    df.columns = features
    df = df.rename(columns={'ct_src_ ltm': 'ct_src_ltm'})

    # Standardize attack category labels
    df['attack_cat'] = df['attack_cat'].str.strip()
    df['attack_cat'] = df['attack_cat'].replace({
        'Backdoors': 'Backdoor'
    })

    # Handle missing values in attack_cat:
    # Missing values correspond to the "Normal" class.
    # Since the model cannot handle missing values, replace them with "Normal".
    df['attack_cat'] = df['attack_cat'].fillna('Normal')

    return df


def handle_missing_values(df) -> pd.DataFrame:
    """
    Handle missing values for protocol-specific features.

    Missing values in is_ftp_login are replaced with 0 because, outside the
    FTP protocol context, a login event is not applicable and the expected
    logical value is zero. The feature is then converted into a binary
    indicator, where any value greater than 0 becomes 1, representing the
    presence of an FTP login.

    The ct_flw_http_mthd feature represents the number of associated flows
    containing HTTP methods (e.g., GET and POST), serving as a measure of HTTP
    activity within a network flow. Since this metric is only applicable to
    HTTP traffic, missing values are replaced with 0, which is the expected
    value for non-HTTP services.

    Args:
        df: The cleaned and shuffled UNSW-NB15 dataset.

    Returns:
        pd.DataFrame: The dataset with missing values handled for protocol-specific features.

    """

    # Replace missing values in is_ftp_login with 0
    df['is_ftp_login'] = df['is_ftp_login'].fillna(0)

    # Convert to a binary feature (any value > 0 becomes 1)
    df['is_ftp_login'] = (df['is_ftp_login'] > 0).astype(int)

    # Replace missing values in ct_flw_http_mthd with 0
    df['ct_flw_http_mthd'] = df['ct_flw_http_mthd'].fillna(0)

    return df


def remove_features(df) -> pd.DataFrame:
    """
    Remove selected features from the dataset.

    Explanation of why the features in `drop_columns` were removed:

    * srcip and dstip are the columns corresponding to the source and destination IP
    addresses of the data instances. Using both would cause the model to overfit,
    since it would start memorizing which IPs are normal and which correspond to attacks.

    * Stime and Ltime are the columns corresponding to the start and end times of the
    network flows. As both of them are timestamps, they are not useful for the model 
    and could lead to overfitting.

    * proto, service, and state are categorical features representing the protocol,
    service, and connection state, respectively. Their use is not desirable because
    their values would need to be encoded into numbers, and in general, they are not
    related to the flow features we are currently using. However they could be used in 
    future work to improve the model's performance, as we are fully aware of their 
    importance in Intrusion Detection Systems.

    Args:
        df: The cleaned and shuffled UNSW-NB15 dataset.

    Returns:
        pd.DataFrame: The dataset with selected features removed.    

    """

    # Features to remove
    drop_columns = [
        'srcip', 'dstip',                       # Identifiers
        'Stime', 'Ltime',                       # Flow start and end times
        'proto', 'state', 'service',            # Categorical features
        'attack_cat',                           # Multiclass column representing the attack types
        
    ]

    # Remove the selected features
    df = df.drop(drop_columns, axis=1, errors='ignore')

    return df


def convert_numeric_features(df) -> pd.DataFrame:
    """
    Convert numerical features to numeric data types.

    Args:
        df: The cleaned and shuffled UNSW-NB15 dataset with missing values and especific features removed.

    Returns:
        pd.DataFrame: The dataset with numerical features converted.

    """

    # Columns treated as categorical
    categorical = ['proto', 'state', 'service']

    # Columns treated as numerical
    numeric = [c for c in df.columns if c not in categorical + ['Label']]

    # Convert all numerical columns to numeric data types.
    # Values that cannot be converted become NaN and are then replaced with 0.
    df[numeric] = df[numeric].apply(pd.to_numeric, errors='coerce').fillna(0)

    return df


def generate_features(df) -> pd.DataFrame:
    """ 
    Generates domain-specific network interaction features, ratios, and aggregations 
    from raw traffic metrics.

    Ratios were created to identify significant differences between the transmitted
    and received flow features. For example, if the number of transmitted bytes
    (sbytes) is much greater than the number of received bytes (dbytes), the
    byte_ratio feature will have a very high value, indicating a possible
    high-volume data attack.

    The aggregation of some features works in a similar way. By summing the
    transmitted and received amounts of data, we create features capable of
    identifying values that are statistically much higher or lower than expected
    for a normal connection.

    Feature interactions can also indicate whether there has been any change
    relative to the normal traffic of a connection. For example, multiplying
    sbytes and Spkts creates a feature that helps the model understand the
    relationship between these two features.

    Args:
        df: The UNSW-NB15 dataset.

    Returns:
        pd.DataFrame: The dataset with new features generated.

    """

    # Ratios - source and destination value ratios
    df['byte_ratio'] = df['sbytes'] / (df['dbytes'] + 1)
    df['pkt_ratio'] = df['Spkts'] / (df['Dpkts'] + 1)
    df['load_ratio'] = df['Sload'] / (df['Dload'] + 1)
    df['jit_ratio'] = df['Sjit'] / (df['Djit'] + 1)
    df['inter_pkt_ratio'] = df['Sintpkt'] / (df['Dintpkt'] + 1)

    # Aggregation - sum of source and destination values
    df['total_bytes'] = df['sbytes'] + df['dbytes']
    df['total_pkts'] = df['Spkts'] + df['Dpkts']
    df['total_load'] = df['Sload'] + df['Dload']
    df['total_jitter'] = df['Sjit'] + df['Djit']
    df['total_inter_pkt'] = df['Sintpkt'] + df['Dintpkt']

    # Interactions: (bytes × packets), (load × jitter), (packets × jitter)
    df['byte_pkt_interaction_src'] = df['sbytes'] * df['Spkts']
    df['byte_pkt_interaction_dst'] = df['dbytes'] * df['Dpkts']
    df['load_jit_interaction_src'] = df['Sload'] * df['Sjit']
    df['load_jit_interaction_dst'] = df['Dload'] * df['Djit']
    df['pkt_jit_interaction_src'] = df['Spkts'] * df['Sjit']
    df['pkt_jit_interaction_dst'] = df['Dpkts'] * df['Djit']

    # Statistical feature
    df['mean_pkt_size'] = df['smeansz'] + df['dmeansz']  # Sum of packet sizes

    return df


def load_and_preprocess_unsw(data_dir: Path) -> pd.DataFrame:
    """
    Executes the complete pipeline for loading, cleaning, and
    feature engineering of the UNSW-NB15 dataset.

    Args:
        data_dir: Path to the directory containing the UNSW-NB15 CSV files
            ('UNSW-NB15_1.csv' through 'UNSW-NB15_4.csv' and 'UNSW-NB15_features.csv').

    Returns:
        pd.DataFrame: The complete, cleaned, and shuffled dataset ready for
            the non-especific UNSW-NB15 preprocessing pipeline.

    
    """
    df = load_unsw(data_dir)
    df = handle_missing_values(df)
    df = remove_features(df)
    df = convert_numeric_features(df)
    df = generate_features(df)
    return df