import pandas as pd
import numpy as np

def detect_anomalies_with_zscore(file_path, good_data_end_point=57, z_score_threshold=3.0):
    """
    Analyzes a CSV file to find erroneous data segments using Z-score analysis.

    This method identifies outliers by comparing each point's turn angle and
    velocity delta to the statistical properties of a known "good" data segment.

    Args:
        file_path (str): The path to the input CSV file.
        good_data_end_point (int): The last point number of the known good data.
        z_score_threshold (float): The Z-score value above which a point is
                                   considered an anomaly.

    Returns:
        tuple: A tuple containing the start and end point numbers of the
               erroneous data, or (None, None) if not found.
    """
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        return None, None
    
    # Drop stationary points (combined velocity below theshold)
    df = df.drop(df[df.velocity_before + df.velocity_after < 0.1].index)

    # Step 1: Establish a baseline from the known "good" data segment.
    good_data = df.loc[df['point_num'] <= good_data_end_point]

    good_data = good_data.drop(index=1)

    # Calculate mean and standard deviation for the good data.
    turn_angle_mean = good_data['turn_angle'].mean()
    turn_angle_std = good_data['turn_angle'].std()
    
    velocity_delta_mean = good_data['velocity_delta'].mean()
    velocity_delta_std = good_data['velocity_delta'].std()

    # Step 2: Calculate Z-scores for the entire dataset.
    df['turn_angle_zscore'] = np.abs((df['turn_angle'] - turn_angle_mean) / turn_angle_std)
    df['velocity_delta_zscore'] = np.abs((df['velocity_delta'] - velocity_delta_mean) / velocity_delta_std)

    # Combine the Z-scores into a single metric for clarity.
    df['combined_zscore'] = df[['turn_angle_zscore', 'velocity_delta_zscore']].max(axis=1)

    # Step 3: Identify anomalous points based on the threshold.
    df['is_anomalous'] = df['combined_zscore'] > z_score_threshold
    
    # Step 4: Find the start and end of the anomalous segment.
    anomalous_segments = []
    start_index = None

    df.to_csv("segZscore.csv")

    for i in range(1, len(df)):
        if df.loc[i, 'is_anomalous'] and start_index is None:
            start_index = i
            print(f"+++ Seeing anomaly start at index {i}...")
        elif not df.loc[i, 'is_anomalous'] and start_index is not None:
            # We require a continuous segment of at least 5 points to start.
            if i - start_index > 5:
                anomalous_segments.append((df.loc[start_index, 'point_num'], df.loc[i-1, 'point_num']))
            start_index = None
            print(f"... to index {i}")
    
    
    # Check for an anomaly segment that extends to the end of the data.
    if start_index is not None and len(df) - start_index > 5:
        anomalous_segments.append((df.loc[start_index, 'point_num'], df.loc[len(df)-1, 'point_num']))
        print(f"... to index {i}")

        return None, None

if __name__ == "__main__":
    start_point, end_point = detect_anomalies_with_zscore('segDF.csv')
    
    if start_point is not None and end_point is not None:
        print(f"Start of erroneous data: Point {start_point}")
        print(f"End of erroneous data: Point {end_point}")
    else:
        print("Anomalous data segment could not be identified.")
