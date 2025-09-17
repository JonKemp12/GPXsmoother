import pandas as pd
import numpy as np

def find_anomalies(file_path):
    """
    Analyzes a CSV file of GPX data to find the start and end points of
    erroneous data based on the variance of turn angles and velocity changes.

    Args:
        file_path (str): The path to the input CSV file.

    Returns:
        tuple: A tuple containing the start and end point numbers of the
               erroneous data, or (None, None) if not found.
    """
    try:
        # Load the data
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        return None, None

    # Calculate a combined metric for "erroneous" data behavior.
    # The absolute values of turn_angle and velocity_delta are good indicators.
    # We'll use a standardized value to make sure they contribute equally.
    df['combined_metric'] = (
        np.abs(df['turn_angle'] / df['turn_angle'].std()) +
        np.abs(df['velocity_delta'] / df['velocity_delta'].std())
    )

    # Let look at velocity change * turn_angle as smooth track should be smallish
    df['velocity_angle'] = (np.abs(df['turn_angle']) * 
                            (np.abs(df['velocity_before']) + np.abs(df['velocity_before'])))

    # Use a rolling window to calculate the variance of the combined metric.
    # A window size of 10 is a good starting point to smooth out noise.
    window_size = 10
    df['rolling_variance'] = df['combined_metric'].rolling(window=window_size).var()

    # Define a threshold based on the variance of the initial "good" data.
    # We use the first 65 points as a baseline as suggested by the user.
    initial_good_data_variance = df['rolling_variance'].iloc[0:65].mean()
    # A multiple of the initial variance serves as a robust threshold.
    # We use a factor of 5 as a starting point. This may need adjustment.
    threshold = initial_good_data_variance * 5

    start_of_erroneous_data = None
    end_of_erroneous_data = None
    is_erroneous_segment = False

    print(f"Initial good variance: {initial_good_data_variance}, Threshold: {threshold}")
    
    # Iterate through the data to find the segments.
    for i in range(len(df)):
        current_point_num = df.loc[i, 'point_num']
        current_variance = df.loc[i, 'rolling_variance']

        # Check for the start of the erroneous segment.
        # The window must be full, and the variance must exceed the threshold.
        if not is_erroneous_segment and i >= window_size and current_variance > threshold:
            start_of_erroneous_data = current_point_num
            is_erroneous_segment = True
            print(f"+++ Start of erroneous data: Point {start_of_erroneous_data}, Current variance: {current_variance}...")
            
        # Check for the end of the erroneous segment.
        # It ends when the variance drops back below the threshold.
        # We also require a small buffer (e.g., 5 points) to avoid false endings.
        elif is_erroneous_segment and current_variance < threshold and (i - df[df['point_num'] == start_of_erroneous_data].index.values[0]) > 5:
            end_of_erroneous_data = current_point_num
            # We found a segment, so we can break the loop.
            # If there are multiple segments, the logic could be extended.
            is_erroneous_segment = False
            print(f"... to Point: {end_of_erroneous_data}, Current variance: {current_variance}")

    df.to_csv('segDF.csv')


    # If an erroneous segment was started but not ended, the end is the last point.
    if is_erroneous_segment and end_of_erroneous_data is None:
        end_of_erroneous_data = df['point_num'].iloc[-1]

    return start_of_erroneous_data, end_of_erroneous_data

if __name__ == "__main__":
    start_point, end_point = find_anomalies('seg.csv')
    
    if start_point is not None and end_point is not None:
        print(f"Start of erroneous data: Point {start_point}")
        print(f"End of erroneous data: Point {end_point}")
    else:
        print("Anomalous data segment could not be identified.")
