import gpxpy
import pandas as pd
import numpy as np
from math import radians, degrees, atan2, sin, cos, sqrt

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculates the distance between two geographical points using the Haversine formula.
    Returns the distance in meters.
    """
    R = 6371000  # Radius of Earth in meters
    phi1 = radians(lat1)
    phi2 = radians(lat2)
    delta_phi = radians(lat2 - lat1)
    delta_lambda = radians(lon2 - lon1)

    a = sin(delta_phi / 2)**2 + cos(phi1) * cos(phi2) * sin(delta_lambda / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    return R * c

def bearing(lat1, lon1, lat2, lon2):
    """
    Calculates the bearing between two points.
    Returns the bearing in degrees.
    """
    lat1_rad = radians(lat1)
    lat2_rad = radians(lat2)
    lon1_rad = radians(lon1)
    lon2_rad = radians(lon2)

    y = sin(lon2_rad - lon1_rad) * cos(lat2_rad)
    x = cos(lat1_rad) * sin(lat2_rad) - sin(lat1_rad) * cos(lat2_rad) * cos(lon2_rad - lon1_rad)
    
    initial_bearing = degrees(atan2(y, x))
    return (initial_bearing + 360) % 360

def gpx_to_dataframe(gpx_file_path):
    """
    Reads a GPX file and creates a pandas DataFrame with track point data,
    including velocity and turn angles.
    """
    try:
        with open(gpx_file_path, 'r') as gpx_file:
            gpx = gpxpy.parse(gpx_file)
    except FileNotFoundError:
        print(f"Error: GPX file not found at '{gpx_file_path}'")
        return pd.DataFrame()

    # Create an empty list to store track point data
    track_points_data = []

    # Iterate through all tracks, segments, and points
    for track in gpx.tracks:
        for segment in track.segments:
            for i, point in enumerate(segment.points):
                # Ensure the point has a timestamp before adding it
                if point.time is not None:
                    track_points_data.append({
                        'point_num': i,
                        'latitude': point.latitude,
                        'longitude': point.longitude,
                        'elevation': point.elevation,
                        'time': point.time
                    })

    # Create the initial DataFrame
    df = pd.DataFrame(track_points_data)
    
    if df.empty:
        print("No track points with timestamps found in the GPX file.")
        return df

    # --- Calculations for velocity and turn angle ---
    
    # Calculate time difference between consecutive points
    df['time_delta'] = df['time'].diff().dt.total_seconds().fillna(0)
    
    # Calculate distance between consecutive points
    # We use a loop for this as it's cleaner for `haversine_distance`
    distances = [0]
    for i in range(1, len(df)):
        dist = haversine_distance(
            df.loc[i - 1, 'latitude'], df.loc[i - 1, 'longitude'],
            df.loc[i, 'latitude'], df.loc[i, 'longitude']
        )
        distances.append(dist)
    df['distance'] = distances

    # Calculate velocity for each segment
    # Handle division by zero for stationary points
    df['velocity_after'] = df['distance'] / df['time_delta'].replace(0, np.nan)
    df['velocity_before'] = df['velocity_after'].shift(1)
    df['velocity_delta'] = df['velocity_after'] - df['velocity_before']
    
    # Calculate turn angle for each point
    bearings = [0]
    for i in range(1, len(df)):
        brg = bearing(
            df.loc[i - 1, 'latitude'], df.loc[i - 1, 'longitude'],
            df.loc[i, 'latitude'], df.loc[i, 'longitude']
        )
        bearings.append(brg)
    df['bearing'] = bearings

    df['bearing_before'] = df['bearing'].shift(1)
    df['bearing_after'] = df['bearing'].shift(-1)
    
    # The turn angle is the difference in bearings. Adjust for angles crossing 0/360.
    df['turn_angle'] = np.abs(df['bearing_after'] - df['bearing_before'])
    df['turn_angle'] = df['turn_angle'].apply(lambda x: x if x <= 180 else 360 - x)
    
    # Clean up the DataFrame for the final output
    df = df.drop(columns=['time', 'time_delta', 'distance', 'bearing', 'bearing_before', 'bearing_after'])

    return df

if __name__ == "__main__":
    df_gpx = gpx_to_dataframe('seg.gpx')
    if not df_gpx.empty:
        print(df_gpx.head())
        print("\nDataFrame created successfully. You can now use this DataFrame for your analysis.")
