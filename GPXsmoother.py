import gpxpy
import numpy as np
import argparse
import sys
import pandas as pd
from math import radians, degrees, atan2, sin, cos, sqrt

# --- User-adjustable Constants for Filtering ---
# Adjust these values based on your activity (e.g., cycling, running, walking)
# and the typical noise in your data.

# Maximum allowed speed in kilometers per hour. A point will be considered
# spurious if the segment leading to it exceeds this speed.
MAX_SPEED_KMH = 80.0

# Maximum allowed acceleration in meters per second squared. This helps
# filter out points that indicate an unrealistic, instantaneous burst of speed.
MAX_ACCEL_MPS2 = 6.0

# Maximum allowed turning angle in degrees. A large angle change over a short
# distance can indicate a GPS jump rather than a physical turn.
MAX_TURN_ANGLE_DEG = 120.0

# The window size for the moving average filter. A larger window creates a
# smoother track but can also remove some legitimate detail. A value of 3 or 5
# is a good starting point. This value should be an odd number.
WINDOW_SIZE = 5

# Stationary distance is the distance from last_valid_point when stationary in mtetres.
# At this point there may be many points that add no information so they can be
# averaged to a single point between the last_valid_point and the next current point.
# In testing this seems to be 0.0m small distances add little useful data.
# From here, any MAX_TURN_ANGLE is potentially valid?
STATIONARY_DSTANCE = 0.2

# Use a rolling window to calculate the variance of the combined metric.
# A window size of 10 is a good starting point to smooth out noise.
VARIANCE_WINDOW_SIZE = 10

# Define a threshold based on the variance of "good" data.
# Analysis of known coherent track points shows a low level of variance ~0.96
# But when GPS jitter occurs this jumps to > 2.0 with small sections between 1.0 & 2.0
# May need to experiment with this (or make it dependant on type of activity walking, cycling etc.) 
#TODO
VARIANCE_THRESHOLD = 1.5

def debug(str):
    """
    Output debug strings to output stream
    """
    print(str, file=sys.stderr)

# --- Helper Functions for Calculations ---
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

def calculate_bearing(lat1, lon1, lat2, lon2):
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


def apply_moving_average(points, window_size):
    """
    Applies a moving average filter to the track points to smooth the coordinates.
    Modifies the points list in place.
    """
    if window_size % 2 == 0:
        debug("Warning: Moving average window size should be an odd number. Using next odd number.")
        window_size += 1
    
    half_window = window_size // 2
    
    # Create a copy to avoid modifying points while iterating
    original_points = list(points)
    
    for i in range(len(original_points)):
        start = max(0, i - half_window)
        end = min(len(original_points), i + half_window + 1)
        
        subset = original_points[start:end]
        
        avg_lat = sum(p.latitude for p in subset) / len(subset)
        avg_lon = sum(p.longitude for p in subset) / len(subset)
        avg_ele = sum(p.elevation for p in subset) / len(subset) if any(p.elevation for p in subset) else None
        
        points[i].latitude = avg_lat
        points[i].longitude = avg_lon
        points[i].elevation = avg_ele

def average_point_from_list(points):
    """
    Returns a new GPXTrackPoint that is the average of the given list of points.
    """
    if not points:
        return None
    
    # Initialise a temp point from the first item
    av_point = points[0]

    av_point.latitude = sum(p.latitude for p in points) / len(points)
    av_point.longitude = sum(p.longitude for p in points) / len(points)
    av_point.elevation = None

    if any(p.elevation is not None for p in points):
        av_point.elevation = sum(p.elevation for p in points if p.elevation is not None) / len([p for p in points if p.elevation is not None])

    av_point.time = points[-1].time if hasattr(points[-1], 'time') else None

    return av_point

def track_to_dataframe(points):
    """
    Create a Pandas dataframe (df) from the track point data,
    including velocity and turn angles,
    and return it.  
    """

    # Create an empty list to store track point data
    track_points_data = []

    # Iterate through all tracks, segments, and points
    for i, point in enumerate(points):
        # Ensure the point has a timestamp before adding it
        if point.time is not None:
            track_points_data.append({
                'point_num': i,
                'track_point': point,
                'latitude': point.latitude,
                'longitude': point.longitude,
                'elevation': point.elevation,
                'time': point.time
            })

    # Create the initial DataFrame
    df = pd.DataFrame(track_points_data)
    
    if df.empty:
        debug("No track points with timestamps found in the GPX file.")
        return df

    # --- Calculations for velocity and turn angle ---
    
    # Calculate time difference, zeros are caused by 2 points in the same second.
    # This usually occurs because the previous delta was 2 so just make it 1.0.
    df['time_delta'] = df['time'].diff().dt.total_seconds()
    df['time_delta'] = df['time_delta'].replace(0.0, 1.0)
    df.loc[0, 'time_delta'] = 1.0       # Set first to 1.0
    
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
    # time_delta should never be zero
    df['velocity_after'] = df['distance'] / df['time_delta']
    df['velocity_before'] = df['velocity_after'].shift(1)
    df['velocity_delta'] = df['velocity_after'] - df['velocity_before']
    
    # Calculate turn angle for each point
    bearings = [0]
    for i in range(1, len(df)):
        brg = calculate_bearing(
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
    # df = df.drop(columns=['time', 'time_delta', 'distance', 'bearing', 'bearing_before', 'bearing_after'])
    df = df.drop(columns=['bearing', 'bearing_before', 'bearing_after'])

    return df

def remove_fast_turns(points, threshold):
    """
    In the real world, it is not possible to have high turn_angles at high speed.
    Therefore, filter out points showing speed_angles greater than a theshold
    and return the filtered points.
    """
    # Create the dataframe from the given points
    df = track_to_dataframe(points)

    before_len = len(df)

    debug(f"remove_fast_turns(): starts with {len(df)} points")
    # Let look at velocity change * turn_angle as smooth track should be smallish
    df['turn_speed'] = (np.abs(df['turn_angle']) * 
                        (np.abs(df['velocity_before']) + np.abs(df['velocity_after'])))
    
    # Drop points with high combined velocity
    df = df.drop(df[df.turn_speed > threshold].index)

    debug(f"remove_fast_turns(): left with {len(df)} points")

    df.to_csv("debugVelAng.csv")

    # Build track from points in df
    good_points = df['track_point'].to_list()

    # Replace the old track points with the filtered ones.
    debug(f"- Removed high velocity-angle points. Returning {len(good_points)} of {before_len}")
    return good_points


def remove_variance(points, threshold, window_size):
    """
    Statistical analysis of a recorded bike track showed that a coherent track has low variance in turn_angles
    and velocity. 
    This routine was intended to identify track sections that showed the beginning and end of high variance
    and remove them from the track. It doesn't work well.
    It might be possible to use high-variance to identify and remove individual points instead - tbc.

    We will build a Panda data frame so that we can detect the sections of high variance in direction & velocity
    and then remove those points from the track
    """
    # Create the dataframe from the given points
    df = track_to_dataframe(points)

    # Calculate a combined metric for "erroneous" data behavior.
    # The absolute values of turn_angle and velocity_delta are good indicators.
    # We'll use a standardized value to make sure they contribute equally.
    df['combined_metric'] = (
        np.abs(df['turn_angle'] / df['turn_angle'].std()) +
        np.abs(df['velocity_delta'] / df['velocity_delta'].std())
    )

    # Use a rolling window to calculate the variance of the combined metric.
    df['rolling_variance'] = df['combined_metric'].rolling(window=window_size).var()

    start_of_erroneous_data = None
    end_of_erroneous_data = None
    is_erroneous_segment = False

    debug(f"Variance Threshold: {threshold}")

    coherent_track_pts = []
    jitter_track_pts = []
    
    # Iterate through the data to find the segments.
    for i in range(len(df)):
        current_point_num = df.loc[i, 'point_num']
        current_variance = df.loc[i, 'rolling_variance']

        # Check for the start of the erroneous segment.
        # The window must be full, and the variance must exceed the threshold.
        if not is_erroneous_segment and i >= window_size and current_variance > threshold:
            start_of_erroneous_data = current_point_num
            is_erroneous_segment = True
            debug(f"Start of erroneous data: Point {start_of_erroneous_data}, Current variance: {current_variance}")
            
        # Check for the end of the erroneous segment.
        # It ends when the variance drops back below the threshold.
        # We also require a small buffer (e.g., 5 points) to avoid false endings.
        elif is_erroneous_segment and current_variance < threshold and (i - df[df['point_num'] == start_of_erroneous_data].index.values[0]) > 5:
            end_of_erroneous_data = current_point_num
            # We found a segment, so we can break the loop.
            # If there are multiple segments, the logic could be extended.
            is_erroneous_segment = False
            debug(f"End of erroneous data: Point {end_of_erroneous_data}, Current variance: {current_variance}")

    # Build a list of coherent track points to be kept and
    # Build a list of the erroneous track points as we may need to add an avarage point to replace it.
    if is_erroneous_segment:
        jitter_track_pts.append(points[current_point_num])
    else:
        coherent_track_pts.append(points[current_point_num])

    # If an erroneous segment was started but not ended, the end is the last point.
    if is_erroneous_segment and end_of_erroneous_data is None:
        end_of_erroneous_data = df['point_num'].iloc[-1]

    return coherent_track_pts

def remove_stationary_points(points, min_distance):
    """
    Remove points that are very close together and return the rest.
    """
    # List to collect stationary points (very close to last_valid_point)
    stationary_points = []
    # List to collect non-stationary points we want to return
    new_points = []

    total_points = len(points)

    # The first point is always considered valid
    last_valid_point = points[0]
    new_points.append(last_valid_point)

    # Initialise skipped points counter to report first & last deleted points
    reported_skipped = 0
    
    # Iterate through the points, starting from the second one, to filter stationary points
    for i in range(1, total_points):
        current_point = points[i]
        
        # Ensure point has a timestamp to calculate speed
        if not current_point.time or not last_valid_point.time:
            new_points.append(current_point)
            last_valid_point = current_point
            continue
        
        # Average points that are very near last_valid_point into a single point
        distance_meters = haversine_distance(last_valid_point.latitude, last_valid_point.longitude, 
                                             current_point.latitude, current_point.longitude)
        if distance_meters < min_distance:
            # debug(f"+++ {i}: {distance_meters}")
            stationary_points.append(current_point)
            continue
        
        if len(stationary_points) > 0:
            # Set last_valid_point to average of stationary_points + current_point and store it
            stationary_points.append(current_point)
            last_valid_point = average_point_from_list(stationary_points)
            new_points.append(last_valid_point)
            # debug(f"+++ Averaged {len(stationary_points)} to point[{i}]")
            stationary_points.clear()

        
        # Good data so (so report if skipped any)
        if reported_skipped > 0:
            debug(f"Kept point {i} after skipping {reported_skipped} points")
            reported_skipped = 0
        
        # If the point passes all checks, add it to the new segment
        new_points.append(current_point)
        last_valid_point = current_point

    if reported_skipped > 0:
            debug(f"Kept point {i} after skipping {reported_skipped} points")
            reported_skipped = 0

    return new_points

def debug_points(points):
    """
    Extract some values from the set of points
    """
    df = track_to_dataframe(points)

    # Calculate a combined metric for "erroneous" data behavior.
    # The absolute values of turn_angle and velocity_delta are good indicators.
    # We'll use a standardized value to make sure they contribute equally.
    df['combined_metric'] = (
        np.abs(df['turn_angle'] / df['turn_angle'].std()) +
        np.abs(df['velocity_delta'] / df['velocity_delta'].std())
    )

    # Use a rolling window to calculate the variance of the combined metric.
    df['rolling_variance'] = df['combined_metric'].rolling(window=10).var()

    df['turn_speed'] = (df['turn_angle'] * (df['velocity_before']+df['velocity_after']))

    debug(f" ** debug_points: turn_speed:- max: {df['turn_speed'].max()}, avg: {df['turn_speed'].sum()/len(df)} ")
    debug(f" **           velocity_after:- max: {df['velocity_after'].max()}, avg: {df['velocity_after'].sum()/len(df)}")
    #debug(f" **          rolling_variance: max: {df['rolling_variance'].max}, avg: {df['rolling_variance'].sum()/len(df)}")
    
    df.to_csv("segDebug.csv")
    

# --- Main Smoothing Function ---

def smooth_gpx_track(input_stream, output_stream):
    """
    Reads GPX data from an input stream, filters and smoothes it,
    then writes the cleaned track to an output stream.
    """
    try:
        gpx = gpxpy.parse(input_stream)
    except Exception as e:
        debug(f"Error parsing GPX data: {e}")
        return

    # A new GPX object to store the cleaned data
    new_gpx = gpxpy.gpx.GPX()
    new_track = gpxpy.gpx.GPXTrack()
    new_segment = gpxpy.gpx.GPXTrackSegment()
    new_track.segments.append(new_segment)
    new_gpx.tracks.append(new_track)

    if not gpx.tracks or not gpx.tracks[0].segments or not gpx.tracks[0].segments[0].points:
        debug("Input GPX data contains no track points.")
        return

    points = gpx.tracks[0].segments[0].points
    debug(f"points[0]:-\n{points[0]}")
    total_points = len(points)

    # Remove track_point extensions as these (currently) make the GPX file unreadable.
    # They seem to add no value so remove them early to avoid data bloat.
    for point in points:
        point.extensions = None

    # Remove stationary points
    points = remove_stationary_points(points, min_distance=0.2)

    # Remove high velocity jumps
    points = remove_fast_moves(points, threshold=)
 
    """
    At this point, new_segment.points[] has all moving points 
    including the points that have excessive GPS jitter.
    """
    # remove_variance(new_segment.points, VARIANCE_THRESHOLD, VARIANCE_WINDOW_SIZE)

    """
    Try removing points with high angle and velocity signatures
    """
    #points = remove_fast_turns(points, threshold=80)
    #points = remove_fast_turns(points, threshold=80)

    # Lets take a look at a hopefully coherent section:
    debug_points(points[1:220])

    new_segment.points = points
    
    # Apply the moving average filter to the points that passed the initial filter
    # This will smooth the curves
    # debug(f"\nApplying moving average filter with a window size of {WINDOW_SIZE}...")
    # apply_moving_average(new_segment.points, WINDOW_SIZE)

    # Write the cleaned GPX data to the output stream
    try:
        output_stream.write(new_gpx.to_xml())
        debug(f"\nSuccessfully smoothed GPX track. Filtered points: {len(new_segment.points)} of {total_points}")
    except Exception as e:
        debug(f"Error writing to output stream: {e}")

if __name__ == "__main__":
    # --- Command-line Argument Handling ---
    parser = argparse.ArgumentParser(description="Smooths a GPX track by filtering out spurious points.")
    parser.add_argument('input_file', nargs='?', type=argparse.FileType('r', encoding='utf-8'),
                        default=sys.stdin, help="Path to the input GPX file. If not specified, reads from stdin.")
    parser.add_argument('output_file', nargs='?', type=argparse.FileType('w', encoding='utf-8'),
                        default=sys.stdout, help="Path to the output GPX file. If not specified, writes to stdout.")

    args = parser.parse_args()
    
    # Run the smoothing process using the provided file objects
    smooth_gpx_track(args.input_file, args.output_file)
    
    # Close the files if they were opened by argparse
    # This is a good practice, though argparse handles it for the most part
    if args.input_file is not sys.stdin:
        args.input_file.close()
    if args.output_file is not sys.stdout:
        args.output_file.close()
