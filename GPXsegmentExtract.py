import gpxpy
import sys
import argparse
import math

def haversine_distance(point1, point2):
    """
    Calculates the great-circle distance between two points on the Earth using the haversine formula.
    Returns distance in meters.
    """
    R = 6371000  # Earth radius in meters
    lat1 = math.radians(point1.latitude)
    lon1 = math.radians(point1.longitude)
    lat2 = math.radians(point2.latitude)
    lon2 = math.radians(point2.longitude)
    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def velocity_between(point1, point2):
    """
    Calculates the velocity (m/s) between two GPX points based on their distance and time difference.
    """
    if not hasattr(point1, 'time') or not hasattr(point2, 'time') or point1.time is None or point2.time is None:
        return 0.0
    time_diff = (point2.time - point1.time).total_seconds()
    if time_diff <= 0:
        return 0.0
    distance = haversine_distance(point1, point2)
    return distance / time_diff

def calculate_bearing(point1, point2):
    """
    Calculates the bearing in degrees from point1 to point2.
    """
    lat1 = math.radians(point1.latitude)
    lat2 = math.radians(point2.latitude)
    dlon = math.radians(point2.longitude - point1.longitude)

    x = math.sin(dlon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    initial_bearing = math.atan2(x, y)
    bearing = (math.degrees(initial_bearing) + 360) % 360
    return bearing

def debug_output(debug_file, point_num, current_point, prev_point, next_point):
    """
    Writes debug information about the current, previous, and next points to the debug_file.
    """
    velocity_before = velocity_between(prev_point, current_point)
    velocity_after = velocity_between(current_point, next_point)
    velocity_delta = velocity_after - velocity_before

    bearing_to_current = calculate_bearing(prev_point, current_point)
    bearing_from_current = calculate_bearing(current_point, next_point)
    
    angle_diff = abs(bearing_to_current - bearing_from_current)
    turn_angle = min(angle_diff, 360 - angle_diff)
       
    if debug_file is not None:
        debug_file.write(
            f"{point_num},{current_point.latitude},{current_point.longitude},{current_point.elevation},"
            f"{velocity_before},{velocity_after},{velocity_delta},"
            f"{turn_angle}\n"
        )

def extract_gpx_segment(input_stream, output_stream, start_index, end_index, debug_file):
    """
    Reads a GPX file and extracts a segment of track points
    based on the given start and end indices, then saves it to
    a new GPX file.
    """
    try:
        gpx = gpxpy.parse(input_stream)
    except Exception as e:
        print(f"Error parsing the input GPX file: {e}", file=sys.stderr)
        return

    # Check if there are tracks and points in the file
    if not gpx.tracks or not gpx.tracks[0].segments or not gpx.tracks[0].segments[0].points:
        print("Input GPX file contains no track points.", file=sys.stderr)
        return

    # Get the points from the first track segment
    points = gpx.tracks[0].segments[0].points
    total_points = len(points)
    
    # Handle optional arguments by setting default values
    if start_index is None:
        start_index = 0
    if end_index is None:
        end_index = total_points - 1

    # Validate the start and end indices
    if not (0 <= start_index < total_points and 0 <= end_index < total_points and start_index <= end_index):
        print(f"Error: Invalid start or end index. Please provide indices between 0 and {total_points - 1}, with start <= end.", file=sys.stderr)
        return
    
    # Slice the list of points to get the desired segment
    segment_points = points[start_index:end_index + 1]

    # Create a new GPX object to store the segment
    new_gpx = gpxpy.gpx.GPX()
    new_track = gpxpy.gpx.GPXTrack()
    new_segment = gpxpy.gpx.GPXTrackSegment()
    new_gpx.tracks.append(new_track)
    new_track.segments.append(new_segment)
    
    # Add the segmented points to the new GPX object
    new_segment.points = segment_points

    # Iterate through the points to delete unwanted extensions
    if debug_file is not None:
        debug_file.write(
            f"point_num,latitude,longitude,elevation,"
            f"velocity_before,velocity_after,velocity_delta,"
            f"turn_angle\n"
        )
    point_num = 0
    num_points = len(new_segment.points)-1
    for current_point in new_segment.points:
        current_point.extensions = None
        if point_num > 0:
            prev_point = new_segment.points[point_num-1]
        else:
            prev_point = current_point
        # Get next point or use current_point if at end
        if point_num < num_points:
            next_point = new_segment.points[point_num+1]
        else:
            next_point = current_point

        if debug_file is not None:
            debug_output(debug_file, point_num, current_point, prev_point, next_point)

        point_num +=1

    # Write the new GPX data to the output file
    try:
        output_stream.write(new_gpx.to_xml())
        print(f"Successfully extracted {len(segment_points)} points from index {start_index} to {end_index}. Saved to '{output_stream.name}'.", file=sys.stderr)
    except Exception as e:
        print(f"Error writing to the output file: {e}", file=sys.stderr)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extracts a segment from a GPX file based on point indices."
    )
    parser.add_argument(
        'input_file', nargs='?', type=argparse.FileType('r', encoding='utf-8'),
        default=sys.stdin, help="Path to the input GPX file. If not specified, reads from stdin."
    )
    parser.add_argument(
        'output_file', nargs='?', type=argparse.FileType('w', encoding='utf-8'),
        default=sys.stdout, help="Path to the output GPX file. If not specified, writes to stdout."
    )
    parser.add_argument(
        "start_index",
        nargs='?',
        type=int,
        default=None,
        help="The starting index (0-based) of the segment to extract. If not specified, 0."
    )
    parser.add_argument(
        "end_index",
        nargs='?',
        type=int,
        default=None,
        help="The ending index (0-based) of the segment to extract. If not specified, -1 (end)."
    )
    # Add debug output
    parser.add_argument(
        '--debug_file', '-d',
        nargs='?',
        type=argparse.FileType('w', encoding='utf-8'),
        default=None,
        help="Add debug file to output CSV data about each point in the output."
    )

    args = parser.parse_args()

    extract_gpx_segment(args.input_file, args.output_file, args.start_index, args.end_index, args.debug_file)
