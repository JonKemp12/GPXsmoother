#!/usr/bin/env python3
"""
GPX Track Filter - Filter anomalous GPS points from GPX track files
"""

import gpxpy
import gpxpy.gpx
import argparse
import sys
import numpy as np
from datetime import datetime

class KalmanFilter:
    """Simple 2D Kalman filter for GPS coordinates."""
    def __init__(self, process_variance=1e-5, measurement_variance=1e-3):
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.reset()
    
    def reset(self):
        self.x = None  # State [lat, lon]
        self.P = None  # Covariance matrix
    
    def update(self, lat, lon):
        """Update Kalman filter with new measurement."""
        measurement = np.array([lat, lon])
        
        if self.x is None:
            # Initialize
            self.x = measurement
            self.P = np.eye(2) * self.measurement_variance
            return lat, lon
        
        # Prediction step
        # x_pred = x (assuming constant position model)
        P_pred = self.P + np.eye(2) * self.process_variance
        
        # Update step
        K = P_pred @ np.linalg.inv(P_pred + np.eye(2) * self.measurement_variance)
        self.x = self.x + K @ (measurement - self.x)
        self.P = (np.eye(2) - K) @ P_pred
        
        return self.x[0], self.x[1]


class GPXFilter:
    def __init__(self, max_speed_mps=20, max_acceleration=10, distance_threshold=100,
                 use_median=False, median_window=5, use_kalman=False,
                 kalman_process_var=1e-5, kalman_measurement_var=1e-3):
        """
        Initialize the GPX filter with thresholds.
        
        Args:
            max_speed_mps: Maximum realistic speed in meters per second
            max_acceleration: Maximum acceleration in m/s²
            distance_threshold: Maximum distance jump in meters
            use_median: Apply median filtering to smooth track
            median_window: Window size for median filter (must be odd)
            use_kalman: Apply Kalman filtering to smooth track
            kalman_process_var: Process noise variance for Kalman filter
            kalman_measurement_var: Measurement noise variance for Kalman filter
        """
        self.max_speed = max_speed_mps
        self.max_acceleration = max_acceleration
        self.distance_threshold = distance_threshold
        self.use_median = use_median
        self.median_window = median_window if median_window % 2 == 1 else median_window + 1
        self.use_kalman = use_kalman
        self.kalman_filter = KalmanFilter(kalman_process_var, kalman_measurement_var)
    
    def parse_gpx(self, filepath):
        """Parse GPX file and extract track points."""
        with open(filepath, 'r') as gpx_file:
            gpx = gpxpy.parse(gpx_file)
        
        points = []
        for track in gpx.tracks:
            for segment in track.segments:
                for point in segment.points:
                    points.append({
                        'lat': point.latitude,
                        'lon': point.longitude,
                        'time': point.time,
                        'elevation': point.elevation,
                        'point': point
                    })
        
        return gpx, points
    
    def calculate_distance(self, lat1, lon1, lat2, lon2):
        """Calculate distance using gpxpy's built-in distance calculation."""
        return gpxpy.geo.distance(lat1, lon1, None, lat2, lon2, None)
    
    def apply_median_filter(self, points):
        """Apply median filter to smooth GPS coordinates."""
        if len(points) < self.median_window:
            return points
        
        lats = np.array([p['lat'] for p in points])
        lons = np.array([p['lon'] for p in points])
        
        # Apply median filter
        filtered_lats = np.copy(lats)
        filtered_lons = np.copy(lons)
        
        half_window = self.median_window // 2
        
        for i in range(half_window, len(points) - half_window):
            window_lats = lats[i - half_window:i + half_window + 1]
            window_lons = lons[i - half_window:i + half_window + 1]
            filtered_lats[i] = np.median(window_lats)
            filtered_lons[i] = np.median(window_lons)
        
        # Update points with filtered coordinates
        filtered_points = []
        for i, point in enumerate(points):
            new_point = point.copy()
            new_point['lat'] = filtered_lats[i]
            new_point['lon'] = filtered_lons[i]
            filtered_points.append(new_point)
        
        return filtered_points
    
    def apply_kalman_filter(self, points):
        """Apply Kalman filter to smooth GPS coordinates."""
        self.kalman_filter.reset()
        filtered_points = []
        
        for point in points:
            filtered_lat, filtered_lon = self.kalman_filter.update(point['lat'], point['lon'])
            
            new_point = point.copy()
            new_point['lat'] = filtered_lat
            new_point['lon'] = filtered_lon
            filtered_points.append(new_point)
        
        return filtered_points
    
    def filter_points(self, points):
        """Filter out anomalous GPS points based on speed and distance."""
        if len(points) < 2:
            return points
        
        filtered = [points[0]]  # Always keep the first point
        prev_speed = 0
        
        for i in range(1, len(points)):
            curr = points[i]
            prev = filtered[-1]
            
            # Calculate distance
            distance = self.calculate_distance(
                prev['lat'], prev['lon'],
                curr['lat'], curr['lon']
            )
            
            # Calculate time difference
            time_diff = None
            if prev['time'] and curr['time']:
                try:
                    time_diff = (curr['time'] - prev['time']).total_seconds()
                except:
                    pass
            
            # Check if point should be kept
            keep_point = True
            
            # Filter by distance threshold
            # TODO not sure about this - may consider removing stationary duplicates though.
            if distance > self.distance_threshold:
                keep_point = False
            
            # Filter by speed (if time data available)
            if time_diff and time_diff > 0:
                speed = distance / time_diff
                
                if speed > self.max_speed:
                    keep_point = False
                
                # Check acceleration
                # TODO Possibly only very rapid acceleration should be filtered
                #      Rapid deceleration may be possible
                if prev_speed > 0:
                    acceleration = abs(speed - prev_speed) / time_diff
                    if acceleration > self.max_acceleration:
                        keep_point = False
                
                if keep_point:
                    prev_speed = speed
            
            if keep_point:
                filtered.append(curr)
        
        return filtered
    
    def calculate_total_distance(self, points):
        """Calculate total distance of the track."""
        total = 0
        for i in range(1, len(points)):
            total += self.calculate_distance(
                points[i-1]['lat'], points[i-1]['lon'],
                points[i]['lat'], points[i]['lon']
            )
        return total
    
    def save_filtered_gpx(self, gpx, filtered_points, output_path):
        """Save the filtered track points to a new GPX file."""
        # Create a new GPX object
        new_gpx = gpxpy.gpx.GPX()
        
        # Copy metadata from original
        new_gpx.name = gpx.name
        new_gpx.description = gpx.description
        new_gpx.author_name = gpx.author_name
        new_gpx.author_email = gpx.author_email
        
        # Create new track
        gpx_track = gpxpy.gpx.GPXTrack()
        new_gpx.tracks.append(gpx_track)
        
        # Create new segment
        gpx_segment = gpxpy.gpx.GPXTrackSegment()
        gpx_track.segments.append(gpx_segment)
        
        # Add filtered points
        for point in filtered_points:
            gpx_point = gpxpy.gpx.GPXTrackPoint(
                latitude=point['lat'],
                longitude=point['lon'],
                elevation=point['elevation'],
                time=point['time']
            )
            gpx_segment.points.append(gpx_point)
        
        # Write to file
        with open(output_path, 'w') as f:
            f.write(new_gpx.to_xml())
    
    def process_gpx_file(self, input_path, output_path, verbose=True):
        """Main method to process and filter a GPX file."""
        if verbose:
            print(f"Reading GPX file: {input_path}")
        
        gpx, points = self.parse_gpx(input_path)
        
        if verbose:
            print(f"Total points: {len(points)}")
        
        original_distance = self.calculate_total_distance(points)
        if verbose:
            print(f"Original distance: {original_distance/1000:.2f} km")
        
        # Apply filtering steps
        if verbose:
            print("\nApplying filters:")
        
        # Step 1: Remove anomalous points
        if verbose:
            print("  - Removing anomalous points (speed/distance based)...")
        filtered_points = self.filter_points(points)
        removed_count = len(points) - len(filtered_points)
        
        # Step 2: Apply Kalman filter if enabled
        if self.use_kalman:
            if verbose:
                print("  - Applying Kalman filter...")
            filtered_points = self.apply_kalman_filter(filtered_points)
        
        # Step 3: Apply median filter if enabled
        if self.use_median:
            if verbose:
                print(f"  - Applying median filter (window size: {self.median_window})...")
            filtered_points = self.apply_median_filter(filtered_points)
        
        if verbose:
            print(f"\nFiltered points: {len(filtered_points)}")
            print(f"Removed points: {removed_count}")
        
        filtered_distance = self.calculate_total_distance(filtered_points)
        if verbose:
            print(f"Filtered distance: {filtered_distance/1000:.2f} km")
            print(f"Distance difference: {abs(original_distance - filtered_distance)/1000:.2f} km")
        
        self.save_filtered_gpx(gpx, filtered_points, output_path)
        if verbose:
            print(f"\nSaved filtered GPX to: {output_path}")
        
        return {
            'original_points': len(points),
            'filtered_points': len(filtered_points),
            'removed_points': removed_count,
            'original_distance_km': original_distance / 1000,
            'filtered_distance_km': filtered_distance / 1000
        }


def main():
    parser = argparse.ArgumentParser(
        description='Filter anomalous GPS points from GPX track files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic filtering for cycling
  %(prog)s input.gpx output.gpx --max-speed 15

  # Walking with median filter
  %(prog)s input.gpx output.gpx --max-speed 3 --median --median-window 5

  # Advanced filtering with Kalman filter
  %(prog)s input.gpx output.gpx --kalman --max-speed 15 --distance-threshold 50

  # Combine all filters for best results
  %(prog)s input.gpx output.gpx --median --kalman --max-speed 10
        """
    )
    
    parser.add_argument('input', help='Input GPX file path')
    parser.add_argument('output', help='Output GPX file path')
    
    parser.add_argument('--max-speed', type=float, default=20,
                        help='Maximum speed in m/s (default: 20 m/s = 72 km/h). '
                             'Use 3 for walking, 6 for running, 15 for cycling')
    parser.add_argument('--max-acceleration', type=float, default=10,
                        help='Maximum acceleration in m/s² (default: 10)')
    parser.add_argument('--distance-threshold', type=float, default=100,
                        help='Maximum distance jump in meters (default: 100)')
    
    parser.add_argument('--median', action='store_true',
                        help='Apply median filtering to smooth track')
    parser.add_argument('--median-window', type=int, default=5,
                        help='Window size for median filter (default: 5, must be odd)')
    
    parser.add_argument('--kalman', action='store_true',
                        help='Apply Kalman filtering to smooth track')
    parser.add_argument('--kalman-process-var', type=float, default=1e-5,
                        help='Kalman filter process noise variance (default: 1e-5)')
    parser.add_argument('--kalman-measurement-var', type=float, default=1e-3,
                        help='Kalman filter measurement noise variance (default: 1e-3)')
    
    parser.add_argument('-q', '--quiet', action='store_true',
                        help='Suppress output messages')
    parser.add_argument('--version', action='version', version='%(prog)s 1.0')
    
    args = parser.parse_args()
    
    try:
        gpx_filter = GPXFilter(
            max_speed_mps=args.max_speed,
            max_acceleration=args.max_acceleration,
            distance_threshold=args.distance_threshold,
            use_median=args.median,
            median_window=args.median_window,
            use_kalman=args.kalman,
            kalman_process_var=args.kalman_process_var,
            kalman_measurement_var=args.kalman_measurement_var
        )
        
        results = gpx_filter.process_gpx_file(
            args.input,
            args.output,
            verbose=not args.quiet
        )
        
        if not args.quiet:
            print("\n=== Summary ===")
            print(f"Filtering removed {results['removed_points']} anomalous points")
            improvement = results['original_distance_km'] - results['filtered_distance_km']
            print(f"Distance changed by {improvement:.2f} km")
        
        return 0
        
    except FileNotFoundError:
        print(f"Error: Input file '{args.input}' not found", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
