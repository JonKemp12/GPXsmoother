import sys
from pathlib import Path
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QListWidget, QLabel,
                             QFileDialog, QMessageBox, QSplitter, QColorDialog,
                             QGroupBox, QSpinBox, QDoubleSpinBox, QCheckBox)
from PyQt5.QtWebEngineWidgets import QWebEngineView
from PyQt5.QtCore import Qt, QUrl
import folium
import gpxpy
import tempfile
from datetime import timedelta
import numpy as np

class GPXViewerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.tracks = []  # List of (gpx_data, color, filename, original_gpx) tuples
        self.colors = ['red', 'blue', 'green', 'purple', 'orange', 'darkred', 
                       'darkblue', 'darkgreen', 'cadetblue', 'pink']
        self.color_index = 0
        self.temp_file = None
        self.current_map_center = None  # Store map center
        self.current_map_zoom = None    # Store map zoom
        
        self.init_ui()
        self.show_default_map()
        
    def init_ui(self):
        self.setWindowTitle("GPX Track Viewer")
        self.setGeometry(100, 100, 1400, 800)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        # Create splitter for resizable panels
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)
        
        # Left panel for controls
        left_panel = self.create_left_panel()
        
        # Middle panel for map
        self.map_view = QWebEngineView()
        
        # Right panel for track details
        right_panel = self.create_right_panel()
        
        # Add panels to splitter
        splitter.addWidget(left_panel)
        splitter.addWidget(self.map_view)
        splitter.addWidget(right_panel)
        
        # Set initial sizes (left 280px, map 800px, right 320px)
        splitter.setSizes([280, 800, 320])
    
    def create_left_panel(self):
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        # Title
        title = QLabel("GPX Track Viewer")
        title.setStyleSheet("font-size: 18px; font-weight: bold;")
        left_layout.addWidget(title)
        
        # Buttons
        btn_layout = QVBoxLayout()
        
        self.load_btn = QPushButton("Load GPX Files")
        self.load_btn.clicked.connect(self.load_gpx)
        btn_layout.addWidget(self.load_btn)
        
        self.show_btn = QPushButton("Update Map")
        self.show_btn.clicked.connect(self.show_map)
        btn_layout.addWidget(self.show_btn)
        
        self.remove_btn = QPushButton("Remove Selected")
        self.remove_btn.clicked.connect(self.remove_track)
        btn_layout.addWidget(self.remove_btn)
        
        self.color_btn = QPushButton("Change Color")
        self.color_btn.clicked.connect(self.change_color)
        btn_layout.addWidget(self.color_btn)
        
        self.clear_btn = QPushButton("Clear All")
        self.clear_btn.clicked.connect(self.clear_all)
        btn_layout.addWidget(self.clear_btn)
        
        left_layout.addLayout(btn_layout)
        
        # Track list
        list_label = QLabel("Loaded Tracks:")
        list_label.setStyleSheet("font-weight: bold; margin-top: 10px;")
        left_layout.addWidget(list_label)
        
        self.track_listbox = QListWidget()
        self.track_listbox.currentRowChanged.connect(self.on_track_selected)
        left_layout.addWidget(self.track_listbox)
        
        # Info label
        self.info_label = QLabel("No tracks loaded")
        self.info_label.setStyleSheet("color: gray; margin-top: 10px;")
        left_layout.addWidget(self.info_label)
        
        left_layout.addStretch()
        
        return left_panel
    
    def create_right_panel(self):
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        # Track Details Section
        details_group = QGroupBox("Track Details")
        details_layout = QVBoxLayout()
        
        self.detail_filename = QLabel("No track selected")
        self.detail_filename.setWordWrap(True)
        self.detail_filename.setStyleSheet("font-weight: bold;")
        details_layout.addWidget(self.detail_filename)
        
        self.detail_start_time = QLabel("Start Time: -")
        details_layout.addWidget(self.detail_start_time)
        
        self.detail_duration = QLabel("Duration: -")
        details_layout.addWidget(self.detail_duration)
        
        self.detail_distance = QLabel("Distance: -")
        details_layout.addWidget(self.detail_distance)
        
        self.detail_max_speed = QLabel("Max Speed: -")
        details_layout.addWidget(self.detail_max_speed)
        
        self.detail_avg_speed = QLabel("Avg Speed: -")
        details_layout.addWidget(self.detail_avg_speed)
        
        self.detail_elevation_gain = QLabel("Elevation Gain: -")
        details_layout.addWidget(self.detail_elevation_gain)
        
        self.detail_elevation_loss = QLabel("Elevation Loss: -")
        details_layout.addWidget(self.detail_elevation_loss)
        
        self.detail_points = QLabel("Points: -")
        details_layout.addWidget(self.detail_points)
        
        details_layout.addStretch()
        details_group.setLayout(details_layout)
        right_layout.addWidget(details_group)
        
        # Filters Section
        filters_group = QGroupBox("Filters")
        filters_layout = QVBoxLayout()
        
        # Douglas-Peucker simplification
        self.dp_enabled = QCheckBox("Douglas-Peucker Simplification")
        filters_layout.addWidget(self.dp_enabled)
        
        dp_layout = QHBoxLayout()
        dp_layout.addWidget(QLabel("Epsilon:"))
        self.dp_epsilon = QDoubleSpinBox()
        self.dp_epsilon.setRange(0.00001, 0.01)
        self.dp_epsilon.setValue(0.0001)
        self.dp_epsilon.setDecimals(5)
        self.dp_epsilon.setSingleStep(0.0001)
        dp_layout.addWidget(self.dp_epsilon)
        filters_layout.addLayout(dp_layout)
        
        # Moving average smoothing
        self.smooth_enabled = QCheckBox("Moving Average Smoothing")
        filters_layout.addWidget(self.smooth_enabled)
        
        smooth_layout = QHBoxLayout()
        smooth_layout.addWidget(QLabel("Window:"))
        self.smooth_window = QSpinBox()
        self.smooth_window.setRange(3, 21)
        self.smooth_window.setValue(5)
        self.smooth_window.setSingleStep(2)
        smooth_layout.addWidget(self.smooth_window)
        filters_layout.addLayout(smooth_layout)
        
        # Speed filter
        self.speed_filter_enabled = QCheckBox("Speed Filter")
        filters_layout.addWidget(self.speed_filter_enabled)
        
        speed_layout = QHBoxLayout()
        speed_layout.addWidget(QLabel("Max (m/s):"))
        self.speed_threshold = QDoubleSpinBox()
        self.speed_threshold.setRange(0.1, 100.0)
        self.speed_threshold.setValue(50.0)
        self.speed_threshold.setSingleStep(1.0)
        speed_layout.addWidget(self.speed_threshold)
        filters_layout.addLayout(speed_layout)
        
        # Kalman filter
        self.kalman_enabled = QCheckBox("Kalman Filter")
        filters_layout.addWidget(self.kalman_enabled)
        
        kalman_process_layout = QHBoxLayout()
        kalman_process_layout.addWidget(QLabel("Process Noise:"))
        self.kalman_process_noise = QDoubleSpinBox()
        self.kalman_process_noise.setRange(0.001, 10.0)
        self.kalman_process_noise.setValue(0.5)
        self.kalman_process_noise.setDecimals(3)
        self.kalman_process_noise.setSingleStep(0.1)
        kalman_process_layout.addWidget(self.kalman_process_noise)
        filters_layout.addLayout(kalman_process_layout)
        
        kalman_measure_layout = QHBoxLayout()
        kalman_measure_layout.addWidget(QLabel("Meas. Noise:"))
        self.kalman_measurement_noise = QDoubleSpinBox()
        self.kalman_measurement_noise.setRange(0.1, 50.0)
        self.kalman_measurement_noise.setValue(5.0)
        self.kalman_measurement_noise.setDecimals(1)
        self.kalman_measurement_noise.setSingleStep(1.0)
        kalman_measure_layout.addWidget(self.kalman_measurement_noise)
        filters_layout.addLayout(kalman_measure_layout)
        
        # Stationary point filter
        self.stationary_enabled = QCheckBox("Remove Stationary Points")
        filters_layout.addWidget(self.stationary_enabled)
        
        stationary_dist_layout = QHBoxLayout()
        stationary_dist_layout.addWidget(QLabel("Min Distance (m):"))
        self.stationary_distance = QDoubleSpinBox()
        self.stationary_distance.setRange(0.5, 50.0)
        self.stationary_distance.setValue(2.0)
        self.stationary_distance.setDecimals(1)
        self.stationary_distance.setSingleStep(0.5)
        stationary_dist_layout.addWidget(self.stationary_distance)
        filters_layout.addLayout(stationary_dist_layout)
        
        stationary_speed_layout = QHBoxLayout()
        stationary_speed_layout.addWidget(QLabel("Min Speed (m/s):"))
        self.stationary_speed = QDoubleSpinBox()
        self.stationary_speed.setRange(0.1, 5.0)
        self.stationary_speed.setValue(0.5)
        self.stationary_speed.setDecimals(1)
        self.stationary_speed.setSingleStep(0.1)
        stationary_speed_layout.addWidget(self.stationary_speed)
        filters_layout.addLayout(stationary_speed_layout)
        
        # Apply filters button
        self.apply_filters_btn = QPushButton("Apply Filters to Selected")
        self.apply_filters_btn.clicked.connect(self.apply_filters)
        filters_layout.addWidget(self.apply_filters_btn)
        
        self.reset_filters_btn = QPushButton("Reset Filters on Selected")
        self.reset_filters_btn.clicked.connect(self.reset_filters)
        filters_layout.addWidget(self.reset_filters_btn)
        
        filters_layout.addStretch()
        filters_group.setLayout(filters_layout)
        right_layout.addWidget(filters_group)
        
        right_layout.addStretch()
        
        return right_panel
    
    def show_default_map(self):
        """Show a default map centered on a reasonable location"""
        m = folium.Map(location=[51.5074, -0.1278], zoom_start=6)
        self.display_map(m)
    
    def display_map(self, folium_map):
        """Display a folium map in the web view"""
        # Clean up old temp file
        if self.temp_file:
            try:
                import os
                os.unlink(self.temp_file)
            except:
                pass
        
        # Save map to temp file
        with tempfile.NamedTemporaryFile(mode='w', delete=False, 
                                        suffix='.html') as f:
            folium_map.save(f.name)
            
            # Add JavaScript to capture map state changes
            with open(f.name, 'r') as html_file:
                html_content = html_file.read()
            
            # Inject JavaScript after map is created but before </body>
            js_injection = """
            <script>
                // Wait for map to be fully loaded
                document.addEventListener('DOMContentLoaded', function() {
                    // Give folium time to initialize
                    setTimeout(function() {
                        // Find the map object (folium creates it with a specific pattern)
                        var mapDivs = document.querySelectorAll('[id^="map"]');
                        if (mapDivs.length > 0) {
                            var mapId = mapDivs[0].id;
                            var mapObj = window[mapId];
                            
                            if (mapObj) {
                                // Restore saved view if available
                                var savedCenter = localStorage.getItem('mapCenter');
                                var savedZoom = localStorage.getItem('mapZoom');
                                if (savedCenter && savedZoom) {
                                    mapObj.setView(JSON.parse(savedCenter), parseInt(savedZoom));
                                }
                                
                                // Save view on any movement
                                mapObj.on('moveend', function() {
                                    var center = mapObj.getCenter();
                                    var zoom = mapObj.getZoom();
                                    localStorage.setItem('mapCenter', JSON.stringify([center.lat, center.lng]));
                                    localStorage.setItem('mapZoom', zoom);
                                });
                            }
                        }
                    }, 100);
                });
            </script>
            """
            
            # Find </body> tag and inject before it
            insert_pos = html_content.rfind('</body>')
            if insert_pos != -1:
                html_content = html_content[:insert_pos] + js_injection + html_content[insert_pos:]
            
            # Write modified HTML
            with open(f.name, 'w') as html_file:
                html_file.write(html_content)
            
            self.temp_file = f.name
        
        # Load in web view
        self.map_view.setUrl(QUrl.fromLocalFile(self.temp_file))
    
    def load_gpx(self):
        filepaths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select GPX files",
            "",
            "GPX files (*.gpx);;All files (*.*)"
        )
        
        if not filepaths:
            return
            
        for filepath in filepaths:
            try:
                with open(filepath, 'r') as f:
                    gpx = gpxpy.parse(f)
                
                # Get next color
                color = self.colors[self.color_index % len(self.colors)]
                self.color_index += 1
                
                filename = Path(filepath).name
                # Store both current and original GPX
                self.tracks.append((gpx, color, filename, gpx.clone()))
                self.track_listbox.addItem(f"{filename} ({color})")
                
            except Exception as e:
                QMessageBox.critical(self, "Error", 
                                   f"Failed to load {filepath}:\n{str(e)}")
        
        self.update_info()
        
        # Automatically update map if tracks were loaded
        if filepaths:
            self.show_map()
    
    def on_track_selected(self, index):
        """Update track details when a track is selected"""
        if index < 0 or index >= len(self.tracks):
            self.clear_track_details()
            return
        
        gpx, color, filename, _ = self.tracks[index]
        self.update_track_details(gpx, filename)
    
    def update_track_details(self, gpx, filename):
        """Calculate and display track statistics"""
        self.detail_filename.setText(filename)
        
        # Get all points from all tracks and segments
        all_points = []
        for track in gpx.tracks:
            for segment in track.segments:
                all_points.extend(segment.points)
        
        if not all_points:
            self.clear_track_details()
            return
        
        # Start time
        start_time = all_points[0].time
        if start_time:
            self.detail_start_time.setText(f"Start Time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        else:
            self.detail_start_time.setText("Start Time: No timestamp")
        
        # Duration
        if start_time and all_points[-1].time:
            duration = all_points[-1].time - start_time
            hours, remainder = divmod(duration.total_seconds(), 3600)
            minutes, seconds = divmod(remainder, 60)
            self.detail_duration.setText(f"Duration: {int(hours)}h {int(minutes)}m {int(seconds)}s")
        else:
            self.detail_duration.setText("Duration: No timestamps")
        
        # Distance
        total_distance = 0
        for track in gpx.tracks:
            total_distance += track.length_3d() if track.length_3d() else track.length_2d()
        self.detail_distance.setText(f"Distance: {total_distance/1000:.2f} km")
        
        # Speed calculations
        speeds = []
        for i in range(len(all_points) - 1):
            p1, p2 = all_points[i], all_points[i+1]
            if p1.time and p2.time:
                distance = p1.distance_3d(p2) if p1.elevation and p2.elevation else p1.distance_2d(p2)
                time_diff = (p2.time - p1.time).total_seconds()
                if time_diff > 0:
                    speed = distance / time_diff
                    speeds.append(speed)
        
        if speeds:
            max_speed = max(speeds)
            avg_speed = sum(speeds) / len(speeds)
            self.detail_max_speed.setText(f"Max Speed: {max_speed*3.6:.1f} km/h ({max_speed:.1f} m/s)")
            self.detail_avg_speed.setText(f"Avg Speed: {avg_speed*3.6:.1f} km/h ({avg_speed:.1f} m/s)")
        else:
            self.detail_max_speed.setText("Max Speed: No speed data")
            self.detail_avg_speed.setText("Avg Speed: No speed data")
        
        # Elevation
        uphill, downhill = gpx.get_uphill_downhill()
        self.detail_elevation_gain.setText(f"Elevation Gain: {uphill:.1f} m")
        self.detail_elevation_loss.setText(f"Elevation Loss: {downhill:.1f} m")
        
        # Point count
        self.detail_points.setText(f"Points: {len(all_points)}")
    
    def clear_track_details(self):
        """Clear all track detail labels"""
        self.detail_filename.setText("No track selected")
        self.detail_start_time.setText("Start Time: -")
        self.detail_duration.setText("Duration: -")
        self.detail_distance.setText("Distance: -")
        self.detail_max_speed.setText("Max Speed: -")
        self.detail_avg_speed.setText("Avg Speed: -")
        self.detail_elevation_gain.setText("Elevation Gain: -")
        self.detail_elevation_loss.setText("Elevation Loss: -")
        self.detail_points.setText("Points: -")
    
    def apply_filters(self):
        """Apply filters to the selected track"""
        current_row = self.track_listbox.currentRow()
        if current_row < 0:
            QMessageBox.information(self, "Info", 
                                  "Please select a track to filter")
            return
        
        gpx, color, filename, original_gpx = self.tracks[current_row]
        
        # Start with the original GPX data
        filtered_gpx = original_gpx.clone()
        
        # Apply Douglas-Peucker simplification
        if self.dp_enabled.isChecked():
            epsilon = self.dp_epsilon.value()
            filtered_gpx.simplify(epsilon)
        
        # Apply moving average smoothing
        if self.smooth_enabled.isChecked():
            window = self.smooth_window.value()
            filtered_gpx.smooth(vertical=True, horizontal=True, remove_extremes=False)
        
        # Apply speed filter
        if self.speed_filter_enabled.isChecked():
            max_speed = self.speed_threshold.value()
            self.filter_by_speed(filtered_gpx, max_speed)
        
        # Apply Kalman filter
        if self.kalman_enabled.isChecked():
            process_noise = self.kalman_process_noise.value()
            measurement_noise = self.kalman_measurement_noise.value()
            self.apply_kalman_filter(filtered_gpx, process_noise, measurement_noise)
        
        # Apply stationary point filter
        if self.stationary_enabled.isChecked():
            min_distance = self.stationary_distance.value()
            min_speed = self.stationary_speed.value()
            self.filter_stationary_points(filtered_gpx, min_distance, min_speed)
        
        # Update the track
        self.tracks[current_row] = (filtered_gpx, color, filename, original_gpx)
        self.update_track_details(filtered_gpx, filename)
        self.show_map(preserve_view=True)  # Preserve current view
        
        QMessageBox.information(self, "Filters Applied", 
                              "Filters have been applied to the selected track")
    
    def filter_by_speed(self, gpx, max_speed):
        """Remove points with unrealistic speeds"""
        for track in gpx.tracks:
            for segment in track.segments:
                filtered_points = []
                for i, point in enumerate(segment.points):
                    if i == 0:
                        filtered_points.append(point)
                        continue
                    
                    prev_point = filtered_points[-1]
                    if prev_point.time and point.time:
                        distance = prev_point.distance_3d(point) if prev_point.elevation and point.elevation else prev_point.distance_2d(point)
                        time_diff = (point.time - prev_point.time).total_seconds()
                        if time_diff > 0:
                            speed = distance / time_diff
                            if speed <= max_speed:
                                filtered_points.append(point)
                        else:
                            filtered_points.append(point)
                    else:
                        filtered_points.append(point)
                
                segment.points = filtered_points
    
    def apply_kalman_filter(self, gpx, process_noise, measurement_noise):
        """Apply Kalman filter to smooth GPS tracks"""
        for track in gpx.tracks:
            for segment in track.segments:
                if len(segment.points) < 2:
                    continue
                
                # Extract coordinates and timestamps
                points = segment.points
                lats = np.array([p.latitude for p in points])
                lons = np.array([p.longitude for p in points])
                times = [p.time for p in points if p.time]
                
                if len(times) < 2:
                    # No timestamps, can't calculate proper dt
                    continue
                
                # Initialize Kalman filter
                # State: [lat, lon, vel_lat, vel_lon]
                state = np.array([lats[0], lons[0], 0.0, 0.0])
                
                # State covariance matrix (uncertainty)
                P = np.eye(4) * 100.0
                
                # Measurement noise covariance
                R = np.eye(2) * measurement_noise
                
                # Process noise covariance
                Q = np.eye(4) * process_noise
                
                filtered_lats = [lats[0]]
                filtered_lons = [lons[0]]
                
                for i in range(1, len(points)):
                    # Calculate time step
                    if points[i].time and points[i-1].time:
                        dt = (points[i].time - points[i-1].time).total_seconds()
                        if dt <= 0:
                            dt = 1.0
                    else:
                        dt = 1.0
                    
                    # State transition matrix (constant velocity model)
                    F = np.array([
                        [1, 0, dt, 0],
                        [0, 1, 0, dt],
                        [0, 0, 1, 0],
                        [0, 0, 0, 1]
                    ])
                    
                    # Observation matrix (we only observe position)
                    H = np.array([
                        [1, 0, 0, 0],
                        [0, 1, 0, 0]
                    ])
                    
                    # Predict step
                    state = F @ state
                    P = F @ P @ F.T + Q
                    
                    # Measurement
                    z = np.array([lats[i], lons[i]])
                    
                    # Update step
                    y = z - H @ state  # Innovation
                    S = H @ P @ H.T + R  # Innovation covariance
                    K = P @ H.T @ np.linalg.inv(S)  # Kalman gain
                    
                    state = state + K @ y
                    P = (np.eye(4) - K @ H) @ P
                    
                    filtered_lats.append(state[0])
                    filtered_lons.append(state[1])
                
                # Update points with filtered coordinates
                for i, point in enumerate(segment.points):
                    point.latitude = filtered_lats[i]
                    point.longitude = filtered_lons[i]
    
    def filter_stationary_points(self, gpx, min_distance, min_speed):
        """Remove points where the user was stationary"""
        for track in gpx.tracks:
            for segment in track.segments:
                if len(segment.points) < 2:
                    continue
                
                filtered_points = [segment.points[0]]  # Always keep first point
                
                for i in range(1, len(segment.points)):
                    current = segment.points[i]
                    previous = filtered_points[-1]
                    
                    # Calculate distance from previous kept point
                    distance = previous.distance_3d(current) if (previous.elevation and current.elevation) else previous.distance_2d(current)
                    
                    # Check if point should be kept based on distance
                    if distance < min_distance:
                        # Point is too close, check speed if we have timestamps
                        if previous.time and current.time:
                            time_diff = (current.time - previous.time).total_seconds()
                            if time_diff > 0:
                                speed = distance / time_diff
                                # Only keep if speed is above threshold
                                if speed >= min_speed:
                                    filtered_points.append(current)
                            else:
                                # Same timestamp, skip this point
                                continue
                        else:
                            # No timestamps, use distance only - skip this point
                            continue
                    else:
                        # Point is far enough, keep it
                        filtered_points.append(current)
                
                segment.points = filtered_points
    
    def reset_filters(self):
        """Reset filters on the selected track to original data"""
        current_row = self.track_listbox.currentRow()
        if current_row < 0:
            QMessageBox.information(self, "Info", 
                                  "Please select a track to reset")
            return
        
        gpx, color, filename, original_gpx = self.tracks[current_row]
        
        # Reset to original
        self.tracks[current_row] = (original_gpx.clone(), color, filename, original_gpx)
        self.update_track_details(original_gpx, filename)
        self.show_map(preserve_view=True)  # Preserve current view
        
        QMessageBox.information(self, "Filters Reset", 
                              "Track has been reset to original data")
    
    def remove_track(self):
        current_row = self.track_listbox.currentRow()
        if current_row < 0:
            QMessageBox.information(self, "Info", 
                                  "Please select a track to remove")
            return
        
        self.tracks.pop(current_row)
        self.track_listbox.takeItem(current_row)
        self.clear_track_details()
        self.update_info()
        self.show_map()
    
    def change_color(self):
        current_row = self.track_listbox.currentRow()
        if current_row < 0:
            QMessageBox.information(self, "Info", 
                                  "Please select a track to change color")
            return
        
        color = QColorDialog.getColor()
        
        if color.isValid():
            gpx, _, filename, original_gpx = self.tracks[current_row]
            hex_color = color.name()
            self.tracks[current_row] = (gpx, hex_color, filename, original_gpx)
            self.track_listbox.item(current_row).setText(
                f"{filename} ({hex_color})")
            self.show_map()
    
    def clear_all(self):
        if self.tracks:
            reply = QMessageBox.question(self, 'Confirm', 
                                        'Clear all tracks?',
                                        QMessageBox.Yes | QMessageBox.No)
            if reply == QMessageBox.Yes:
                self.tracks.clear()
                self.track_listbox.clear()
                self.color_index = 0
                self.clear_track_details()
                self.update_info()
                self.show_default_map()
    
    def show_map(self, preserve_view=False):
        if not self.tracks:
            self.show_default_map()
            return
        
        try:
            # Calculate center point from all tracks
            all_points = []
            for gpx, _, _, _ in self.tracks:
                for track in gpx.tracks:
                    for segment in track.segments:
                        for point in segment.points:
                            all_points.append((point.latitude, point.longitude))
            
            if not all_points:
                QMessageBox.critical(self, "Error", 
                                   "No track points found in GPX files")
                return
            
            # Calculate center from track data
            center_lat = sum(p[0] for p in all_points) / len(all_points)
            center_lon = sum(p[1] for p in all_points) / len(all_points)
            zoom = 13
            
            # Create map - the JavaScript in display_map will restore the view if preserve_view
            m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom)
            
            # Add each track
            for gpx, color, filename, _ in self.tracks:
                for track in gpx.tracks:
                    for segment in track.segments:
                        points = [(pt.latitude, pt.longitude) 
                                for pt in segment.points]
                        
                        if points:
                            folium.PolyLine(
                                points,
                                color=color,
                                weight=3,
                                opacity=0.8,
                                popup=filename
                            ).add_to(m)
            
            # Display the map (JavaScript will restore view if available)
            self.display_map(m)
            self.info_label.setText(f"Map updated with {len(self.tracks)} track(s)")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", 
                               f"Failed to create map:\n{str(e)}")
    
    def update_info(self):
        count = len(self.tracks)
        if count == 0:
            self.info_label.setText("No tracks loaded")
        elif count == 1:
            self.info_label.setText("1 track loaded")
        else:
            self.info_label.setText(f"{count} tracks loaded")
    
    def closeEvent(self, event):
        # Clean up temp file on close
        if self.temp_file:
            try:
                import os
                os.unlink(self.temp_file)
            except:
                pass
        event.accept()

def main():
    app = QApplication(sys.argv)
    window = GPXViewerApp()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
