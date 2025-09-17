"""
        # Calculate time difference in seconds
        time_diff_sec = (current_point.time - last_valid_point.time).total_seconds()
        
        # Avoid division by zero and check for sufficient time elapsed
        if time_diff_sec <= 0:
            continue

        # Calculate speed in km/h
        distance_meters = haversine_distance(last_valid_point, current_point)
        speed_mps = distance_meters / time_diff_sec
        speed_kmh = speed_mps * 3.6

        # Check for speed limit violation
        if speed_kmh > MAX_SPEED_KMH:
            debug(f"Filtering point {i}: Exceeded max speed ({speed_kmh:.2f} km/h)")
            continue

        # Check for excessive acceleration (if we have a previous point)
        if len(new_segment.points) > 1:
            prev_valid_point = new_segment.points[-2]
            prev_time_diff_sec = (last_valid_point.time - prev_valid_point.time).total_seconds()
            
            if prev_time_diff_sec > 0:
                prev_speed_mps = haversine_distance(prev_valid_point, last_valid_point) / prev_time_diff_sec
                acceleration_mps2 = abs(speed_mps - prev_speed_mps) / time_diff_sec
                
                if acceleration_mps2 > MAX_ACCEL_MPS2:
                    debug(f"Filtering point {i}: Exceeded max acceleration ({acceleration_mps2:.2f} m/s²)")
                    continue
        
        # Check for rapid changes in direction (if we have a previous point)
        if len(new_segment.points) > 1:
            prev_valid_point = new_segment.points[-2]
            
            bearing_to_last = calculate_bearing(prev_valid_point, last_valid_point)
            bearing_to_current = calculate_bearing(last_valid_point, current_point)
            
            angle_diff = abs(bearing_to_current - bearing_to_last)
            turn_angle = min(angle_diff, 360 - angle_diff)
            
            if turn_angle > MAX_TURN_ANGLE_DEG:
                if reported_skipped == 0:
                    debug(f"Filtering point {i}: Exceeded max turn angle ({turn_angle:.2f}°)")
                reported_skipped += 1
                continue
        """