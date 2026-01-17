"""
Enhanced Multi-Object Collision Detection System
Detects humans, vehicles, and predicts collisions between all objects
Optimized for stability and performance
"""

import cv2
import numpy as np
from collections import defaultdict, deque
from ultralytics import YOLO
import math
import time

class ObjectTracker:
    """Track objects across frames with IOU matching for stability"""
    
    def __init__(self, max_frames=10):
        self.tracks = defaultdict(lambda: deque(maxlen=max_frames))
        self.next_id = 0
        self.max_distance = 150
        self.max_age = 15
        self.ages = {}
        self.velocity_smooth_factor = 0.3
    
    def calculate_iou(self, bbox1, bbox2):
        """Calculate Intersection over Union"""
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2
        
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        bbox1_area = (x1_max - x1_min) * (y1_max - y1_min)
        bbox2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = bbox1_area + bbox2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def update(self, detections):
        """Update tracks with IOU matching"""
        # Age existing tracks
        for track_id in list(self.tracks.keys()):
            self.ages[track_id] = self.ages.get(track_id, 0) + 1
            if self.ages[track_id] > self.max_age:
                del self.tracks[track_id]
                del self.ages[track_id]
        
        if not detections:
            return []
        
        new_centroids = []
        for bbox, class_id, conf in detections:
            x1, y1, x2, y2 = bbox
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            new_centroids.append((cx, cy, bbox, class_id, conf))
        
        matched_tracks = []
        unmatched_detections = list(range(len(new_centroids)))
        
        if self.tracks:
            track_ids = list(self.tracks.keys())
            scores = np.zeros((len(track_ids), len(new_centroids)))
            
            for i, track_id in enumerate(track_ids):
                if len(self.tracks[track_id]) > 0:
                    last_pos = self.tracks[track_id][-1]
                    last_bbox = last_pos['bbox']
                    last_cx, last_cy = last_pos['centroid']
                    last_class = last_pos['class_id']
                    
                    for j, (cx, cy, bbox, class_id, _) in enumerate(new_centroids):
                        dist = math.sqrt((cx - last_cx)**2 + (cy - last_cy)**2)
                        iou = self.calculate_iou(last_bbox, bbox)
                        class_match = 1.0 if class_id == last_class else 0.5
                        
                        if dist < self.max_distance:
                            scores[i, j] = (iou * 2.0 + (1.0 - dist / self.max_distance)) * class_match
                        else:
                            scores[i, j] = 0.0
                else:
                    scores[i, :] = 0.0
            
            # Greedy matching
            matched = set()
            while True:
                if len(unmatched_detections) == 0 or len(track_ids) == 0:
                    break
                
                best_score = 0
                best_i, best_j = -1, -1
                
                for i in range(len(track_ids)):
                    if track_ids[i] in matched:
                        continue
                    for j_idx, j in enumerate(unmatched_detections):
                        if scores[i, j] > best_score:
                            best_score = scores[i, j]
                            best_i = i
                            best_j = j_idx
                
                if best_score < 0.3:
                    break
                
                track_id = track_ids[best_i]
                j = unmatched_detections[best_j]
                cx, cy, bbox, class_id, conf = new_centroids[j]
                
                # Smooth velocity
                if len(self.tracks[track_id]) > 0:
                    prev_pos = self.tracks[track_id][-1]
                    prev_cx, prev_cy = prev_pos['centroid']
                    vx_raw = cx - prev_cx
                    vy_raw = cy - prev_cy
                    
                    if 'velocity' in prev_pos:
                        prev_vx, prev_vy = prev_pos['velocity']
                        vx = self.velocity_smooth_factor * vx_raw + (1 - self.velocity_smooth_factor) * prev_vx
                        vy = self.velocity_smooth_factor * vy_raw + (1 - self.velocity_smooth_factor) * prev_vy
                    else:
                        vx, vy = vx_raw, vy_raw
                else:
                    vx, vy = 0, 0
                
                self.tracks[track_id].append({
                    'centroid': (cx, cy),
                    'bbox': bbox,
                    'class_id': class_id,
                    'conf': conf,
                    'velocity': (vx, vy)
                })
                self.ages[track_id] = 0
                matched_tracks.append(track_id)
                matched.add(track_id)
                unmatched_detections.pop(best_j)
        
        # Create new tracks for unmatched
        for j in unmatched_detections:
            cx, cy, bbox, class_id, conf = new_centroids[j]
            if conf > 0.5:
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id].append({
                    'centroid': (cx, cy),
                    'bbox': bbox,
                    'class_id': class_id,
                    'conf': conf,
                    'velocity': (0, 0)
                })
                self.ages[track_id] = 0
                matched_tracks.append(track_id)
        
        # Return tracked objects
        tracked_objects = []
        for track_id in matched_tracks:
            track = self.tracks[track_id]
            latest = track[-1]
            velocity = latest.get('velocity', (0, 0))
            
            tracked_objects.append((
                track_id,
                latest['bbox'],
                latest['class_id'],
                velocity,
                latest['conf']
            ))
        
        return tracked_objects


class EnhancedCollisionPredictor:
    """Predict collisions between objects with temporal smoothing"""
    
    OBJECT_CLASSES = {
        0: 'person',
        1: 'bicycle',
        2: 'car',
        3: 'motorcycle',
        5: 'bus',
        7: 'truck'
    }
    
    def __init__(self):
        print("Loading YOLO detector...")
        self.yolo = YOLO('yolov8n.pt')
        self.tracker = ObjectTracker(max_frames=10)
        
        self.fps = 30
        self.warning_time = 5.0  # Increased for more warnings
        self.danger_time = 2.0  # Increased for better detection
        
        self.collision_history = defaultdict(lambda: deque(maxlen=5))
        self.min_velocity = 0.5  # Lowered to detect slower movements
        self.detection_confidence = 0.25  # Lowered for better detection
    
    def detect_objects(self, frame):
        """Detect objects with confidence threshold"""
        results = self.yolo(frame, verbose=False, conf=self.detection_confidence)[0]
        
        detections = []
        for box in results.boxes:
            class_id = int(box.cls[0])
            if class_id in self.OBJECT_CLASSES:
                bbox = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                # Filter out very small detections (likely noise)
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]
                if width > 20 and height > 20:  # Minimum size
                    detections.append((bbox, class_id, conf))
        
        return detections
    
    def calculate_ttc(self, obj1, obj2):
        """Calculate Time-To-Collision with improved detection"""
        _, bbox1, _, vel1, _ = obj1
        _, bbox2, _, vel2, _ = obj2
        
        # Get centers
        cx1 = (bbox1[0] + bbox1[2]) / 2
        cy1 = (bbox1[1] + bbox1[3]) / 2
        cx2 = (bbox2[0] + bbox2[2]) / 2
        cy2 = (bbox2[1] + bbox2[3]) / 2
        
        # Get dimensions
        w1 = bbox1[2] - bbox1[0]
        h1 = bbox1[3] - bbox1[1]
        w2 = bbox2[2] - bbox2[0]
        h2 = bbox2[3] - bbox2[1]
        
        # Current distance between centers
        dx = cx2 - cx1
        dy = cy2 - cy1
        distance = math.sqrt(dx**2 + dy**2)
        
        # Check if already overlapping or very close
        min_safe_distance = (max(w1, h1) + max(w2, h2)) / 2
        if distance < min_safe_distance * 1.2:
            return 0.1  # Already very close - imminent collision
        
        # Relative velocity
        vx_rel = vel2[0] - vel1[0]
        vy_rel = vel2[1] - vel1[1]
        rel_speed = math.sqrt(vx_rel**2 + vy_rel**2)
        
        # If objects are moving, calculate collision
        if rel_speed > self.min_velocity and distance > 1:
            # Normalized distance vector
            dx_norm = dx / distance
            dy_norm = dy / distance
            
            # Component of relative velocity along line connecting objects
            v_approach = -(vx_rel * dx_norm + vy_rel * dy_norm)
            
            # If approaching each other
            if v_approach > 0.1:
                # Predict future positions
                collision_distance = min_safe_distance
                remaining_distance = distance - collision_distance
                
                if remaining_distance > 0:
                    # TTC in frames, then convert to seconds
                    ttc_frames = remaining_distance / v_approach
                    ttc = ttc_frames / self.fps
                    return max(0.1, ttc)
                else:
                    return 0.1
        
        # Check for proximity-based warning (objects close but not necessarily approaching)
        if distance < min_safe_distance * 2.5:
            # Calculate a pseudo-TTC based on proximity
            proximity_factor = (min_safe_distance * 2.5 - distance) / (min_safe_distance * 1.5)
            return max(2.0, 5.0 * (1 - proximity_factor))  # Scale from 5s to 2s based on proximity
        
        return float('inf')
    
    def predict_collisions(self, tracked_objects):
        """Predict collisions with temporal smoothing"""
        collisions = []
        current_pairs = set()
        
        for i in range(len(tracked_objects)):
            for j in range(i + 1, len(tracked_objects)):
                obj1 = tracked_objects[i]
                obj2 = tracked_objects[j]
                
                ttc = self.calculate_ttc(obj1, obj2)
                pair_key = tuple(sorted([obj1[0], obj2[0]]))
                current_pairs.add(pair_key)
                
                self.collision_history[pair_key].append(ttc)
                
                recent_ttcs = list(self.collision_history[pair_key])
                if len(recent_ttcs) >= 3:
                    stable_ttc = np.median(recent_ttcs)
                else:
                    stable_ttc = ttc
                
                if stable_ttc < self.danger_time:
                    risk_level = 'DANGER'
                elif stable_ttc < self.warning_time:
                    risk_level = 'WARNING'
                else:
                    risk_level = 'SAFE'
                
                if risk_level != 'SAFE':
                    collisions.append({
                        'obj1_id': obj1[0],
                        'obj2_id': obj2[0],
                        'ttc': stable_ttc,
                        'risk': risk_level
                    })
        
        # Cleanup old history
        old_pairs = set(self.collision_history.keys()) - current_pairs
        for pair in old_pairs:
            del self.collision_history[pair]
        
        return collisions
    
    def get_direction(self, velocity):
        """Get movement direction"""
        vx, vy = velocity
        
        if abs(vx) < 1 and abs(vy) < 1:
            return "STATIC"
        
        angle = math.atan2(vy, vx) * 180 / math.pi
        
        if -22.5 <= angle < 22.5:
            return "→"
        elif 22.5 <= angle < 67.5:
            return "↘"
        elif 67.5 <= angle < 112.5:
            return "↓"
        elif 112.5 <= angle < 157.5:
            return "↙"
        elif angle >= 157.5 or angle < -157.5:
            return "←"
        elif -157.5 <= angle < -112.5:
            return "↖"
        elif -112.5 <= angle < -67.5:
            return "↑"
        elif -67.5 <= angle < -22.5:
            return "↗"
        
        return "•"
    
    def draw_predictions(self, frame, tracked_objects, collisions):
        """Draw organized and stable predictions"""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        
        collision_map = defaultdict(list)
        for collision in collisions:
            collision_map[collision['obj1_id']].append(collision)
            collision_map[collision['obj2_id']].append(collision)
        
        # Draw objects
        for track_id, bbox, class_id, velocity, conf in tracked_objects:
            x1, y1, x2, y2 = map(int, bbox)
            
            worst_risk = 'SAFE'
            for collision in collision_map[track_id]:
                if collision['risk'] == 'DANGER':
                    worst_risk = 'DANGER'
                    break
                elif collision['risk'] == 'WARNING':
                    worst_risk = 'WARNING'
            
            if worst_risk == 'DANGER':
                color = (0, 0, 255)
            elif worst_risk == 'WARNING':
                color = (0, 165, 255)
            else:
                color = (0, 255, 0)
            
            thickness = 3 if worst_risk != 'SAFE' else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            label = self.OBJECT_CLASSES.get(class_id, 'Obj')
            speed = math.sqrt(velocity[0]**2 + velocity[1]**2)
            
            # Show speed in label
            if speed > self.min_velocity:
                direction = self.get_direction(velocity)
                text = f"{label} #{track_id} {direction} {speed:.1f}px/f"
            else:
                text = f"{label} #{track_id} STATIC"
            
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(overlay, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, text, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (255, 255, 255), 2)
            
            # Draw velocity vector for all moving objects
            if speed > self.min_velocity:
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                vx, vy = velocity
                # Scale up arrows to make them visible
                end_x = int(cx + vx * 10)
                end_y = int(cy + vy * 10)
                cv2.arrowedLine(frame, (cx, cy), (end_x, end_y), color, 3, tipLength=0.4)
        
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        
        # Draw warnings - show more warnings
        if collisions:
            danger_collisions = [c for c in collisions if c['risk'] == 'DANGER']
            warning_collisions = [c for c in collisions if c['risk'] == 'WARNING']
            
            panel_y = 30
            # Show top 5 danger warnings
            for collision in danger_collisions[:5]:
                self._draw_warning(frame, tracked_objects, collision, panel_y)
                panel_y += 30
            
            # Show top 5 regular warnings
            for collision in warning_collisions[:5]:
                self._draw_warning(frame, tracked_objects, collision, panel_y)
                panel_y += 30
            for collision in warning_collisions[:2]:
                self._draw_warning(frame, tracked_objects, collision, panel_y)
                panel_y += 35
        
        return frame
    
    def _draw_warning(self, frame, tracked_objects, collision, y_pos):
        """Draw single collision warning"""
        obj1 = next((o for o in tracked_objects if o[0] == collision['obj1_id']), None)
        obj2 = next((o for o in tracked_objects if o[0] == collision['obj2_id']), None)
        
        if obj1 and obj2:
            class1 = self.OBJECT_CLASSES.get(obj1[2], 'Obj')
            class2 = self.OBJECT_CLASSES.get(obj2[2], 'Obj')
            
            color = (0, 0, 255) if collision['risk'] == 'DANGER' else (0, 165, 255)
            
            # Calculate distance between objects
            obj1_center = (int((obj1[1][0] + obj1[1][2]) / 2), int((obj1[1][1] + obj1[1][3]) / 2))
            obj2_center = (int((obj2[1][0] + obj2[1][2]) / 2), int((obj2[1][1] + obj2[1][3]) / 2))
            dist = math.sqrt((obj1_center[0] - obj2_center[0])**2 + (obj1_center[1] - obj2_center[1])**2)
            
            text = f"{collision['risk']}: {class1}#{obj1[0]} ↔ {class2}#{obj2[0]} | TTC:{collision['ttc']:.1f}s | D:{dist:.0f}px"
            
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (5, y_pos - th - 3), (tw + 15, y_pos + 3), (0, 0, 0), -1)
            cv2.rectangle(frame, (5, y_pos - th - 3), (tw + 15, y_pos + 3), color, 2)
            cv2.putText(frame, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw collision line with thickness based on danger
            line_thickness = 4 if collision['risk'] == 'DANGER' else 3
            cv2.line(frame, obj1_center, obj2_center, color, line_thickness)
            
            # Draw collision point prediction
            mid_x = (obj1_center[0] + obj2_center[0]) // 2
            mid_y = (obj1_center[1] + obj2_center[1]) // 2
            cv2.circle(frame, (mid_x, mid_y), 8, color, -1)
            cv2.circle(frame, (mid_x, mid_y), 12, color, 2)
    
    def run_camera(self, camera_id=0):
        """Run real-time collision detection"""
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("Starting enhanced collision detection...")
        print("Press 'q' to quit")
        
        fps_history = deque(maxlen=30)
        
        while True:
            start_time = time.time()
            
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            detections = self.detect_objects(frame)
            tracked_objects = self.tracker.update(detections)
            collisions = self.predict_collisions(tracked_objects)
            frame = self.draw_predictions(frame, tracked_objects, collisions)
            
            elapsed = time.time() - start_time
            current_fps = 1.0 / elapsed if elapsed > 0 else 0
            fps_history.append(current_fps)
            avg_fps = np.mean(fps_history) if fps_history else 0
            
            h, w = frame.shape[:2]
            
            # Count warnings by type
            danger_count = sum(1 for c in collisions if c['risk'] == 'DANGER')
            warning_count = sum(1 for c in collisions if c['risk'] == 'WARNING')
            
            # Status bar
            cv2.rectangle(frame, (0, h - 40), (w, h), (0, 0, 0), -1)
            info_text = f"Objects: {len(tracked_objects)} | DANGER: {danger_count} | WARNING: {warning_count} | FPS: {avg_fps:.1f}"
            cv2.putText(frame, info_text, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Detection status indicator
            if len(tracked_objects) == 0:
                status_text = "NO OBJECTS DETECTED - Move objects in view"
                cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow('Enhanced Collision Detection System', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            avg_fps = np.mean(fps_history) if fps_history else 0
            
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, h - 35), (w, h), (0, 0, 0), -1)
            info_text = f"Objects: {len(tracked_objects)} | Warnings: {len(collisions)} | FPS: {avg_fps:.1f}"
            cv2.putText(frame, info_text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('Enhanced Collision Detection System', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("System shutdown successfully")


if __name__ == "__main__":
    predictor = EnhancedCollisionPredictor()
    predictor.run_camera(camera_id=0)
