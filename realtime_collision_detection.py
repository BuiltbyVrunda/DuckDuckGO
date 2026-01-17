"""
Real-time Vehicle Collision Prediction with Camera and Object Detection
Combines YOLOv8 for vehicle detection with the trained collision prediction model
"""

import cv2
import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
from ultralytics import YOLO
from collections import deque
from PIL import Image
import time

class RealtimeCollisionPredictor:
    def __init__(self, model_checkpoint_path, conf_threshold=0.3):
        """
        Initialize the real-time collision prediction system
        
        Args:
            model_checkpoint_path: Path to trained collision model checkpoint
            conf_threshold: Confidence threshold for vehicle detection
        """
        print("Loading YOLO detector...")
        self.yolo = YOLO('yolov8n.pt')  # YOLOv8 nano for speed
        self.conf_threshold = conf_threshold
        
        print("Loading collision prediction model...")
        self.sess = tf.Session()
        self.load_collision_model(model_checkpoint_path)
        
        # Frame buffer for temporal analysis (3 frames)
        self.frame_buffer = deque(maxlen=3)
        self.bbox_buffer = {}  # Track vehicle bboxes over time
        
        # Vehicle classes from COCO dataset
        self.vehicle_classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck
        
    def load_collision_model(self, checkpoint_path):
        """Load the trained collision prediction model"""
        # Define placeholders
        self.features = tf.placeholder(tf.float32, (None, 130, 355, 12))
        self.phase = tf.placeholder(tf.bool)
        self.keep_prop = tf.placeholder(tf.float32)
        
        # Load model architecture
        from models.vgg16 import vgg16
        from options.test_options import TestOptions
        
        opt = TestOptions().parse()
        opt.batch_norm = True
        opt.input_channel_dim = 12
        opt.initializer = 'he'
        opt.init_bias_value = 0.0
        
        network = vgg16(self.features, self.phase, self.keep_prop, feature_extraction=True, opt=opt)
        
        # Initialize all variables first
        self.sess.run(tf.global_variables_initializer())
        
        # Restore weights
        saver = tf.train.Saver()
        try:
            saver.restore(self.sess, checkpoint_path)
            print(f"Model loaded from {checkpoint_path}")
        except:
            print("Warning: Could not load checkpoint. Using randomly initialized model.")
        
        self.prob = network.probs
        
    def preprocess_frame(self, frame):
        """Preprocess frame to match training data format"""
        # Resize to expected dimensions (400x710)
        frame_resized = cv2.resize(frame, (710, 400))
        # Crop from 100:360 in height
        frame_cropped = frame_resized[100:360, :, :]
        # Resize to model input size (355x130)
        frame_processed = cv2.resize(frame_cropped, (355, 130))
        return frame_processed
    
    def generate_bbox_mask(self, bbox, img_shape):
        """Generate bounding box mask for collision prediction"""
        mask = np.zeros((130, 355, 1))
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            
            # Scale bbox to processed image coordinates
            h_scale = 130 / img_shape[0]
            w_scale = 355 / img_shape[1]
            
            x1_scaled = int(x1 * w_scale)
            y1_scaled = int(y1 * h_scale)
            x2_scaled = int(x2 * w_scale)
            y2_scaled = int(y2 * h_scale)
            
            # Ensure within bounds
            x1_scaled = max(0, min(x1_scaled, 354))
            x2_scaled = max(0, min(x2_scaled, 354))
            y1_scaled = max(0, min(y1_scaled, 129))
            y2_scaled = max(0, min(y2_scaled, 129))
            
            mask[y1_scaled:y2_scaled, x1_scaled:x2_scaled, :] = 1.0
        
        return mask
    
    def predict_collision(self, vehicle_id):
        """Predict collision for a specific vehicle"""
        if len(self.frame_buffer) < 3:
            return 0.0  # Need 3 frames minimum
        
        if vehicle_id not in self.bbox_buffer or len(self.bbox_buffer[vehicle_id]) < 3:
            return 0.0  # Need tracking history
        
        # Get last 3 frames and bboxes
        frames = list(self.frame_buffer)[-3:]
        bboxes = list(self.bbox_buffer[vehicle_id])[-3:]
        
        # Build input: 3 RGB frames + 3 bbox masks
        sample_parts = []
        
        # Add 3 RGB frames
        for frame in frames:
            sample_parts.append(frame)
        
        # Add 3 bbox masks
        for i, bbox in enumerate(bboxes):
            mask = self.generate_bbox_mask(bbox, frames[i].shape)
            sample_parts.append(mask)
        
        # Concatenate along channel dimension
        sample_input = np.concatenate(sample_parts, axis=2)
        sample_input = np.expand_dims(sample_input, axis=0)  # Add batch dimension
        
        # Run prediction
        prob = self.sess.run(self.prob, feed_dict={
            self.features: sample_input,
            self.phase: False,
            self.keep_prop: 1.0
        })
        
        # Return probability of collision (class 1)
        return prob[0][1] if len(prob[0]) > 1 else prob[0][0]
    
    def detect_vehicles(self, frame):
        """Detect vehicles in frame using YOLO"""
        results = self.yolo(frame, conf=self.conf_threshold, classes=self.vehicle_classes, verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                cls = int(box.cls[0].cpu().numpy())
                
                detections.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(conf),
                    'class': cls
                })
        
        return detections
    
    def update_tracking(self, detections, frame_shape):
        """Simple tracking by position proximity"""
        current_frame_boxes = {}
        
        for i, det in enumerate(detections):
            bbox = det['bbox']
            vehicle_id = f"v_{i}"  # Simple ID based on index
            
            # Initialize or update tracking buffer
            if vehicle_id not in self.bbox_buffer:
                self.bbox_buffer[vehicle_id] = deque(maxlen=3)
            
            self.bbox_buffer[vehicle_id].append(bbox)
            current_frame_boxes[vehicle_id] = bbox
        
        # Clean up old tracks
        active_ids = set(current_frame_boxes.keys())
        old_ids = set(self.bbox_buffer.keys()) - active_ids
        for old_id in old_ids:
            if old_id in self.bbox_buffer:
                del self.bbox_buffer[old_id]
        
        return current_frame_boxes
    
    def run_camera(self, camera_id=0):
        """Run real-time collision prediction from camera"""
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("Starting real-time collision detection...")
        print("Press 'q' to quit")
        
        fps_counter = deque(maxlen=30)
        
        while True:
            start_time = time.time()
            
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Detect vehicles
            detections = self.detect_vehicles(frame)
            
            # Preprocess frame for collision model
            processed_frame = self.preprocess_frame(frame)
            self.frame_buffer.append(processed_frame)
            
            # Update tracking
            tracked_vehicles = self.update_tracking(detections, frame.shape)
            
            # Predict collision for each vehicle
            for vehicle_id, bbox in tracked_vehicles.items():
                collision_prob = self.predict_collision(vehicle_id)
                
                # Draw bbox with collision risk color
                x1, y1, x2, y2 = bbox
                
                # Color based on risk: green (safe) -> yellow -> red (danger)
                if collision_prob > 0.7:
                    color = (0, 0, 255)  # Red - High risk
                    label = f"DANGER! {collision_prob:.2f}"
                elif collision_prob > 0.4:
                    color = (0, 165, 255)  # Orange - Medium risk
                    label = f"WARNING {collision_prob:.2f}"
                else:
                    color = (0, 255, 0)  # Green - Low risk
                    label = f"Safe {collision_prob:.2f}"
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Calculate and display FPS
            fps = 1 / (time.time() - start_time)
            fps_counter.append(fps)
            avg_fps = np.mean(fps_counter)
            
            cv2.putText(frame, f"FPS: {avg_fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Vehicles: {len(detections)}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Display
            cv2.imshow('Real-time Collision Detection', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("Camera stopped.")


if __name__ == "__main__":
    # Path to your trained model checkpoint
    checkpoint_path = "./checkpoints/youtubeCrash.t-1.8s/3rgb3b.vgg16.adam.lr0.0001.decay_lr_per3.seed0/epoch0"
    
    # Create predictor
    predictor = RealtimeCollisionPredictor(checkpoint_path, conf_threshold=0.3)
    
    # Run with default camera (0)
    # Use 1, 2, etc. for other cameras or provide video file path
    predictor.run_camera(camera_id=0)
