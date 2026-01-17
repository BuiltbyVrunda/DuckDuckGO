"""
RC Car Collision Avoidance System
Combines camera-based object detection with ultrasonic and TOF sensors
for autonomous collision avoidance on a remote control car.

Hardware Requirements:
- Raspberry Pi (or similar SBC)
- Camera module (Pi Camera or USB webcam)
- Ultrasonic sensors (HC-SR04) - Front, Left, Right
- TOF sensors (VL53L0X) - Optional for more accuracy
- Motor controller (L298N or similar)
- RC car chassis with motors
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
from collections import deque
import threading
from typing import Dict, List, Tuple, Optional

# Try importing GPIO libraries (for Raspberry Pi)
try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    GPIO_AVAILABLE = False
    print("Warning: RPi.GPIO not available. Running in simulation mode.")

# Try importing TOF sensor library
try:
    import VL53L0X
    TOF_AVAILABLE = True
except ImportError:
    TOF_AVAILABLE = False
    print("Warning: VL53L0X not available. TOF sensors disabled.")


class UltrasonicSensor:
    """Manages ultrasonic distance sensor (HC-SR04)"""
    
    def __init__(self, trigger_pin: int, echo_pin: int, name: str):
        self.trigger_pin = trigger_pin
        self.echo_pin = echo_pin
        self.name = name
        self.last_distance = None
        self.enabled = GPIO_AVAILABLE
        
        if self.enabled:
            GPIO.setup(self.trigger_pin, GPIO.OUT)
            GPIO.setup(self.echo_pin, GPIO.IN)
    
    def get_distance(self) -> Optional[float]:
        """Get distance in centimeters"""
        if not self.enabled:
            # Simulation mode - return random distance
            return np.random.uniform(10, 200)
        
        try:
            # Send 10us pulse to trigger
            GPIO.output(self.trigger_pin, GPIO.LOW)
            time.sleep(0.00001)
            GPIO.output(self.trigger_pin, GPIO.HIGH)
            time.sleep(0.00001)
            GPIO.output(self.trigger_pin, GPIO.LOW)
            
            # Wait for echo
            timeout = time.time() + 0.1  # 100ms timeout
            while GPIO.input(self.echo_pin) == GPIO.LOW:
                pulse_start = time.time()
                if time.time() > timeout:
                    return None
            
            while GPIO.input(self.echo_pin) == GPIO.HIGH:
                pulse_end = time.time()
                if time.time() > timeout:
                    return None
            
            # Calculate distance (speed of sound = 34300 cm/s)
            pulse_duration = pulse_end - pulse_start
            distance = (pulse_duration * 34300) / 2
            
            # Filter out invalid readings
            if 2 <= distance <= 400:  # Valid range for HC-SR04
                self.last_distance = distance
                return distance
            
            return self.last_distance
            
        except Exception as e:
            print(f"Error reading {self.name}: {e}")
            return self.last_distance


class TOFSensor:
    """Manages Time-of-Flight distance sensor (VL53L0X)"""
    
    def __init__(self, i2c_address: int, name: str):
        self.name = name
        self.last_distance = None
        self.enabled = TOF_AVAILABLE
        self.sensor = None
        
        if self.enabled:
            try:
                self.sensor = VL53L0X.VL53L0X(i2c_bus=1, i2c_address=i2c_address)
                self.sensor.open()
                self.sensor.start_ranging(VL53L0X.Vl53l0xAccuracyMode.BETTER)
            except Exception as e:
                print(f"Error initializing TOF sensor {name}: {e}")
                self.enabled = False
    
    def get_distance(self) -> Optional[float]:
        """Get distance in centimeters"""
        if not self.enabled:
            return None
        
        try:
            distance_mm = self.sensor.get_distance()
            if distance_mm > 0:
                distance_cm = distance_mm / 10.0
                self.last_distance = distance_cm
                return distance_cm
            return self.last_distance
        except Exception as e:
            print(f"Error reading {self.name}: {e}")
            return self.last_distance
    
    def close(self):
        if self.enabled and self.sensor:
            self.sensor.stop_ranging()
            self.sensor.close()


class MotorController:
    """Controls RC car motors"""
    
    def __init__(self, enable_pin: int, in1_pin: int, in2_pin: int, 
                 in3_pin: int, in4_pin: int):
        self.enable_pin = enable_pin
        self.in1_pin = in1_pin
        self.in2_pin = in2_pin
        self.in3_pin = in3_pin
        self.in4_pin = in4_pin
        self.enabled = GPIO_AVAILABLE
        self.current_speed = 0
        self.current_direction = "STOP"
        
        if self.enabled:
            GPIO.setup(self.enable_pin, GPIO.OUT)
            GPIO.setup(self.in1_pin, GPIO.OUT)
            GPIO.setup(self.in2_pin, GPIO.OUT)
            GPIO.setup(self.in3_pin, GPIO.OUT)
            GPIO.setup(self.in4_pin, GPIO.OUT)
            
            self.pwm = GPIO.PWM(self.enable_pin, 1000)  # 1kHz frequency
            self.pwm.start(0)
    
    def set_speed(self, speed: int):
        """Set motor speed (0-100)"""
        speed = max(0, min(100, speed))
        self.current_speed = speed
        if self.enabled:
            self.pwm.ChangeDutyCycle(speed)
    
    def forward(self, speed: int = 50):
        """Move forward"""
        self.current_direction = "FORWARD"
        if self.enabled:
            GPIO.output(self.in1_pin, GPIO.HIGH)
            GPIO.output(self.in2_pin, GPIO.LOW)
            GPIO.output(self.in3_pin, GPIO.HIGH)
            GPIO.output(self.in4_pin, GPIO.LOW)
        self.set_speed(speed)
        print(f"Moving forward at speed {speed}")
    
    def backward(self, speed: int = 50):
        """Move backward"""
        self.current_direction = "BACKWARD"
        if self.enabled:
            GPIO.output(self.in1_pin, GPIO.LOW)
            GPIO.output(self.in2_pin, GPIO.HIGH)
            GPIO.output(self.in3_pin, GPIO.LOW)
            GPIO.output(self.in4_pin, GPIO.HIGH)
        self.set_speed(speed)
        print(f"Moving backward at speed {speed}")
    
    def turn_left(self, speed: int = 50):
        """Turn left"""
        self.current_direction = "LEFT"
        if self.enabled:
            GPIO.output(self.in1_pin, GPIO.LOW)
            GPIO.output(self.in2_pin, GPIO.HIGH)
            GPIO.output(self.in3_pin, GPIO.HIGH)
            GPIO.output(self.in4_pin, GPIO.LOW)
        self.set_speed(speed)
        print(f"Turning left at speed {speed}")
    
    def turn_right(self, speed: int = 50):
        """Turn right"""
        self.current_direction = "RIGHT"
        if self.enabled:
            GPIO.output(self.in1_pin, GPIO.HIGH)
            GPIO.output(self.in2_pin, GPIO.LOW)
            GPIO.output(self.in3_pin, GPIO.LOW)
            GPIO.output(self.in4_pin, GPIO.HIGH)
        self.set_speed(speed)
        print(f"Turning right at speed {speed}")
    
    def stop(self):
        """Stop motors"""
        self.current_direction = "STOP"
        self.set_speed(0)
        if self.enabled:
            GPIO.output(self.in1_pin, GPIO.LOW)
            GPIO.output(self.in2_pin, GPIO.LOW)
            GPIO.output(self.in3_pin, GPIO.LOW)
            GPIO.output(self.in4_pin, GPIO.LOW)
        print("Motors stopped")
    
    def cleanup(self):
        if self.enabled:
            self.stop()
            self.pwm.stop()


class RCCarCollisionSystem:
    """Main collision avoidance system for RC car"""
    
    # GPIO Pin Configuration (BCM numbering)
    # Ultrasonic sensors
    FRONT_TRIGGER = 23
    FRONT_ECHO = 24
    LEFT_TRIGGER = 17
    LEFT_ECHO = 27
    RIGHT_TRIGGER = 22
    RIGHT_ECHO = 10
    
    # Motor controller
    MOTOR_ENABLE = 25
    MOTOR_IN1 = 5
    MOTOR_IN2 = 6
    MOTOR_IN3 = 13
    MOTOR_IN4 = 19
    
    # TOF sensors (I2C addresses)
    TOF_FRONT_ADDRESS = 0x29
    TOF_SIDE_ADDRESS = 0x30
    
    # Safety thresholds
    DANGER_DISTANCE = 30  # cm - emergency stop
    WARNING_DISTANCE = 60  # cm - slow down
    SAFE_DISTANCE = 100  # cm - normal operation
    
    def __init__(self, camera_id: int = 0, use_display: bool = False):
        self.camera_id = camera_id
        self.use_display = use_display
        self.running = False
        
        # Initialize GPIO
        if GPIO_AVAILABLE:
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)
        
        # Initialize sensors
        print("Initializing sensors...")
        self.front_sensor = UltrasonicSensor(self.FRONT_TRIGGER, self.FRONT_ECHO, "Front")
        self.left_sensor = UltrasonicSensor(self.LEFT_TRIGGER, self.LEFT_ECHO, "Left")
        self.right_sensor = UltrasonicSensor(self.RIGHT_TRIGGER, self.RIGHT_ECHO, "Right")
        
        # Initialize TOF sensors (optional)
        self.tof_front = None
        self.tof_side = None
        if TOF_AVAILABLE:
            try:
                self.tof_front = TOFSensor(self.TOF_FRONT_ADDRESS, "TOF Front")
                # self.tof_side = TOFSensor(self.TOF_SIDE_ADDRESS, "TOF Side")
            except:
                pass
        
        # Initialize motor controller
        print("Initializing motor controller...")
        self.motors = MotorController(
            self.MOTOR_ENABLE,
            self.MOTOR_IN1, self.MOTOR_IN2,
            self.MOTOR_IN3, self.MOTOR_IN4
        )
        
        # Initialize camera
        print("Initializing camera...")
        self.camera = cv2.VideoCapture(camera_id)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.camera.set(cv2.CAP_PROP_FPS, 30)
        
        # Initialize YOLO
        print("Loading YOLO detector...")
        self.yolo = YOLO('yolov8n.pt')
        
        # Object classes we care about for collision avoidance
        self.OBJECT_CLASSES = {
            0: 'person', 2: 'car', 3: 'motorcycle', 5: 'bus',
            7: 'truck', 9: 'traffic light', 11: 'stop sign',
            15: 'cat', 16: 'dog'
        }
        
        # Sensor data
        self.sensor_data = {
            'front': None,
            'left': None,
            'right': None,
            'tof_front': None,
            'camera_objects': []
        }
        
        # Control state
        self.autonomous_mode = True
        self.emergency_stop = False
        self.current_action = "INITIALIZING"
        
        # Performance tracking
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
        
        print("RC Car Collision System initialized!")
        print(f"GPIO Available: {GPIO_AVAILABLE}")
        print(f"TOF Available: {TOF_AVAILABLE}")
        print(f"Display Mode: {use_display}")
    
    def read_sensors(self) -> Dict[str, Optional[float]]:
        """Read all distance sensors"""
        data = {}
        
        # Ultrasonic sensors
        data['front'] = self.front_sensor.get_distance()
        data['left'] = self.left_sensor.get_distance()
        data['right'] = self.right_sensor.get_distance()
        
        # TOF sensors
        if self.tof_front:
            data['tof_front'] = self.tof_front.get_distance()
        
        self.sensor_data.update(data)
        return data
    
    def detect_camera_objects(self, frame) -> List[Dict]:
        """Detect objects using camera and YOLO"""
        results = self.yolo(frame, verbose=False, conf=0.3)[0]
        
        objects = []
        for box in results.boxes:
            class_id = int(box.cls[0])
            if class_id in self.OBJECT_CLASSES:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                
                # Estimate distance based on object size (rough approximation)
                box_height = y2 - y1
                estimated_distance = self.estimate_distance_from_size(box_height)
                
                objects.append({
                    'class_id': class_id,
                    'class_name': self.OBJECT_CLASSES[class_id],
                    'bbox': (x1, y1, x2, y2),
                    'confidence': confidence,
                    'estimated_distance': estimated_distance,
                    'center_x': (x1 + x2) // 2
                })
        
        self.sensor_data['camera_objects'] = objects
        return objects
    
    def estimate_distance_from_size(self, pixel_height: int) -> float:
        """Estimate distance based on object size in pixels (rough approximation)"""
        # Assuming average person/object height ~170cm, focal length estimation
        # This is a rough estimate and should be calibrated for your camera
        if pixel_height > 0:
            focal_length = 500  # Approximate focal length in pixels
            real_height = 170  # Average height in cm
            distance = (focal_length * real_height) / pixel_height
            return max(20, min(500, distance))  # Clamp to reasonable range
        return 500  # Far away
    
    def assess_collision_risk(self) -> Tuple[str, str]:
        """
        Assess collision risk from all sensors
        Returns: (risk_level, recommended_action)
        risk_level: 'SAFE', 'WARNING', 'DANGER', 'EMERGENCY'
        """
        distances = self.sensor_data
        
        # Get minimum distance from each direction
        front_min = min(
            distances.get('front', 999) or 999,
            distances.get('tof_front', 999) or 999
        )
        left_min = distances.get('left', 999) or 999
        right_min = distances.get('right', 999) or 999
        
        # Check camera objects
        camera_front_min = 999
        for obj in distances.get('camera_objects', []):
            # Object in center third of frame = in front
            if 213 < obj['center_x'] < 427:  # Center third of 640px
                camera_front_min = min(camera_front_min, obj['estimated_distance'])
        
        # Combine sensor data (trust physical sensors more than camera estimates)
        front_distance = min(front_min, camera_front_min * 1.5)  # Camera less reliable
        
        # Assess risk
        if front_distance < self.DANGER_DISTANCE:
            return 'EMERGENCY', 'STOP'
        elif left_min < self.DANGER_DISTANCE or right_min < self.DANGER_DISTANCE:
            # Obstacle on side - turn away
            if left_min < right_min:
                return 'DANGER', 'TURN_RIGHT'
            else:
                return 'DANGER', 'TURN_LEFT'
        elif front_distance < self.WARNING_DISTANCE:
            # Object ahead - slow down and prepare to turn
            if left_min > right_min:
                return 'WARNING', 'SLOW_LEFT'
            else:
                return 'WARNING', 'SLOW_RIGHT'
        elif front_distance < self.SAFE_DISTANCE:
            return 'CAUTION', 'SLOW_FORWARD'
        else:
            return 'SAFE', 'FORWARD'
    
    def execute_action(self, action: str):
        """Execute movement based on collision assessment"""
        if not self.autonomous_mode:
            return
        
        self.current_action = action
        
        if self.emergency_stop:
            self.motors.stop()
            return
        
        if action == 'STOP':
            self.motors.stop()
            self.emergency_stop = True
        elif action == 'FORWARD':
            self.motors.forward(speed=60)
        elif action == 'SLOW_FORWARD':
            self.motors.forward(speed=30)
        elif action == 'TURN_LEFT':
            self.motors.turn_left(speed=40)
        elif action == 'TURN_RIGHT':
            self.motors.turn_right(speed=40)
        elif action == 'SLOW_LEFT':
            self.motors.forward(speed=20)
            time.sleep(0.1)
            self.motors.turn_left(speed=30)
        elif action == 'SLOW_RIGHT':
            self.motors.forward(speed=20)
            time.sleep(0.1)
            self.motors.turn_right(speed=30)
    
    def draw_visualization(self, frame) -> np.ndarray:
        """Draw sensor data and collision warnings on frame"""
        vis_frame = frame.copy()
        h, w = vis_frame.shape[:2]
        
        # Draw detected objects
        for obj in self.sensor_data.get('camera_objects', []):
            x1, y1, x2, y2 = obj['bbox']
            label = obj['class_name']
            dist = obj['estimated_distance']
            
            # Color based on distance
            if dist < self.DANGER_DISTANCE:
                color = (0, 0, 255)  # Red
            elif dist < self.WARNING_DISTANCE:
                color = (0, 165, 255)  # Orange
            else:
                color = (0, 255, 0)  # Green
            
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis_frame, f"{label} {dist:.0f}cm", (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw sensor readings
        y_pos = 30
        sensors = [
            ('Front', self.sensor_data.get('front')),
            ('Left', self.sensor_data.get('left')),
            ('Right', self.sensor_data.get('right')),
            ('TOF', self.sensor_data.get('tof_front'))
        ]
        
        for name, distance in sensors:
            if distance is not None:
                if distance < self.DANGER_DISTANCE:
                    color = (0, 0, 255)
                elif distance < self.WARNING_DISTANCE:
                    color = (0, 165, 255)
                else:
                    color = (0, 255, 0)
                
                text = f"{name}: {distance:.1f}cm"
                cv2.putText(vis_frame, text, (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                y_pos += 30
        
        # Draw status
        risk_level, action = self.assess_collision_risk()
        status_color = {
            'SAFE': (0, 255, 0),
            'CAUTION': (0, 255, 255),
            'WARNING': (0, 165, 255),
            'DANGER': (0, 100, 255),
            'EMERGENCY': (0, 0, 255)
        }.get(risk_level, (255, 255, 255))
        
        cv2.rectangle(vis_frame, (0, h-60), (w, h), (0, 0, 0), -1)
        cv2.putText(vis_frame, f"Risk: {risk_level} | Action: {self.current_action}",
                   (10, h-35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(vis_frame, f"Mode: {'AUTO' if self.autonomous_mode else 'MANUAL'} | FPS: {self.fps:.1f}",
                   (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return vis_frame
    
    def run(self):
        """Main control loop"""
        print("\n" + "="*50)
        print("RC CAR COLLISION AVOIDANCE SYSTEM")
        print("="*50)
        print("Controls:")
        print("  'a' - Toggle Autonomous/Manual mode")
        print("  'r' - Reset emergency stop")
        print("  'q' - Quit")
        print("="*50 + "\n")
        
        self.running = True
        self.start_time = time.time()
        
        try:
            while self.running:
                # Read camera frame
                ret, frame = self.camera.read()
                if not ret:
                    print("Failed to read camera frame")
                    time.sleep(0.1)
                    continue
                
                # Read all sensors
                sensor_distances = self.read_sensors()
                
                # Detect objects with camera
                camera_objects = self.detect_camera_objects(frame)
                
                # Assess collision risk
                risk_level, recommended_action = self.assess_collision_risk()
                
                # Execute action in autonomous mode
                if self.autonomous_mode:
                    self.execute_action(recommended_action)
                
                # Update FPS
                self.frame_count += 1
                elapsed = time.time() - self.start_time
                if elapsed > 1.0:
                    self.fps = self.frame_count / elapsed
                    self.frame_count = 0
                    self.start_time = time.time()
                
                # Display visualization
                if self.use_display:
                    vis_frame = self.draw_visualization(frame)
                    cv2.imshow('RC Car Collision System', vis_frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('a'):
                        self.autonomous_mode = not self.autonomous_mode
                        print(f"Mode: {'AUTONOMOUS' if self.autonomous_mode else 'MANUAL'}")
                        if not self.autonomous_mode:
                            self.motors.stop()
                    elif key == ord('r'):
                        self.emergency_stop = False
                        print("Emergency stop reset")
                
                # Print status (for headless operation)
                if self.frame_count % 30 == 0:  # Every ~1 second
                    print(f"[{risk_level}] Front:{sensor_distances.get('front', 'N/A')} "
                          f"Left:{sensor_distances.get('left', 'N/A')} "
                          f"Right:{sensor_distances.get('right', 'N/A')} "
                          f"Objects:{len(camera_objects)} Action:{self.current_action}")
                
                time.sleep(0.01)  # Small delay
                
        except KeyboardInterrupt:
            print("\nShutdown requested...")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        print("Cleaning up...")
        self.running = False
        self.motors.stop()
        self.motors.cleanup()
        
        if self.tof_front:
            self.tof_front.close()
        if self.tof_side:
            self.tof_side.close()
        
        self.camera.release()
        if self.use_display:
            cv2.destroyAllWindows()
        
        if GPIO_AVAILABLE:
            GPIO.cleanup()
        
        print("Cleanup complete!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='RC Car Collision Avoidance System')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID (default: 0)')
    parser.add_argument('--display', action='store_true', help='Show visualization window')
    parser.add_argument('--manual', action='store_true', help='Start in manual mode')
    
    args = parser.parse_args()
    
    # Create and run system
    system = RCCarCollisionSystem(
        camera_id=args.camera,
        use_display=args.display
    )
    
    if args.manual:
        system.autonomous_mode = False
    
    system.run()
