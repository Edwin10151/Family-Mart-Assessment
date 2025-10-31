"""
Car Counter using YOLOv8
Counts vehicles in video footage using object detection and tracking.
"""

import cv2
import numpy as np
from pathlib import Path
import time
from typing import Tuple, List, Dict
import yt_dlp


class CarCounter:
    """Detects and counts cars in video using YOLOv8."""
    
    def __init__(self, video_source: str, confidence_threshold: float = 0.4):
        """
        Initialize the counter.
        
        Args:
            video_source: Path to video file or YouTube URL
            confidence_threshold: Minimum detection confidence (0-1)
        """
        self.video_source = video_source
        self.confidence_threshold = confidence_threshold
        self.total_count = 0
        self.tracked_objects = {}
        self.next_object_id = 0
        self.counted_ids = set()
        
        # Tracking parameters - adjust these if counting is inaccurate
        self.max_disappeared = 30  # frames before removing lost vehicle
        self.min_tracking_frames = 3  # minimum frames before counting
        
        # COCO dataset vehicle classes
        self.vehicle_classes = {
            2: 'car',
            3: 'motorcycle', 
            5: 'bus',
            7: 'truck'
        }
        
        print("Loading YOLOv8 model...")
        try:
            from ultralytics import YOLO
            self.model = YOLO('yolov8m.pt')
            print("Model loaded successfully")
        except ImportError:
            raise ImportError("Please install ultralytics: pip install ultralytics")
    
    def download_youtube_video(self, url: str, output_path: str = "input_video.mp4") -> str:
        """Download video from YouTube URL."""
        print(f"Downloading video from: {url}")
        
        ydl_opts = {
            'format': 'best[ext=mp4]',
            'outtmpl': output_path,
            'quiet': False,
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
            print(f"Video downloaded: {output_path}")
            return output_path
        except Exception as e:
            print(f"Download error: {e}")
            raise
    
    def calculate_centroid(self, box: List[float]) -> Tuple[int, int]:
        """Calculate center point of bounding box."""
        x1, y1, x2, y2 = box
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        return cx, cy
    
    def track_objects(self, detections: List, frame_height: int, frame_width: int) -> List[Dict]:
        """
        Track vehicles across frames using centroid matching.
        Counts each unique vehicle that appears in the video.
        
        Key logic:
        - Match current detections to previous frame using distance
        - Assign new ID if no match found
        - Count vehicle after tracking it for minimum frames
        - Remove vehicles that disappear for too long
        
        Args:
            detections: Current frame detections
            frame_height: Frame height in pixels
            frame_width: Frame width in pixels
            
        Returns:
            List of tracked objects with IDs
        """
        tracked = []
        current_centroids = []
        
        # Extract centroids from current detections
        for det in detections:
            box = det['box']
            centroid = self.calculate_centroid(box)
            current_centroids.append({
                'centroid': centroid,
                'box': box,
                'class': det['class'],
                'confidence': det['confidence']
            })
        
        # Set matching distance threshold based on frame size
        # Larger threshold needed for fast-moving vehicles
        max_distance = min(frame_width, frame_height) * 0.25
        
        matched_current = set()
        
        # Try to match each detection with existing tracked objects
        for obj in current_centroids:
            centroid = obj['centroid']
            best_match_id = None
            best_match_distance = float('inf')
            
            # Find closest match among tracked objects
            for obj_id, prev_data in list(self.tracked_objects.items()):
                prev_centroid = prev_data['centroid']
                
                # Calculate Euclidean distance
                distance = np.sqrt(
                    (centroid[0] - prev_centroid[0])**2 + 
                    (centroid[1] - prev_centroid[1])**2
                )
                
                if distance < max_distance and distance < best_match_distance:
                    best_match_distance = distance
                    best_match_id = obj_id
            
            # Update matched object
            if best_match_id is not None:
                self.tracked_objects[best_match_id]['centroid'] = centroid
                self.tracked_objects[best_match_id]['disappeared'] = 0
                self.tracked_objects[best_match_id]['frames_tracked'] += 1
                
                obj['id'] = best_match_id
                matched_current.add(best_match_id)
                
                # Count vehicle if tracked long enough and not yet counted
                if (best_match_id not in self.counted_ids and 
                    self.tracked_objects[best_match_id]['frames_tracked'] >= self.min_tracking_frames):
                    self.counted_ids.add(best_match_id)
                    self.total_count += 1
                    print(f"Counted vehicle {best_match_id} ({obj['class']})")
            else:
                # Create new tracked object
                self.tracked_objects[self.next_object_id] = {
                    'centroid': centroid,
                    'disappeared': 0,
                    'frames_tracked': 1,
                    'class': obj['class']
                }
                obj['id'] = self.next_object_id
                self.next_object_id += 1
            
            tracked.append(obj)
        
        # Handle unmatched tracked objects
        ids_to_delete = []
        for obj_id in list(self.tracked_objects.keys()):
            if obj_id not in matched_current:
                self.tracked_objects[obj_id]['disappeared'] += 1
                
                # Count before removing if meets minimum tracking requirement
                if (obj_id not in self.counted_ids and 
                    self.tracked_objects[obj_id]['frames_tracked'] >= self.min_tracking_frames):
                    self.counted_ids.add(obj_id)
                    self.total_count += 1
                    print(f"Counted vehicle {obj_id} before removal")
                
                # Mark for deletion if disappeared too long
                if self.tracked_objects[obj_id]['disappeared'] > self.max_disappeared:
                    ids_to_delete.append(obj_id)
        
        # Clean up disappeared objects
        for obj_id in ids_to_delete:
            del self.tracked_objects[obj_id]
        
        return tracked
    
    def process_video(self, output_path: str = "output_car_count.mp4") -> Dict:
        """
        Process video and count vehicles.
        
        Args:
            output_path: Path to save annotated output video
            
        Returns:
            Dictionary containing counting metrics
        """
        # Download if URL provided
        if self.video_source.startswith('http'):
            video_path = self.download_youtube_video(self.video_source)
        else:
            video_path = self.video_source
        
        # Open video file
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"\nVideo properties:")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps}")
        print(f"  Total frames: {total_frames}")
        
        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        start_time = time.time()
        detection_count = 0
        
        print("\nProcessing video...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Run detection on current frame
            results = self.model(frame, verbose=False)
            
            # Extract vehicle detections
            detections = []
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    
                    if cls_id in self.vehicle_classes and confidence >= self.confidence_threshold:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        detections.append({
                            'box': [float(x1), float(y1), float(x2), float(y2)],
                            'confidence': confidence,
                            'class': self.vehicle_classes[cls_id]
                        })
                        detection_count += 1
            
            # Update tracking
            tracked = self.track_objects(detections, height, width)
            
            # Draw annotations on frame
            for obj in tracked:
                x1, y1, x2, y2 = [int(v) for v in obj['box']]
                
                # Green if counted, orange if still tracking
                color = (0, 255, 0) if obj['id'] in self.counted_ids else (0, 165, 255)
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw label
                label = f"ID:{obj['id']} {obj['class']} {obj['confidence']:.2f}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Draw centroid
                cx, cy = self.calculate_centroid(obj['box'])
                cv2.circle(frame, (cx, cy), 4, color, -1)
            
            # Draw statistics overlay
            stats_y = 30
            cv2.rectangle(frame, (10, 10), (350, 120), (0, 0, 0), -1)
            cv2.putText(frame, f"Total Counted: {self.total_count}", (20, stats_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Current: {len(tracked)}", (20, stats_y + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, f"Tracking: {len(self.tracked_objects)}", (20, stats_y + 55),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", (20, stats_y + 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            out.write(frame)
            
            # Progress update every 5 seconds
            if frame_count % (fps * 5) == 0:
                elapsed = time.time() - start_time
                progress = (frame_count / total_frames) * 100
                print(f"Progress: {progress:.1f}% | Count: {self.total_count} | "
                      f"Time: {elapsed:.1f}s")
        
        cap.release()
        out.release()
        
        elapsed_time = time.time() - start_time
        
        # Prepare metrics
        metrics = {
            'total_cars_counted': self.total_count,
            'total_frames_processed': frame_count,
            'total_detections': detection_count,
            'processing_time_seconds': elapsed_time,
            'average_fps': frame_count / elapsed_time if elapsed_time > 0 else 0,
            'output_video': output_path
        }
        
        print("\n" + "="*50)
        print("Processing complete")
        print("="*50)
        print(f"Total counted: {metrics['total_cars_counted']}")
        print(f"Frames processed: {metrics['total_frames_processed']}")
        print(f"Processing time: {metrics['processing_time_seconds']:.2f}s")
        print(f"Average FPS: {metrics['average_fps']:.2f}")
        print(f"Output: {output_path}")
        print("="*50)
        
        return metrics


def main():
    """Main execution function."""
    
    VIDEO_URL = "https://www.youtube.com/watch?v=K6xsEng2PhU"
    
    print("="*50)
    print("Car Counter - FamilyMart Assessment")
    print("="*50)
    
    try:
        counter = CarCounter(
            video_source=VIDEO_URL,
            confidence_threshold=0.4
        )
        
        metrics = counter.process_video(output_path="output_car_count.mp4")
        
        # Save metrics
        with open("car_count_metrics.txt", "w") as f:
            f.write("Car Counter Results\n")
            f.write("="*50 + "\n")
            for key, value in metrics.items():
                f.write(f"{key}: {value}\n")
        
        print("\nMetrics saved to: car_count_metrics.txt")
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()