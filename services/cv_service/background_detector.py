import cv2
import time
import threading
from services.cv_service.live_detection_service import run_live_detection_with_db

class BackgroundDetector:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.is_running = False
        self.latest_frame = None
        self.latest_detections = []
        self.thread = None
        
    def start(self):
        """Start background detection"""
        if self.is_running:
            return "Already running"
        
        self.is_running = True
        self.thread = threading.Thread(target=self._run_detection_loop)
        self.thread.start()
        return "Live detection started"
    
    def stop(self):
        """Stop background detection"""
        self.is_running = False
        if self.thread:
            self.thread.join()
        return "🛑 Live detection stopped"
    
    def _run_detection_loop(self):
        """Main detection loop (runs in background)"""
        cap = cv2.VideoCapture(self.camera_index)
        frame_count = 0
        
        while self.is_running:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process every 10th frame (adjustable)
            if frame_count % 10 == 0:
                # Run detection
                annotated_frame, df = run_live_detection_with_db(frame, save_to_disk=False)
                
                # Store latest results
                self.latest_frame = annotated_frame
                self.latest_detections = df
                
                # Sleep to avoid overloading
                time.sleep(0.1)
        
        cap.release()
    
    def get_latest_frame(self):
        """Get the most recent annotated frame"""
        return self.latest_frame
    
    def get_latest_detections(self):
        """Get the most recent detections table"""
        return self.latest_detections

# Global instance
detector = BackgroundDetector()
