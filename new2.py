#!/usr/bin/env python3
"""
Test live recognition to verify it's working properly
"""

import cv2
import numpy as np
from face_recognition_system import ShadowEyeRecognitionSystem
import time

def test_live_recognition():
    """Test live recognition with debugging"""
    print("Testing Live Recognition...")
    print("=" * 50)
    
    # Initialize system
    system = ShadowEyeRecognitionSystem()
    
    # Check users
    users = system.get_all_users()
    print(f"Registered users: {len(users)}")
    for user in users:
        print(f"  - {user['name']} (ID: {user['id']})")
    
    if not users:
        print("No users registered! Please register a user first.")
        return
    
    # Test with camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return
    
    print("\nStarting live recognition test...")
    print("Press 'q' to quit, 's' to save current frame")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Test recognition every 30 frames (about 1 second)
        if frame_count % 30 == 0:
            print(f"\n--- Frame {frame_count} ---")
            
            # Detect faces
            faces = system.face_detector.detect_faces(frame)
            print(f"Detected {len(faces)} faces")
            
            for i, face in enumerate(faces):
                if len(face) >= 6:
                    x, y, w, h, conf, quality = face
                    print(f"Face {i+1}: pos({x},{y}) size({w}x{h}) quality({quality:.2f})")
                    
                    # Extract and test recognition
                    face_image = system.face_detector.extract_face(frame, face)
                    if face_image is not None:
                        face_input = np.expand_dims(face_image, axis=0)
                        
                        # Test recognition
                        user_name, confidence, user_id, reason = system.recognize_face_enhanced(face_input)
                        
                        print(f"  Recognition: {user_name or 'Unknown'}")
                        print(f"  Confidence: {confidence:.3f}")
                        print(f"  Reason: {reason}")
                        
                        # Draw on frame
                        color = (0, 255, 0) if user_name else (0, 0, 255)
                        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                        
                        label = f"{user_name or 'Unknown'} ({confidence:.2f})"
                        cv2.putText(frame, label, (x, y-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Show frame
        cv2.imshow('Live Recognition Test', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite(f'test_frame_{frame_count}.jpg', frame)
            print(f"Saved frame {frame_count}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("Test completed!")

if __name__ == "__main__":
    test_live_recognition()