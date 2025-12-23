"""
🥔 POTATO COUNTER - Video & Webcam Counting Script (Fixed Version)
Menghitung kentang yang melewati counting line/region
Tidak menggunakan solutions.ObjectCounter (compatible dengan semua versi)

Author: Farrel
Project: Computer Vision - Potato Counter
"""

from ultralytics import YOLO
import cv2
import numpy as np
import os
from datetime import datetime
import argparse
from collections import defaultdict


class PotatoCounter:
    """
    Class untuk menghitung kentang menggunakan YOLOv11 + Object Tracking
    Mendukung: Horizontal Line, Vertical Line, dan Region (Rectangle)
    """
    
    def __init__(self, model_path="models/best.pt", confidence=0.25):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ Model tidak ditemukan: {model_path}")
        
        self.model_path = model_path
        self.model = YOLO(model_path)
        self.confidence = confidence
        print(f"✅ Model loaded: {model_path}")
        print(f"   Classes: {self.model.names}")
    
    def _check_line_crossing(self, prev_pos, curr_pos, line_pos, mode="horizontal"):
        """Check if object crossed the counting line"""
        if prev_pos is None or curr_pos is None:
            return None
        
        if mode == "horizontal":
            if prev_pos[1] < line_pos and curr_pos[1] >= line_pos:
                return "in"
            elif prev_pos[1] > line_pos and curr_pos[1] <= line_pos:
                return "out"
        else:  # vertical
            if prev_pos[0] < line_pos and curr_pos[0] >= line_pos:
                return "in"
            elif prev_pos[0] > line_pos and curr_pos[0] <= line_pos:
                return "out"
        return None
    
    def _is_in_region(self, center, region):
        """Check if center point is inside the region"""
        x, y = center
        x1, y1, x2, y2 = region
        return x1 <= x <= x2 and y1 <= y <= y2
    
    def _draw_overlay(self, frame, in_count, out_count, mode, w, h, 
                      line_position=50, region_config=None):
        """Draw counting overlay on frame"""
        
        # Draw counting line/region
        if mode == "horizontal":
            line_y = int(h * line_position / 100)
            cv2.line(frame, (0, line_y), (w, line_y), (255, 0, 255), 3)
            cv2.putText(frame, "COUNTING LINE", (10, line_y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        elif mode == "vertical":
            line_x = int(w * line_position / 100)
            cv2.line(frame, (line_x, 0), (line_x, h), (255, 0, 255), 3)
            cv2.putText(frame, "LINE", (line_x + 5, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        elif mode == "region" and region_config:
            x1 = int(w * region_config['x'] / 100)
            y1 = int(h * region_config['y'] / 100)
            x2 = x1 + int(w * region_config['width'] / 100)
            y2 = y1 + int(h * region_config['height'] / 100)
            
            overlay = frame.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 255), -1)
            cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
            cv2.putText(frame, "COUNTING REGION", (x1 + 5, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        
        # Info panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (220, 150), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        cv2.putText(frame, "POTATO COUNTER", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, f"Mode: {mode}", (20, 55),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.putText(frame, f"IN:  {in_count}", (20, 85),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"OUT: {out_count}", (20, 115),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        cv2.putText(frame, f"TOTAL: {in_count + out_count}", (20, 145),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def count_webcam(self, camera_id=0, mode="horizontal", line_position=50,
                     region_config=None, output_path=None):
        """Real-time counting menggunakan webcam"""
        
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            raise ValueError(f"❌ Tidak bisa membuka webcam (ID: {camera_id})")
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = 30
        
        print(f"\n📷 Webcam Info:")
        print(f"   Resolution: {w}x{h}")
        print(f"   Mode: {mode}")
        
        # Setup counting
        line_pos = 0
        region_coords = None
        
        if mode == "horizontal":
            line_pos = int(h * line_position / 100)
            print(f"   Horizontal Line: Y = {line_pos}")
        elif mode == "vertical":
            line_pos = int(w * line_position / 100)
            print(f"   Vertical Line: X = {line_pos}")
        elif mode == "region":
            if region_config is None:
                region_config = {'x': 30, 'y': 30, 'width': 40, 'height': 40}
            x1 = int(w * region_config['x'] / 100)
            y1 = int(h * region_config['y'] / 100)
            x2 = x1 + int(w * region_config['width'] / 100)
            y2 = y1 + int(h * region_config['height'] / 100)
            region_coords = (x1, y1, x2, y2)
            print(f"   Region: ({x1},{y1}) to ({x2},{y2})")
        
        # Video writer
        writer = None
        if output_path:
            os.makedirs(os.path.dirname(output_path) or "outputs", exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
            print(f"   Recording to: {output_path}")
        
        # Tracking state
        track_history = defaultdict(list)
        counted_ids = set()
        in_region_ids = set()
        in_count = 0
        out_count = 0
        
        print(f"\n🚀 Webcam counting aktif!")
        print("   Tekan 'q' untuk keluar")
        print("   Tekan 's' untuk screenshot")
        print("   Tekan 'r' untuk reset counter")
        print("-" * 50)
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("❌ Error membaca frame")
                break
            
            # Run YOLO tracking
            results = self.model.track(frame, persist=True, conf=self.confidence, verbose=False)
            
            # Process detections
            if results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().numpy()
                confidences = results[0].boxes.conf.cpu().numpy()
                
                for box, track_id, conf in zip(boxes, track_ids, confidences):
                    x1, y1, x2, y2 = box
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    
                    # Draw bounding box
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(frame, f"ID:{track_id} {conf:.2f}", (int(x1), int(y1) - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    # Draw center point
                    cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)
                    
                    # Get previous position
                    prev_pos = track_history[track_id][-1] if track_history[track_id] else None
                    curr_pos = (cx, cy)
                    track_history[track_id].append(curr_pos)
                    
                    # Keep only last 30 positions
                    if len(track_history[track_id]) > 30:
                        track_history[track_id].pop(0)
                    
                    # Draw track trail
                    points = track_history[track_id]
                    for i in range(1, len(points)):
                        cv2.line(frame, 
                                (int(points[i-1][0]), int(points[i-1][1])),
                                (int(points[i][0]), int(points[i][1])),
                                (230, 230, 230), 2)
                    
                    # Counting logic
                    if track_id not in counted_ids:
                        if mode == "horizontal":
                            crossing = self._check_line_crossing(prev_pos, curr_pos, line_pos, "horizontal")
                            if crossing == "in":
                                in_count += 1
                                counted_ids.add(track_id)
                                print(f"   ✅ IN: ID {track_id} | Total: {in_count}")
                            elif crossing == "out":
                                out_count += 1
                                counted_ids.add(track_id)
                                print(f"   ✅ OUT: ID {track_id} | Total: {out_count}")
                        
                        elif mode == "vertical":
                            crossing = self._check_line_crossing(prev_pos, curr_pos, line_pos, "vertical")
                            if crossing == "in":
                                in_count += 1
                                counted_ids.add(track_id)
                                print(f"   ✅ IN: ID {track_id} | Total: {in_count}")
                            elif crossing == "out":
                                out_count += 1
                                counted_ids.add(track_id)
                                print(f"   ✅ OUT: ID {track_id} | Total: {out_count}")
                        
                        else:  # Region
                            in_region = self._is_in_region(curr_pos, region_coords)
                            was_in_region = track_id in in_region_ids
                            
                            if in_region and not was_in_region:
                                in_region_ids.add(track_id)
                                in_count += 1
                                counted_ids.add(track_id)
                                print(f"   ✅ ENTERED: ID {track_id} | Total: {in_count}")
            
            # Draw overlay
            frame = self._draw_overlay(frame, in_count, out_count, mode, w, h,
                                       line_position, region_config)
            
            # Live indicator
            cv2.putText(frame, "LIVE", (w - 70, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.circle(frame, (w - 85, 25), 8, (0, 0, 255), -1)
            
            # Save frame
            if writer:
                writer.write(frame)
            
            # Show
            cv2.imshow("Potato Counter - Webcam", frame)
            
            # Keyboard controls
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n⏹️ Stopped by user")
                break
            elif key == ord('s'):
                screenshot_path = f"outputs/screenshot_{datetime.now().strftime('%H%M%S')}.jpg"
                os.makedirs("outputs", exist_ok=True)
                cv2.imwrite(screenshot_path, frame)
                print(f"📸 Screenshot: {screenshot_path}")
            elif key == ord('r'):
                in_count = 0
                out_count = 0
                counted_ids.clear()
                in_region_ids.clear()
                track_history.clear()
                print("🔄 Counter reset!")
        
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        total = in_count + out_count
        
        print("\n" + "=" * 50)
        print("🥔 HASIL COUNTING (WEBCAM)")
        print("=" * 50)
        print(f"   📥 Masuk (IN)  : {in_count}")
        print(f"   📤 Keluar (OUT): {out_count}")
        print(f"   📊 TOTAL       : {total}")
        print("=" * 50)
        
        return {'in_count': in_count, 'out_count': out_count, 'total': total}
    
    def count_video(self, video_path, mode="horizontal", line_position=50,
                    region_config=None, output_path=None, show=True):
        """Counting dari video file"""
        
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"❌ Video tidak ditemukan: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"❌ Tidak bisa membuka video: {video_path}")
        
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"\n📹 Video Info:")
        print(f"   Resolution: {w}x{h}")
        print(f"   FPS: {fps}")
        print(f"   Total Frames: {total_frames}")
        print(f"   Mode: {mode}")
        
        # Setup counting
        line_pos = 0
        region_coords = None
        
        if mode == "horizontal":
            line_pos = int(h * line_position / 100)
        elif mode == "vertical":
            line_pos = int(w * line_position / 100)
        elif mode == "region":
            if region_config is None:
                region_config = {'x': 30, 'y': 30, 'width': 40, 'height': 40}
            x1 = int(w * region_config['x'] / 100)
            y1 = int(h * region_config['y'] / 100)
            x2 = x1 + int(w * region_config['width'] / 100)
            y2 = y1 + int(h * region_config['height'] / 100)
            region_coords = (x1, y1, x2, y2)
        
        # Output
        if output_path is None:
            os.makedirs("outputs", exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"outputs/counted_{mode}_{timestamp}.mp4"
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        
        # Tracking state
        track_history = defaultdict(list)
        counted_ids = set()
        in_region_ids = set()
        in_count = 0
        out_count = 0
        
        print(f"\n🚀 Processing video...")
        print(f"   Output: {output_path}")
        print("-" * 50)
        
        frame_count = 0
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            
            frame_count += 1
            
            # Run tracking
            results = self.model.track(frame, persist=True, conf=self.confidence, verbose=False)
            
            if results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().numpy()
                confidences = results[0].boxes.conf.cpu().numpy()
                
                for box, track_id, conf in zip(boxes, track_ids, confidences):
                    x1, y1, x2, y2 = box
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(frame, f"ID:{track_id}", (int(x1), int(y1) - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    prev_pos = track_history[track_id][-1] if track_history[track_id] else None
                    curr_pos = (cx, cy)
                    track_history[track_id].append(curr_pos)
                    
                    if len(track_history[track_id]) > 30:
                        track_history[track_id].pop(0)
                    
                    if track_id not in counted_ids:
                        if mode == "horizontal":
                            crossing = self._check_line_crossing(prev_pos, curr_pos, line_pos, "horizontal")
                            if crossing == "in":
                                in_count += 1
                                counted_ids.add(track_id)
                            elif crossing == "out":
                                out_count += 1
                                counted_ids.add(track_id)
                        elif mode == "vertical":
                            crossing = self._check_line_crossing(prev_pos, curr_pos, line_pos, "vertical")
                            if crossing == "in":
                                in_count += 1
                                counted_ids.add(track_id)
                            elif crossing == "out":
                                out_count += 1
                                counted_ids.add(track_id)
                        else:
                            in_region = self._is_in_region(curr_pos, region_coords)
                            if in_region and track_id not in in_region_ids:
                                in_region_ids.add(track_id)
                                in_count += 1
                                counted_ids.add(track_id)
            
            frame = self._draw_overlay(frame, in_count, out_count, mode, w, h,
                                       line_position, region_config)
            
            writer.write(frame)
            
            if show:
                cv2.imshow("Potato Counter", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"   Progress: {progress:.1f}% | IN: {in_count} | OUT: {out_count}")
        
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        
        total = in_count + out_count
        
        print("\n" + "=" * 50)
        print("🥔 HASIL COUNTING")
        print("=" * 50)
        print(f"   📥 Masuk (IN)  : {in_count}")
        print(f"   📤 Keluar (OUT): {out_count}")
        print(f"   📊 TOTAL       : {total}")
        print(f"\n   💾 Video saved: {output_path}")
        print("=" * 50)
        
        return {'in_count': in_count, 'out_count': out_count, 'total': total, 'output_path': output_path}


def main():
    parser = argparse.ArgumentParser(
        description="🥔 Potato Counter - Menghitung kentang dengan AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python counter_v2.py --webcam                          # Webcam, horizontal line
  python counter_v2.py --webcam --mode vertical          # Webcam, vertical line  
  python counter_v2.py --webcam --mode region            # Webcam, region counting
  python counter_v2.py --video video.mp4                 # Video file
  python counter_v2.py --video video.mp4 --mode vertical --line 30
        """
    )
    
    parser.add_argument('--video', type=str, help='Path ke video file')
    parser.add_argument('--webcam', action='store_true', help='Gunakan webcam')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID')
    parser.add_argument('--model', type=str, default='models/best.pt', help='Path model')
    parser.add_argument('--mode', type=str, default='horizontal',
                       choices=['horizontal', 'vertical', 'region'],
                       help='Mode counting')
    parser.add_argument('--line', type=int, default=50, help='Posisi line 0-100%%')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--output', type=str, help='Path output video')
    parser.add_argument('--no-show', action='store_true', help='Tanpa preview')
    
    # Region config
    parser.add_argument('--region-x', type=int, default=30)
    parser.add_argument('--region-y', type=int, default=30)
    parser.add_argument('--region-w', type=int, default=40)
    parser.add_argument('--region-h', type=int, default=40)
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("🥔 POTATO COUNTER v2")
    print("   Powered by YOLOv11 + Object Tracking")
    print("=" * 50)
    
    region_config = {
        'x': args.region_x,
        'y': args.region_y,
        'width': args.region_w,
        'height': args.region_h
    }
    
    try:
        counter = PotatoCounter(model_path=args.model, confidence=args.conf)
        
        if args.video:
            counter.count_video(
                video_path=args.video,
                mode=args.mode,
                line_position=args.line,
                region_config=region_config,
                output_path=args.output,
                show=not args.no_show
            )
        else:
            counter.count_webcam(
                camera_id=args.camera,
                mode=args.mode,
                line_position=args.line,
                region_config=region_config,
                output_path=args.output
            )
            
    except FileNotFoundError as e:
        print(f"\n{e}")
        print("\n💡 Pastikan model 'best.pt' ada di folder 'models/'")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise


if __name__ == "__main__":
    main()