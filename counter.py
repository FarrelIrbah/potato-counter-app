"""
🥔 POTATO COUNTER - Video & Webcam Counting Script
Menghitung kentang yang melewati counting line/region

Author: Farrel
Project: Computer Vision - Potato Counter
"""

from ultralytics import YOLO, solutions
import cv2
import numpy as np
import os
from datetime import datetime
import argparse


class PotatoCounter:
    """
    Class untuk menghitung kentang menggunakan YOLOv11 + Object Tracking
    Mendukung: Horizontal Line, Vertical Line, dan Region (Rectangle)
    """
    
    def __init__(self, model_path="models/best.pt"):
        """
        Initialize Potato Counter
        
        Args:
            model_path: Path ke model YOLO (.pt file)
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ Model tidak ditemukan: {model_path}")
        
        self.model_path = model_path
        self.model = YOLO(model_path)
        print(f"✅ Model loaded: {model_path}")
        print(f"   Classes: {self.model.names}")
    
    
    def count_video(self, video_path, mode="horizontal", line_position=50, 
                    region_config=None, output_path=None, show=True):
        """
        Menghitung kentang dari video file
        
        Args:
            video_path: Path ke video file
            mode: "horizontal", "vertical", atau "region"
            line_position: Posisi line (0-100%)
            region_config: Dict {x, y, width, height} untuk mode region (dalam %)
            output_path: Path untuk menyimpan video hasil
            show: Tampilkan preview window
        
        Returns:
            dict: Hasil counting
        """
        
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
        
        # Setup counting region based on mode
        if mode == "horizontal":
            line_y = int(h * line_position / 100)
            region_points = [(0, line_y), (w, line_y)]
            print(f"   Horizontal Line: Y = {line_y} ({line_position}%)")
        elif mode == "vertical":
            line_x = int(w * line_position / 100)
            region_points = [(line_x, 0), (line_x, h)]
            print(f"   Vertical Line: X = {line_x} ({line_position}%)")
        elif mode == "region":
            if region_config is None:
                region_config = {'x': 30, 'y': 30, 'width': 40, 'height': 40}
            x1 = int(w * region_config['x'] / 100)
            y1 = int(h * region_config['y'] / 100)
            x2 = x1 + int(w * region_config['width'] / 100)
            y2 = y1 + int(h * region_config['height'] / 100)
            region_points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            print(f"   Region: ({x1},{y1}) to ({x2},{y2})")
        else:
            raise ValueError(f"Mode tidak valid: {mode}")
        
        # Setup output
        if output_path is None:
            os.makedirs("outputs", exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"outputs/counted_{mode}_{timestamp}.mp4"
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        
        # Initialize counter
        counter = solutions.ObjectCounter(
            show=False,
            region=region_points,
            model=self.model_path,
            line_width=2,
        )
        
        print(f"\n🚀 Processing video...")
        print(f"   Output: {output_path}")
        print(f"   Tekan 'q' untuk stop")
        print("-" * 50)
        
        frame_count = 0
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            
            frame_count += 1
            processed_frame = counter.count(frame)
            
            # Draw overlay based on mode
            processed_frame = self._draw_overlay(
                processed_frame, mode, counter.in_count, counter.out_count,
                w, h, line_position, region_config, frame_count, total_frames
            )
            
            writer.write(processed_frame)
            
            if show:
                cv2.imshow("Potato Counter", processed_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n⏹️ Stopped by user")
                    break
            
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"   Progress: {progress:.1f}% | IN: {counter.in_count} | OUT: {counter.out_count}")
        
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        
        total = counter.in_count + counter.out_count
        
        print("\n" + "=" * 50)
        print("🥔 HASIL COUNTING")
        print("=" * 50)
        print(f"   Mode: {mode}")
        print(f"   📥 Masuk (IN)  : {counter.in_count}")
        print(f"   📤 Keluar (OUT): {counter.out_count}")
        print(f"   📊 TOTAL       : {total}")
        print(f"\n   💾 Video saved: {output_path}")
        print("=" * 50)
        
        return {
            'in_count': counter.in_count,
            'out_count': counter.out_count,
            'total': total,
            'output_path': output_path
        }
    
    
    def count_webcam(self, camera_id=0, mode="horizontal", line_position=50,
                     region_config=None, output_path=None):
        """
        Real-time counting menggunakan webcam
        """
        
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
        
        # Setup region
        if mode == "horizontal":
            line_y = int(h * line_position / 100)
            region_points = [(0, line_y), (w, line_y)]
        elif mode == "vertical":
            line_x = int(w * line_position / 100)
            region_points = [(line_x, 0), (line_x, h)]
        elif mode == "region":
            if region_config is None:
                region_config = {'x': 30, 'y': 30, 'width': 40, 'height': 40}
            x1 = int(w * region_config['x'] / 100)
            y1 = int(h * region_config['y'] / 100)
            x2 = x1 + int(w * region_config['width'] / 100)
            y2 = y1 + int(h * region_config['height'] / 100)
            region_points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        
        writer = None
        if output_path:
            os.makedirs(os.path.dirname(output_path) or "outputs", exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        
        counter = solutions.ObjectCounter(
            show=False,
            region=region_points,
            model=self.model_path,
            line_width=2,
        )
        
        print(f"\n🚀 Webcam counting aktif!")
        print("   Tekan 'q' untuk keluar")
        print("   Tekan 's' untuk screenshot")
        print("   Tekan 'r' untuk reset counter")
        print("   Tekan 'm' untuk ganti mode")
        print("-" * 50)
        
        frame_count = 0
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            
            frame_count += 1
            processed_frame = counter.count(frame)
            
            # Draw overlay
            processed_frame = self._draw_overlay(
                processed_frame, mode, counter.in_count, counter.out_count,
                w, h, line_position, region_config, frame_count, 0
            )
            
            # Live indicator
            cv2.putText(processed_frame, "LIVE", (w - 70, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.circle(processed_frame, (w - 85, 25), 8, (0, 0, 255), -1)
            
            if writer:
                writer.write(processed_frame)
            
            cv2.imshow("Potato Counter - Webcam", processed_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                screenshot_path = f"outputs/screenshot_{datetime.now().strftime('%H%M%S')}.jpg"
                os.makedirs("outputs", exist_ok=True)
                cv2.imwrite(screenshot_path, processed_frame)
                print(f"📸 Screenshot: {screenshot_path}")
            elif key == ord('r'):
                counter.in_count = 0
                counter.out_count = 0
                print("🔄 Counter reset!")
        
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        total = counter.in_count + counter.out_count
        print(f"\n🥔 Final: IN={counter.in_count} | OUT={counter.out_count} | TOTAL={total}")
        
        return {'in_count': counter.in_count, 'out_count': counter.out_count, 'total': total}
    
    
    def _draw_overlay(self, frame, mode, in_count, out_count, w, h, 
                      line_position, region_config, current_frame, total_frames):
        """Draw counting overlay on frame"""
        
        # Draw counting line/region
        if mode == "horizontal":
            line_y = int(h * line_position / 100)
            cv2.line(frame, (0, line_y), (w, line_y), (255, 0, 255), 3)
            cv2.putText(frame, "COUNTING LINE", (10, line_y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        elif mode == "vertical":
            line_x = int(w * line_position / 100)
            cv2.line(frame, (line_x, 0), (line_x, h), (255, 0, 255), 3)
            cv2.putText(frame, "LINE", (line_x + 5, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        elif mode == "region" and region_config:
            x1 = int(w * region_config['x'] / 100)
            y1 = int(h * region_config['y'] / 100)
            x2 = x1 + int(w * region_config['width'] / 100)
            y2 = y1 + int(h * region_config['height'] / 100)
            
            overlay = frame.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 255), -1)
            cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
            cv2.putText(frame, "COUNTING REGION", (x1 + 5, y1 + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Info panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (200, 140), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        cv2.putText(frame, "POTATO COUNTER", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, f"Mode: {mode}", (20, 55),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.putText(frame, f"IN:  {in_count}", (20, 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.putText(frame, f"OUT: {out_count}", (20, 105),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
        cv2.putText(frame, f"TOTAL: {in_count + out_count}", (20, 130),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Progress bar (for video)
        if total_frames > 0:
            progress = current_frame / total_frames
            bar_width = w - 40
            cv2.rectangle(frame, (20, h - 30), (20 + bar_width, h - 20), (50, 50, 50), -1)
            cv2.rectangle(frame, (20, h - 30), (20 + int(bar_width * progress), h - 20), (0, 255, 0), -1)
        
        return frame


def main():
    parser = argparse.ArgumentParser(
        description="🥔 Potato Counter - Menghitung kentang dengan AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python counter.py --webcam                          # Webcam, horizontal line
  python counter.py --webcam --mode vertical          # Webcam, vertical line
  python counter.py --webcam --mode region            # Webcam, region counting
  python counter.py --video video.mp4                 # Video, horizontal line
  python counter.py --video video.mp4 --mode vertical --line 30   # Video, vertical at 30%
  python counter.py --video video.mp4 --mode region   # Video, region counting
        """
    )
    
    parser.add_argument('--video', type=str, help='Path ke video file')
    parser.add_argument('--webcam', action='store_true', help='Gunakan webcam')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID')
    parser.add_argument('--model', type=str, default='models/best.pt', help='Path model')
    parser.add_argument('--mode', type=str, default='horizontal', 
                       choices=['horizontal', 'vertical', 'region'],
                       help='Mode counting: horizontal, vertical, atau region')
    parser.add_argument('--line', type=int, default=50, help='Posisi line 0-100%%')
    parser.add_argument('--output', type=str, help='Path output video')
    parser.add_argument('--no-show', action='store_true', help='Tanpa preview')
    
    # Region config
    parser.add_argument('--region-x', type=int, default=30, help='Region X position %%')
    parser.add_argument('--region-y', type=int, default=30, help='Region Y position %%')
    parser.add_argument('--region-w', type=int, default=40, help='Region width %%')
    parser.add_argument('--region-h', type=int, default=40, help='Region height %%')
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("🥔 POTATO COUNTER")
    print("   Powered by YOLOv11 + Object Tracking")
    print("=" * 50)
    
    region_config = {
        'x': args.region_x,
        'y': args.region_y,
        'width': args.region_w,
        'height': args.region_h
    }
    
    try:
        counter = PotatoCounter(model_path=args.model)
        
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
