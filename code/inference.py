import cv2
from ultralytics import YOLO
import csv
import os
import glob
import numpy as np
import pandas as pd # Make sure to pip install pandas

# --- CONFIGURATION ---
MODEL_PATH = "best.pt"             
INPUT_FOLDER = "25_nov_2025"      
OUTPUT_FOLDER = "submission_output_interpolated"

def interpolate_trajectory(trajectory_data):
    """
    Fills in missing frames using Linear Interpolation.
    trajectory_data: List of [frame_idx, x, y, visible]
    """
    # Convert to DataFrame for easy math
    df = pd.DataFrame(trajectory_data, columns=['frame', 'x', 'y', 'visible'])
    
    # Set 'frame' as index to identify gaps
    df = df.set_index('frame')
    
    # Reindex to include ALL frames (0 to max_frame)
    # Handle empty dataframe edge case
    if df.empty:
        return []

    max_frame = df.index.max()
    all_frames = range(0, max_frame + 1)
    df = df.reindex(all_frames)
    
    # Mark invisible/missing points as NaN (Not a Number)
    # If visible is 0 or NaN, set x/y to NaN so we can interpolate
    mask = (df['visible'] == 0) | (df['visible'].isna())
    df.loc[mask, ['x', 'y']] = np.nan
    
    # Interpolate (fill gaps linearly)
    # limit=10 means "if gap is bigger than 10 frames, don't guess (it's too risky)"
    df[['x', 'y']] = df[['x', 'y']].interpolate(method='linear', limit=10, limit_direction='both')
    
    # Fill remaining NaNs with -1 (meaning truly lost)
    df.fillna(-1, inplace=True)
    
    # Mark interpolated frames as "visible" for the video drawing
    df['visible'] = df.apply(lambda row: 1 if row['x'] != -1 else 0, axis=1)
    
    return df.reset_index().values.tolist()

def process_video_smart(video_path, model, output_dir):
    filename = os.path.basename(video_path)
    name_no_ext = os.path.splitext(filename)[0]
    
    save_video_path = os.path.join(output_dir, f"tracked_{name_no_ext}.mp4")
    save_csv_path = os.path.join(output_dir, f"{name_no_ext}.csv")
    
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # PHASE 1: GATHER RAW DETECTIONS
    print(f"  Scanning {filename}...")
    raw_data = [] # Stores [frame_idx, x, y, visible]
    
    frame_idx = 0
    last_pos = None
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # Ultra-Permissive Inference
        # conf=0.10: Catch everything
        results = model.predict(frame, conf=0.10, verbose=False)
        
        bx, by, visible = -1, -1, 0
        
        if len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            
            # GREEDY TRACKING 2.0
            # If we lost the ball, look EVERYWHERE. 
            # If we had the ball, look near it (but allow HUGE jumps for hits)
            selected_box = None
            
            if last_pos is None:
                # No history: Take most confident
                selected_box = boxes[0]
            else:
                last_x, last_y = last_pos
                min_dist = 9999
                
                for box in boxes:
                    x1, y1, x2, y2 = box
                    cx, cy = (x1+x2)/2, (y1+y2)/2
                    dist = np.sqrt((cx - last_x)**2 + (cy - last_y)**2)
                    
                    # SPEED LIMIT INCREASED: 500px (Allows fast shots)
                    if dist < 500 and dist < min_dist:
                        min_dist = dist
                        selected_box = box
                
                # If nothing close, reset (maybe ball went out of frame)
                # But if detection exists and it's huge jump, maybe it IS the shot?
                # Fallback: If no close match, verify if most confident is plausible
                if selected_box is None and len(boxes) > 0:
                    # Is it small enough?
                    b = boxes[0]
                    area = (b[2]-b[0])*(b[3]-b[1])
                    if area < (width * height * 0.05):
                         selected_box = b
            
            if selected_box is not None:
                x1, y1, x2, y2 = selected_box
                area = (x2-x1)*(y2-y1)
                
                # Reject Players (Giants)
                if area < (width * height * 0.10):
                    bx = int((x1 + x2) / 2)
                    by = int((y1 + y2) / 2)
                    visible = 1
                    last_pos = (bx, by)
        raw_data.append([frame_idx, bx, by, visible])
        frame_idx += 1
    
    cap.release()
    
    # PHASE 2: INTERPOLATION (The Magic)
    print("  Refining trajectory...")
    refined_data = interpolate_trajectory(raw_data)
    
    # PHASE 3: DRAWING & SAVING
    # We must reopen the video to draw on it
    cap = cv2.VideoCapture(video_path)
    out = cv2.VideoWriter(save_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    # Prepare CSV Writer
    f = open(save_csv_path, 'w', newline='')
    writer = csv.writer(f)
    writer.writerow(['frame_index', 'x_centroid', 'y_centroid', 'visibility_flag'])
    
    draw_idx = 0
    trajectory_points = []
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # Get interpolated data for this frame
        if draw_idx < len(refined_data):
            row = refined_data[draw_idx]
            # row is [frame, x, y, visible]
            
            bx, by = int(row[1]), int(row[2])
            visible = int(row[3])
            
            if visible == 1 and bx != -1:
                trajectory_points.append((bx, by))
                
                # Draw Ball (Cyan for interpolated/tracked)
                cv2.circle(frame, (bx, by), 6, (255, 255, 0), -1)
                cv2.circle(frame, (bx, by), 8, (0, 0, 0), 1)
        # Draw Full Trajectory
        if len(trajectory_points) > 1:
            for i in range(1, len(trajectory_points)):
                # Logic: Only draw if points are close (ignore cut scenes)
                p1 = trajectory_points[i-1]
                p2 = trajectory_points[i]
                dist = np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)
                
                if dist < 500: # Consistent with our jump limit
                    cv2.line(frame, p1, p2, (0, 0, 255), 2)
        else:
             # If we have nothing to draw (empty refined data or just started), default to -1
             bx, by, visible = -1, -1, 0
        
        # Save Frame & CSV
        writer.writerow([draw_idx, bx if visible else -1, by if visible else -1, visible])
        out.write(frame)
        draw_idx += 1

    out.release()
    cap.release()
    f.close()
    print(f"  Done: {save_video_path}")

# --- EXECUTION ---
if __name__ == "__main__":
    if not os.path.exists(OUTPUT_FOLDER): os.makedirs(OUTPUT_FOLDER)
    
    print(f"Loading Model: {MODEL_PATH}...")
    try:
        model = YOLO(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Make sure 'best.pt' is in the current directory.")
        exit()
    
    # Find all video types
    extensions = ['*.mp4', '*.mov', '*.avi']
    videos = []
    for ext in extensions:
        videos.extend(glob.glob(os.path.join(INPUT_FOLDER, ext)))
    
    print(f"Found {len(videos)} videos. Starting batch process...")
    
    for v in videos:
        try:
            process_video_smart(v, model, OUTPUT_FOLDER)
        except Exception as e:
            print(f"Failed to process {v}: {e}")
    
    print("\nALL DONE! Check the 'submission_output_interpolated' folder.")

