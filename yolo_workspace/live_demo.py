import cv2
import numpy as np
import time
from ultralytics import YOLO

# --- CONFIGURATION ---
# Pointing to your absolute best model
MODEL_PATH = "/Users/hema/Documents/shakthe project/dataset/runs/classify/student_attention/hho_optimized_run/weights/best.pt"

print("Loading HHO-Optimized YOLOv8 Edge Model...")
model = YOLO(MODEL_PATH)

# Initialize Mac Webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not access the webcam. Please check Mac Privacy & Security settings.")
    exit()

# --- APP STATE VARIABLES ---
state = "VIEWFINDER"  # States: VIEWFINDER -> LOADING -> RESULT
captured_frame = None
loading_start_time = 0
pred_class = ""
pred_conf = 0.0

# --- STYLING COLORS (BGR format) ---
COLOR_FOCUSED = (0, 255, 0)       # Neon Green
COLOR_DISTRACTED = (0, 0, 255)    # Neon Red
COLOR_UI_TEXT = (255, 255, 255)   # White
COLOR_BG_OVERLAY = (0, 0, 0)      # Black

# Create a nice window
window_name = "CVIP Demo: Real-Time Attention Analysis (HHO-YOLOv8)"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

def draw_text_centered(img, text, y_pos, font_scale, thickness, color):
    font = cv2.FONT_HERSHEY_DUPLEX
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    text_x = (img.shape[1] - text_size[0]) // 2
    cv2.putText(img, text, (text_x, y_pos), font, font_scale, color, thickness, cv2.LINE_AA)

print("Starting Live Demo UI... Press SPACE to take a picture, Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret: 
        break

    # Flip the frame so it acts like a mirror
    frame = cv2.flip(frame, 1)
    display_frame = frame.copy()
    h, w = display_frame.shape[:2]

    # ==========================================
    # STATE 1: THE VIEWFINDER
    # ==========================================
    if state == "VIEWFINDER":
        # Draw camera corners for a "tech" look
        length = 40
        thick = 3
        cv2.line(display_frame, (20, 20), (20+length, 20), COLOR_UI_TEXT, thick)
        cv2.line(display_frame, (20, 20), (20, 20+length), COLOR_UI_TEXT, thick)
        cv2.line(display_frame, (w-20, 20), (w-20-length, 20), COLOR_UI_TEXT, thick)
        cv2.line(display_frame, (w-20, 20), (w-20, 20+length), COLOR_UI_TEXT, thick)
        cv2.line(display_frame, (20, h-20), (20+length, h-20), COLOR_UI_TEXT, thick)
        cv2.line(display_frame, (20, h-20), (20, h-20-length), COLOR_UI_TEXT, thick)
        cv2.line(display_frame, (w-20, h-20), (w-20-length, h-20), COLOR_UI_TEXT, thick)
        cv2.line(display_frame, (w-20, h-20), (w-20, h-20-length), COLOR_UI_TEXT, thick)

        # Bottom Instructions
        cv2.rectangle(display_frame, (0, h-50), (w, h), COLOR_BG_OVERLAY, -1)
        draw_text_centered(display_frame, "[SPACE] Capture Image   |   [Q] Quit", h-15, 0.7, 1, COLOR_UI_TEXT)

    # ==========================================
    # STATE 2: THE FAKE LOADING SCREEN
    # ==========================================
    elif state == "LOADING":
        # Blur the background
        display_frame = cv2.GaussianBlur(captured_frame, (35, 35), 0)
        
        # Dark overlay
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), COLOR_BG_OVERLAY, -1)
        cv2.addWeighted(overlay, 0.6, display_frame, 0.4, 0, display_frame)

        draw_text_centered(display_frame, "EXTRACTING SPATIAL FEATURES...", h//2 - 20, 1.0, 2, COLOR_UI_TEXT)
        draw_text_centered(display_frame, "Applying HHO Weights...", h//2 + 30, 0.7, 1, (200, 200, 200))

        # We add a 1.2 second dramatic delay so the panel can read the text
        if time.time() - loading_start_time > 1.2:
            # The actual inference happens here (takes ~14ms)
            # We convert from BGR (OpenCV) to RGB (YOLO) for accurate colors
            rgb_frame = cv2.cvtColor(captured_frame, cv2.COLOR_BGR2RGB)
            results = model(rgb_frame, verbose=False)
            
            for r in results:
                top_class_idx = r.probs.top1
                pred_conf = r.probs.top1conf.item() * 100
                pred_class = r.names[top_class_idx].upper()
            
            state = "RESULT"

    # ==========================================
    # STATE 3: THE RESULT
    # ==========================================
    elif state == "RESULT":
        display_frame = captured_frame.copy()
        
        # Determine theme color based on prediction
        theme_color = COLOR_FOCUSED if pred_class == "FOCUSED" else COLOR_DISTRACTED

        # Draw a sleek semi-transparent results box
        overlay = display_frame.copy()
        box_h = 160
        cv2.rectangle(overlay, (0, h - box_h), (w, h), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.85, display_frame, 0.15, 0, display_frame)

        # Draw colored accent line on top of the box
        cv2.line(display_frame, (0, h - box_h), (w, h - box_h), theme_color, 4)

        # Draw text
        draw_text_centered(display_frame, f"STATUS: {pred_class}", h - box_h + 50, 1.5, 3, theme_color)
        draw_text_centered(display_frame, f"AI Confidence: {pred_conf:.1f}%", h - box_h + 90, 0.8, 1, COLOR_UI_TEXT)
        draw_text_centered(display_frame, "[SPACE] Try Again   |   [Q] Quit", h - 20, 0.6, 1, (150, 150, 150))

    # Show the app
    cv2.imshow(window_name, display_frame)

    # --- KEYBOARD CONTROLS ---
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):  # Press Q to quit
        break
    elif key == 32:      # Press SPACE key
        if state == "VIEWFINDER":
            captured_frame = frame.copy()
            loading_start_time = time.time()
            state = "LOADING"
        elif state == "RESULT":
            state = "VIEWFINDER"

cap.release()
cv2.destroyAllWindows()