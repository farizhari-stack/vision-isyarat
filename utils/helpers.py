"""
Utility Helper Functions
"""

import cv2
import numpy as np
import time


def draw_text_with_background(frame, text, position, font_scale=0.7, 
                               color=(255, 255, 255), bg_color=(0, 0, 0),
                               thickness=2, padding=5):
    """
    Menggambar teks dengan background
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    x, y = position
    
    # Draw background rectangle
    cv2.rectangle(frame, 
                  (x - padding, y - text_height - padding),
                  (x + text_width + padding, y + baseline + padding),
                  bg_color, -1)
    
    # Draw text
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness)
    
    return frame


def draw_info_panel(frame, info_dict, start_y=30, x_padding=10):
    """
    Menggambar panel informasi di kiri atas
    """
    y = start_y
    
    for key, value in info_dict.items():
        text = f"{key}: {value}"
        draw_text_with_background(frame, text, (x_padding, y))
        y += 35
    
    return frame


def calculate_fps(prev_time):
    """
    Menghitung FPS
    """
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
    return int(fps), current_time

# --- FUTURE UI HELPERS ---

def draw_transparent_rect(frame, x, y, w, h, color, alpha=0.5):
    """Draw a transparent rectangle"""
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    return frame

def draw_futuristic_hud(frame):
    """Draw Sci-Fi HUD overlay"""
    h, w = frame.shape[:2]
    color = (0, 255, 255) # Cyan
    
    # Corner brackets
    l = 40 # length of bracket
    t = 2  # thickness
    
    # Top Left
    cv2.line(frame, (10, 10), (10+l, 10), color, t)
    cv2.line(frame, (10, 10), (10, 10+l), color, t)
    
    # Top Right
    cv2.line(frame, (w-10, 10), (w-10-l, 10), color, t)
    cv2.line(frame, (w-10, 10), (w-10, 10+l), color, t)
    
    # Bottom Left
    cv2.line(frame, (10, h-10), (10+l, h-10), color, t)
    cv2.line(frame, (10, h-10), (10, h-10-l), color, t)
    
    # Bottom Right
    cv2.line(frame, (w-10, h-10), (w-10-l, h-10), color, t)
    cv2.line(frame, (w-10, h-10), (w-10, h-10-l), color, t)
    
    # Center crosshair (subtle)
    cx, cy = w//2, h//2
    cv2.line(frame, (cx-10, cy), (cx+10, cy), (255, 255, 255), 1)
    cv2.line(frame, (cx, cy-10), (cx, cy+10), (255, 255, 255), 1)
    
    return frame

def draw_neon_rect(frame, x, y, w, h, color=(0, 255, 0), thickness=2):
    """Draw a rectangle with glow effect"""
    # Main rect
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, thickness)
    # Glow (thicker, lower alpha - simulated by separate drawing if using addWeighted, 
    # but here just drawing a thick faded line is hard without layers.
    # Simple fake glow: draw thicker line with lower intensity color?)
    
    # Better: Blur? Too slow.
    # Simple outline
    cv2.rectangle(frame, (x-2, y-2), (x+w+4, y+h+4), (255, 255, 255), 1)
    return frame

def draw_neon_text(frame, text, x, y, color=(0, 255, 255), scale=1.0, thickness=2):
    """Draw text with shadow/glow"""
    # Shadow
    cv2.putText(frame, text, (x+2, y+2), cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thickness+2)
    # Glow/Main
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)
    return frame

def draw_canvas_path(frame, points, color=(0, 255, 255), thickness=4):
    """Draw smooth path for Air Canvas"""
    if len(points) < 2: return frame
    
    # Draw logic: connect points with lines
    # To make it cool: "Neon Tube" effect
    # 1. Thick dark/colored halo
    # 2. Thin bright core
    
    # Convert deque/list to array for polylines if needed, or just iterate
    pts = np.array(points, np.int32)
    pts = pts.reshape((-1, 1, 2))
    
    # Halo/Glow
    cv2.polylines(frame, [pts], False, color, thickness + 4) # Outer glow
    # Core
    cv2.polylines(frame, [pts], False, (255, 255, 255), thickness) # Inner core white
    
    return frame
