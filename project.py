import cv2
import numpy as np
import os

def analyze_and_save_dice(image_path, output_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Skipping: Could not load image at {image_path}")
        return
    
    # --- 1. Resize (210x210 dice become ~52x52) ---
    scale_percent = 25 
    width = int(img.shape[1] * scale_percent / 100)
    height = int(img.shape[0] * scale_percent / 100)
    dim = (width, height)
    img = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- 2. Detect the Dice Bodies (Otsu's Method) ---
    blurred_dice = cv2.GaussianBlur(gray, (7, 7), 0)
    
    # Otsu's method automatically calculates the perfect threshold for the lighting
    _, dice_thresh = cv2.threshold(blurred_dice, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dice_contours, _ = cv2.findContours(dice_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_dice_contours = []
    total_dice_area = 0
    dice_mask = np.zeros_like(gray)
    
    for cnt in dice_contours:
        area = cv2.contourArea(cnt)
        # Safely ignore dust. A 52x52 die is ~2700 area, so 1000 is a safe minimum.
        if area > 1000: 
            valid_dice_contours.append(cnt)
            total_dice_area += area
            # Draw this valid contour onto our mask
            cv2.drawContours(dice_mask, [cnt], -1, 255, -1)

    # NEW: Calculate number of dice by dividing total area by the expected area of one die
    # This perfectly solves the "touching dice" problem!
    EXPECTED_SINGLE_DIE_AREA = 2500 
    if total_dice_area > 0:
        num_dice = max(1, round(total_dice_area / EXPECTED_SINGLE_DIE_AREA))
    else:
        num_dice = 0

    # --- 3. Detect the Pips (Adaptive Thresholding) ---
    blurred_pips = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Adaptive thresholding ignores global shadows and finds local dark spots
    # 27 is the neighborhood size (must be odd), 15 is the contrast sensitivity
    dark_regions = cv2.adaptiveThreshold(
        blurred_pips, 255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 
        27, 15
    )

    # Isolate pips so we don't accidentally count dark background noise
    isolated_pips = cv2.bitwise_and(dark_regions, dark_regions, mask=dice_mask)
    pip_contours, _ = cv2.findContours(isolated_pips, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    valid_pips = 0
    for cnt in pip_contours:
        area = cv2.contourArea(cnt)
        
        # Pips on a 52x52 die will be roughly 10-15 pixels wide (Area: ~75 to ~175)
        if 20 < area < 400: 
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0: continue
                
            circularity = 4 * np.pi * (area / (perimeter * perimeter))
            
            # Lowered slightly to 0.45 because pixels blur into slight squares at this resolution
            if circularity > 0.45: 
                valid_pips += 1
                (x, y), radius = cv2.minEnclosingCircle(cnt)
                cv2.circle(img, (int(x), int(y)), int(radius), (0, 0, 255), 2)

    # Draw green outlines around the detected dice clusters
    cv2.drawContours(img, valid_dice_contours, -1, (0, 255, 0), 2)

    # --- 4. Output Text ---
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, f"Total Points: {valid_pips}", (15, height - 20), font, 0.8, (0, 255, 255), 2)
    cv2.putText(img, f"Number of Dice: {num_dice}", (15, height - 50), font, 0.8, (0, 255, 255), 2)

    cv2.imwrite(output_path, img)
    print(f"Processed: {image_path} -> Dice: {num_dice}, Pips: {valid_pips}")


# ==========================================
# BATCH PROCESSING
# ==========================================

input_folder = "photos"
output_folder = "classified"

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

print("Starting batch processing...")

for i in range(1, 101):
    filename = f"{i}.jpg"
    in_path = os.path.join(input_folder, filename)
    out_path = os.path.join(output_folder, filename)
    
    if os.path.exists(in_path):
        analyze_and_save_dice(in_path, out_path)

print("Done!")