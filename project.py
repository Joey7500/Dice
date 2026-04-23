import cv2
import numpy as np

  # Replace with your actual image path
def analyze_dice_scene(image_path):
    # 1. Load image and preprocess
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image at {image_path}")
        return
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. Detect the Dice
    # Threshold: Values above 100 become white (255), rest become black (0)
    # This separates the white dice from the black background.
    _, dice_thresh = cv2.threshold(blurred, 100, 255, cv2.THRESH_BINARY)

    # Find external outlines to map the dice bodies
    dice_contours, _ = cv2.findContours(dice_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_dice_contours = []
    for cnt in dice_contours:
        area = cv2.contourArea(cnt)
        # Filter out random small bright noise in the background
        # Note: You may need to adjust this '500' based on your image resolution
        if area > 500: 
            valid_dice_contours.append(cnt)

    num_dice = len(valid_dice_contours)

    # 3. Detect the Pips (Spots)
    # Inverted Threshold: Dark values (below 150) become white, rest black.
    # This turns our black pips into white blobs so we can count them.
    _, dark_regions = cv2.threshold(blurred, 150, 255, cv2.THRESH_BINARY_INV)

    # Create a mask of the dice bodies to isolate our search area
    dice_mask = np.zeros_like(gray)
    cv2.drawContours(dice_mask, valid_dice_contours, -1, 255, -1)

    # Isolate pips by applying the mask (hides the black background, which also inverted to white)
    isolated_pips = cv2.bitwise_and(dark_regions, dark_regions, mask=dice_mask)

    # Find contours of the isolated pips
    pip_contours, _ = cv2.findContours(isolated_pips, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    valid_pips = 0
    for cnt in pip_contours:
        area = cv2.contourArea(cnt)
        
        # Filter 1: Area size (ignores tiny specs of dust or massive shadows)
        # Adjust these bounds based on how close your camera is to the dice
        if 20 < area < 500: 
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0: continue
                
            # Filter 2: Circularity 
            circularity = 4 * np.pi * (area / (perimeter * perimeter))
            
            # Pips are circular, so we only count blobs with a high circularity score
            if circularity > 0.5: 
                valid_pips += 1
                
                # Draw a red circle around detected pips for visual verification
                (x, y), radius = cv2.minEnclosingCircle(cnt)
                cv2.circle(img, (int(x), int(y)), int(radius), (0, 0, 255), 2)

    # Draw green outlines around the detected dice
    cv2.drawContours(img, valid_dice_contours, -1, (0, 255, 0), 2)

    # 4. Output Results
    print("-" * 30)
    print(f"Number of Dice detected: {num_dice}")
    print(f"Total Sum of Pips:       {valid_pips}")
    print("-" * 30)

    # Display the final image
    cv2.imshow("Dice Analysis", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


analyze_dice_scene("dice.jpg")
# Example usage:
# analyze_dice_scene("path_to_your_dice_image.jpg")