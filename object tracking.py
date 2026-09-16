import cv2
import numpy as np
import os

# ==========================================
# 1. SELECT IMAGE
# ==========================================

image_path = input("Enter the image path: ").strip()

# Remove quotes if user pastes a path like "C:\image.jpg"
image_path = image_path.strip('"').strip("'")

# Check if file exists
if not os.path.exists(image_path):
    print("ERROR: Image file not found!")
    print("Please check the image path.")
    exit()

# ==========================================
# 2. READ IMAGE
# ==========================================

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Could not read the image.")
    exit()

print("Image loaded successfully!")


# ==========================================
# 3. CONVERT BGR TO HSV
# ==========================================

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


# ==========================================
# 4. DEFINE RED COLOR RANGE
# ==========================================

# Lower red range
lower_red1 = np.array([0, 120, 70])
upper_red1 = np.array([10, 255, 255])

# Higher red range
lower_red2 = np.array([170, 120, 70])
upper_red2 = np.array([180, 255, 255])


# ==========================================
# 5. CREATE MASK
# ==========================================

mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

# Combine both red ranges
mask = mask1 + mask2


# ==========================================
# 6. REMOVE SMALL NOISE
# ==========================================

kernel = np.ones((5, 5), np.uint8)

mask = cv2.morphologyEx(
    mask,
    cv2.MORPH_OPEN,
    kernel
)

mask = cv2.morphologyEx(
    mask,
    cv2.MORPH_CLOSE,
    kernel
)


# ==========================================
# 7. FIND OBJECT CONTOURS
# ==========================================

contours, _ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)


# ==========================================
# 8. FIND THE LARGEST OBJECT
# ==========================================

if len(contours) == 0:

    print("No red object found.")

else:

    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    area = cv2.contourArea(largest_contour)

    print("Object area:", area)


    # Ignore very small objects
    if area > 500:

        # ==========================================
        # 9. CREATE BOUNDING BOX
        # ==========================================

        x, y, w, h = cv2.boundingRect(
            largest_contour
        )


        # ==========================================
        # 10. FIND CENTER
        # ==========================================

        center_x = x + w // 2
        center_y = y + h // 2


        # ==========================================
        # 11. DRAW RECTANGLE
        # ==========================================

        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )


        # ==========================================
        # 12. DRAW CENTER POINT
        # ==========================================

        cv2.circle(
            image,
            (center_x, center_y),
            8,
            (255, 0, 0),
            -1
        )


        # ==========================================
        # 13. DISPLAY INFORMATION
        # ==========================================

        text = f"Center: ({center_x}, {center_y})"

        cv2.putText(
            image,
            text,
            (x, y - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )


        print("Object detected!")
        print("X coordinate:", center_x)
        print("Y coordinate:", center_y)


    else:

        print("Object is too small.")


# ==========================================
# 14. SHOW RESULTS
# ==========================================

cv2.imshow("Object Tracking", image)
cv2.imshow("Color Mask", mask)


print()
print("Press Q to close the windows.")

while True:

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# ==========================================
# 15. CLOSE WINDOWS
# ==========================================

cv2.destroyAllWindows()
