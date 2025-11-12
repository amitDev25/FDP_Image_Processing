import cv2
import sys

def is_image_blurry(image, threshold=100):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var < threshold

def main(image_path, status_file):
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Unable to read image.")
        return

    with open(status_file, 'w') as file:
        if is_image_blurry(image):
            file.write("blur image")  # the image is blurry
        else:
            file.write("sharp image (not blur) ")  # the image is not blurry

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python blur_detection.py <image_path> <status_file>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
