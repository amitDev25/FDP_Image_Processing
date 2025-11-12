import cv2
import numpy as np
import os
import sys

def calculate_shift(image1_path, image2_path):
    # Read images as grayscale
    image1 = cv2.imread(image1_path, cv2.IMREAD_GRAYSCALE)
    image2 = cv2.imread(image2_path, cv2.IMREAD_GRAYSCALE)
    
    if image1 is None:
        raise ValueError(f"Error loading image: {image1_path}")
    if image2 is None:
        raise ValueError(f"Error loading image: {image2_path}")
    
    h, w = image1.shape
    
    # Apply Hanning window to reduce edge effects
    window = np.outer(np.hanning(h), np.hanning(w))
    image1_windowed = image1 * window
    image2_windowed = image2 * window
    
    # Compute FFTs
    fft1 = np.fft.fft2(image1_windowed)
    fft2 = np.fft.fft2(image2_windowed)
    
    # Compute cross-power spectrum
    cross_power = (fft1 * np.conj(fft2)) / (np.abs(fft1 * np.conj(fft2)) + 1e-10)
    phase_correlation = np.fft.ifft2(cross_power)
    
    # Shift to center and find peak
    phase_correlation = np.fft.fftshift(np.abs(phase_correlation))
    y_peak, x_peak = np.unravel_index(np.argmax(phase_correlation), phase_correlation.shape)
    
    # Calculate shifts relative to center
    center_y = h // 2
    center_x = w // 2
    shift_x = x_peak - center_x
    shift_y = y_peak - center_y
    
    return (shift_x, shift_y)

def process_images(image1_path, image2_path, output_file):
    try:
        # Delete existing output file if it exists
        if os.path.exists(output_file):
            os.remove(output_file)
        
        shift_x, shift_y = calculate_shift(image1_path, image2_path)
        print(f"Shift X: {shift_x}, Shift Y: {shift_y}")
        
        with open(output_file, "w") as f:
            f.write(f"{shift_x},{shift_y}\n")
    except ValueError as e:
        print(e)
        sys.exit(1)

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python script.py <image1_path> <image2_path> <output_file>")
        sys.exit(1)
    
    image1_path = sys.argv[1]
    image2_path = sys.argv[2]
    output_file = sys.argv[3]
    
    if not os.path.exists(image1_path):
        print(f"Error: File not found - {image1_path}")
        sys.exit(1)
    if not os.path.exists(image2_path):
        print(f"Error: File not found - {image2_path}")
        sys.exit(1)
    
    process_images(image1_path, image2_path, output_file)
