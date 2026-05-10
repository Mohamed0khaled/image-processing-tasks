"""
Spot the Difference Detection - Detects visual differences between two image halves
"""

import cv2
import numpy as np
import os
from pathlib import Path


class DifferenceDetector:
    
    def __init__(self, input_image_path, output_dir="outputs/task1"):
        self.input_path = input_image_path
        self.output_dir = output_dir
        self.image = None
        self.gray_left = None
        self.gray_right = None
        self.difference = None
        self.blurred = None
        self.threshold = None
        self.contours = None
        self.differences_count = 0
        
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
    
    def load_image(self):
        print("Loading image...")
        self.image = cv2.imread(self.input_path)
        
        if self.image is None:
            raise ValueError(f"Could not load image from {self.input_path}")
        
        print(f"  Shape: {self.image.shape}")
        return self.image
    
    def split_halves(self):
        print("Splitting image into left and right halves...")
        height, width = self.image.shape[:2]
        mid = width // 2
        
        left_half = self.image[:, :mid]
        right_half = self.image[:, mid:]
        
        print(f"  Left: {left_half.shape}, Right: {right_half.shape}")
        
        cv2.imwrite(os.path.join(self.output_dir, "01_left_half.jpg"), left_half)
        cv2.imwrite(os.path.join(self.output_dir, "02_right_half.jpg"), right_half)
        
        return left_half, right_half
    
    def convert_to_grayscale(self, left_half, right_half):
        print("Converting to grayscale...")
        self.gray_left = cv2.cvtColor(left_half, cv2.COLOR_BGR2GRAY)
        self.gray_right = cv2.cvtColor(right_half, cv2.COLOR_BGR2GRAY)
        
        print(f"  Left: {self.gray_left.shape}, Right: {self.gray_right.shape}")
        
        cv2.imwrite(os.path.join(self.output_dir, "03_gray_left.jpg"), self.gray_left)
        cv2.imwrite(os.path.join(self.output_dir, "04_gray_right.jpg"), self.gray_right)
        
        return self.gray_left, self.gray_right
    
    def compute_difference(self):
        print("Computing absolute difference...")
        
        if self.gray_left.shape != self.gray_right.shape:
            self.gray_right = cv2.resize(
                self.gray_right,
                (self.gray_left.shape[1], self.gray_left.shape[0])
            )
        
        self.difference = cv2.absdiff(self.gray_left, self.gray_right)
        
        print(f"  Min: {self.difference.min()}, Max: {self.difference.max()}")
        
        cv2.imwrite(os.path.join(self.output_dir, "05_difference.jpg"), self.difference)
        
        return self.difference
    
    def blur_and_threshold(self, blur_kernel=(5, 5), threshold_value=30):
        print(f"Applying Gaussian Blur (kernel: {blur_kernel})...")
        self.blurred = cv2.GaussianBlur(self.difference, blur_kernel, 0)
        
        print(f"Applying Binary Threshold (value: {threshold_value})...")
        _, self.threshold = cv2.threshold(self.blurred, threshold_value, 255, cv2.THRESH_BINARY)
        
        cv2.imwrite(os.path.join(self.output_dir, "06_blurred.jpg"), self.blurred)
        cv2.imwrite(os.path.join(self.output_dir, "07_threshold.jpg"), self.threshold)
        
        return self.blurred, self.threshold
    
    def find_and_filter_contours(self, min_area=50):
        print(f"Finding contours...")
        
        contours, _ = cv2.findContours(
            self.threshold.copy(),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        print(f"  Found {len(contours)} contours")
        
        self.contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                self.contours.append(contour)
        
        print(f"  Kept {len(self.contours)} after filtering noise")
        self.differences_count = len(self.contours)
        
        contour_image = self.threshold.copy()
        contour_image = cv2.cvtColor(contour_image, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(contour_image, self.contours, -1, (0, 255, 0), 2)
        cv2.imwrite(os.path.join(self.output_dir, "08_contours.jpg"), contour_image)
        
        return self.contours
    
    def draw_bounding_boxes(self):
        print("Drawing bounding boxes on original image...")
        
        result = self.image.copy()
        
        for i, contour in enumerate(self.contours):
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(
                result,
                f"Diff {i+1}",
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1
            )
        
        print(f"  Drew {len(self.contours)} boxes")
        
        cv2.imwrite(os.path.join(self.output_dir, "09_final_result.jpg"), result)
        
        return result
    
    def run(self):
        print("\n" + "="*50)
        print("SPOT THE DIFFERENCE DETECTION")
        print("="*50 + "\n")
        
        try:
            self.load_image()
            left_half, right_half = self.split_halves()
            self.convert_to_grayscale(left_half, right_half)
            self.compute_difference()
            self.blur_and_threshold()
            self.find_and_filter_contours()
            result = self.draw_bounding_boxes()
            
            print("\n" + "="*50)
            print(f"DONE - Found {self.differences_count} differences")
            print(f"Outputs saved to: {self.output_dir}")
            print("="*50 + "\n")
            
            return True
            
        except Exception as e:
            print(f"\nError: {str(e)}")
            return False


def main():
    image_path = "images/Difference.png"
    
    if not os.path.exists(image_path):
        print(f"Creating sample difference image...")
        create_sample_difference_image(image_path)
    
    detector = DifferenceDetector(image_path)
    success = detector.run()
    
    return success


def create_sample_difference_image(output_path):
    Path("images").mkdir(exist_ok=True)
    
    width, height = 800, 600
    image = np.ones((height, width, 3), dtype=np.uint8) * 200
    
    cv2.circle(image, (150, 150), 40, (50, 50, 100), -1)
    cv2.rectangle(image, (250, 100), (350, 250), (100, 50, 50), -1)
    cv2.circle(image, (150, 450), 50, (100, 150, 50), -1)
    cv2.rectangle(image, (300, 350), (450, 450), (50, 100, 150), -1)
    
    left_half = image[:, :width//2].copy()
    right_half = image[:, :width//2].copy()
    
    cv2.circle(right_half, (150, 150), 35, (50, 50, 100), -1)
    cv2.rectangle(right_half, (250, 100), (350, 250), (100, 50, 50), -1)
    cv2.circle(right_half, (150, 450), 50, (100, 150, 50), -1)
    cv2.circle(right_half, (250, 200), 30, (200, 200, 200), -1)
    
    image[:, :width//2] = left_half
    image[:, width//2:] = right_half
    
    cv2.imwrite(output_path, image)
    print(f"Created sample image with multiple differences")


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
