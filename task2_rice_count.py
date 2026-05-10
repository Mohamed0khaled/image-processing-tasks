"""
Rice Grain Counting - Counts rice grains using morphological operations
"""

import cv2
import numpy as np
import os
from pathlib import Path


class RiceGrainCounter:
    
    def __init__(self, input_image_path, output_dir="outputs/task2"):
        self.input_path = input_image_path
        self.output_dir = output_dir
        self.original_image = None
        self.grayscale = None
        self.blurred = None
        self.threshold = None
        self.morph = None
        self.final_mask = None
        self.labeled = None
        self.grain_count = 0
        
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
    
    def load_image(self):
        print("Loading image...")
        self.original_image = cv2.imread(self.input_path)
        
        if self.original_image is None:
            raise ValueError(f"Could not load image from {self.input_path}")
        
        print(f"  Shape: {self.original_image.shape}")
        
        self.grayscale = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)
        print(f"  Grayscale shape: {self.grayscale.shape}")
        
        cv2.imwrite(os.path.join(self.output_dir, "01_original_grayscale.jpg"), self.grayscale)
        
        return self.grayscale
    
    def apply_blur(self, kernel_size=(3, 3)):
        print(f"Applying Gaussian Blur (kernel: {kernel_size})...")
        self.blurred = cv2.GaussianBlur(self.grayscale, kernel_size, 0)
        
        print(f"  Min: {self.blurred.min()}, Max: {self.blurred.max()}")
        
        cv2.imwrite(os.path.join(self.output_dir, "02_blurred.jpg"), self.blurred)
        
        return self.blurred
    
    def apply_threshold(self, threshold_value=100, use_adaptive=True):
        print("Applying Threshold...")
        
        if use_adaptive:
            print("  Using adaptive threshold (better for varying lighting)")
            self.threshold = cv2.adaptiveThreshold(
                self.blurred,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                blockSize=11,
                C=2
            )
        else:
            print(f"  Using binary threshold (value: {threshold_value})")
            _, self.threshold = cv2.threshold(
                self.blurred,
                threshold_value,
                255,
                cv2.THRESH_BINARY_INV
            )
        
        print(f"  White pixels: {np.count_nonzero(self.threshold)}")
        
        cv2.imwrite(os.path.join(self.output_dir, "03_threshold.jpg"), self.threshold)
        
        return self.threshold
    
    def apply_morphological_opening(self, kernel_size=3):
        print(f"Applying morphological opening (kernel: {kernel_size}x{kernel_size})...")
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        self.morph = cv2.morphologyEx(self.threshold, cv2.MORPH_OPEN, kernel, iterations=1)
        
        print(f"  White pixels: {np.count_nonzero(self.morph)}")
        
        cv2.imwrite(os.path.join(self.output_dir, "04_morphological.jpg"), self.morph)
        
        return self.morph
    
    def remove_noise(self, min_size=20):
        print(f"Removing small noise (min size: {min_size} pixels)...")
        
        self.final_mask = self.morph.copy()
        
        contours, _ = cv2.findContours(
            self.final_mask.copy(),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        print(f"  Found {len(contours)} contours before filtering")
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_size:
                cv2.drawContours(self.final_mask, [contour], 0, 0, -1)
        
        print(f"  White pixels after cleanup: {np.count_nonzero(self.final_mask)}")
        
        cv2.imwrite(os.path.join(self.output_dir, "05_cleaned_mask.jpg"), self.final_mask)
        
        return self.final_mask
    
    def count_grains_connected_components(self, use_labels=True):
        print("Counting grains using connected components...")
        
        num_labels, labels = cv2.connectedComponents(self.final_mask)
        self.grain_count = num_labels - 1
        
        print(f"  Found: {self.grain_count} grains")
        
        if use_labels:
            self.labeled = self._create_labeled_image(labels)
            cv2.imwrite(os.path.join(self.output_dir, "06_labeled_components.jpg"), self.labeled)
        
        return self.grain_count
    
    def count_grains_contours(self):
        print("Counting grains using contours (for comparison)...")
        
        contours, _ = cv2.findContours(
            self.final_mask.copy(),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        contour_count = len(contours)
        print(f"  Found: {contour_count} grains")
        
        contour_image = np.zeros_like(self.final_mask)
        for i, contour in enumerate(contours):
            cv2.drawContours(contour_image, [contour], 0, 255, 1)
        
        cv2.imwrite(os.path.join(self.output_dir, "06_contour_count.jpg"), contour_image)
        
        return contour_count
    
    def _create_labeled_image(self, labels):
        labels_normalized = cv2.normalize(labels, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        labeled_color = cv2.applyColorMap(labels_normalized, cv2.COLORMAP_JET)
        return labeled_color
    
    def create_final_output(self):
        print("Creating final output...")
        
        output_image = self.original_image.copy()
        
        cv2.putText(
            output_image,
            f"Rice Grains: {self.grain_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )
        
        output_image = cv2.copyMakeBorder(
            output_image,
            20, 20, 20, 20,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0)
        )
        
        cv2.imwrite(os.path.join(self.output_dir, "07_final_output.jpg"), output_image)
        
        return output_image
    
    def generate_report(self):
        report = f"""
RICE GRAIN COUNTING REPORT
==========================
Image: {self.input_path}
Output: {self.output_dir}

Process:
- Grayscale conversion
- Gaussian Blur (3x3)
- Adaptive threshold
- Morphological opening (3x3)
- Noise removal (20 pixel min)
- Connected components counting

RESULT: {self.grain_count} grains

Output Images:
01_original_grayscale.jpg
02_blurred.jpg
03_threshold.jpg
04_morphological.jpg
05_cleaned_mask.jpg
06_labeled_components.jpg
07_final_output.jpg
"""
        return report
    
    def run(self):
        print("\n" + "="*50)
        print("RICE GRAIN COUNTING")
        print("="*50 + "\n")
        
        try:
            self.load_image()
            
            print(f"Image stats - Min: {self.grayscale.min()}, Max: {self.grayscale.max()}")
            
            self.apply_blur()
            self.apply_threshold(use_adaptive=True)
            self.apply_morphological_opening()
            self.remove_noise()
            self.count_grains_connected_components(use_labels=True)
            
            contour_count = self.count_grains_contours()
            
            self.create_final_output()
            
            print("\n" + "="*50)
            print(f"DONE - Detected {self.grain_count} grains")
            print(f"(Contour method: {contour_count})")
            print(f"Outputs saved to: {self.output_dir}")
            print("="*50 + "\n")
            
            report = self.generate_report()
            print(report)
            
            return True
            
        except Exception as e:
            print(f"\nError: {str(e)}")
            import traceback
            traceback.print_exc()
            return False


def main():
    image_path = "images/rice.png"
    
    if not os.path.exists(image_path):
        print(f"Creating sample rice image...")
        create_sample_rice_image(image_path)
    
    counter = RiceGrainCounter(image_path)
    success = counter.run()
    
    return success


def create_sample_rice_image(output_path):
    Path("images").mkdir(exist_ok=True)
    
    width, height = 800, 600
    image = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    np.random.seed(42)
    
    grain_count = 45
    for i in range(grain_count):
        x = np.random.randint(50, width - 50)
        y = np.random.randint(50, height - 50)
        major_axis = np.random.randint(15, 30)
        minor_axis = np.random.randint(5, 12)
        angle = np.random.randint(0, 180)
        
        color = (np.random.randint(100, 200),) * 3
        cv2.ellipse(image, (x, y), (major_axis, minor_axis), angle, 0, 360, color, -1)
        
        noise = np.random.randint(0, 50, (height, width, 3), dtype=np.uint8)
        image = cv2.addWeighted(image, 0.95, noise, 0.05, 0)
    
    cv2.imwrite(output_path, image)
    print(f"Created sample image with ~{grain_count} grains")


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
