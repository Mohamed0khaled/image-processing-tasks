#!/bin/bash
# Setup and Run Guide for Computer Vision Project
# This script contains all terminal commands needed to set up and run the project

# ============================================================
# SETUP INSTRUCTIONS
# ============================================================

# 1. Navigate to the project directory
cd /Users/mohamedkhaled/Documents/Practicle/ipassignment

# ============================================================
# STEP 1: Create Python Virtual Environment
# ============================================================

# Create venv
python3 -m venv venv

# Activate venv (macOS/Linux)
source venv/bin/activate

# Activate venv (Windows - use this instead if on Windows)
# venv\Scripts\activate

# Verify activation (should show venv in terminal)
# Expected: (venv) $ 

# ============================================================
# STEP 2: Upgrade pip
# ============================================================

pip install --upgrade pip

# ============================================================
# STEP 3: Install Dependencies
# ============================================================

pip install -r requirements.txt

# Verify installation
pip list

# Expected output should show:
# opencv-python        4.8.1.78
# numpy                1.24.3
# matplotlib           3.7.2

# ============================================================
# STEP 4: Verify Project Structure
# ============================================================

# Check if all directories exist
ls -la

# Expected structure:
# venv/
# images/
# outputs/
# task1_spot_difference.py
# task2_rice_count.py
# requirements.txt
# report.md

# ============================================================
# STEP 5: Run Task 1 - Spot the Difference
# ============================================================

echo "Running Task 1: Spot the Difference Detection"
python task1_spot_difference.py

# This will:
# 1. Generate sample image if images/Difference.png doesn't exist
# 2. Process the image through the pipeline
# 3. Save all intermediate results to outputs/task1/
# 4. Print detailed progress information

# ============================================================
# STEP 6: Run Task 2 - Rice Grain Counting
# ============================================================

echo "Running Task 2: Rice Grain Counting"
python task2_rice_count.py

# This will:
# 1. Generate sample image if images/rice.png doesn't exist
# 2. Process the image through the pipeline
# 3. Save all intermediate results to outputs/task2/
# 4. Print the final grain count to console
# 5. Display processing report

# ============================================================
# STEP 7: Run Both Tasks Sequentially
# ============================================================

# Run both tasks one after another
python task1_spot_difference.py && python task2_rice_count.py

# ============================================================
# STEP 8: View Results
# ============================================================

# View Task 1 outputs
open outputs/task1/
# or use: ls -la outputs/task1/

# View Task 2 outputs
open outputs/task2/
# or use: ls -la outputs/task2/

# View the final results
open outputs/task1/09_final_result.jpg
open outputs/task2/07_final_output.jpg

# ============================================================
# STEP 9: Deactivate Virtual Environment
# ============================================================

deactivate

# ============================================================
# TROUBLESHOOTING COMMANDS
# ============================================================

# Check Python version
python3 --version

# Check if venv is activated
which python

# Check installed packages
pip list

# Check specific package version
pip show opencv-python

# Reinstall dependencies (if needed)
pip install --force-reinstall -r requirements.txt

# Clear pip cache (if installation fails)
pip cache purge

# ============================================================
# QUICK COMMANDS SUMMARY
# ============================================================

# Full setup from scratch:
# cd /Users/mohamedkhaled/Documents/Practicle/ipassignment
# python3 -m venv venv
# source venv/bin/activate
# pip install --upgrade pip
# pip install -r requirements.txt
# python task1_spot_difference.py
# python task2_rice_count.py
# deactivate

# To run after initial setup:
# cd /Users/mohamedkhaled/Documents/Practicle/ipassignment
# source venv/bin/activate
# python task1_spot_difference.py
# python task2_rice_count.py
