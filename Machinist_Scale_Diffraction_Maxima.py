import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import cv2

def find_horizontal_lines(image, expected_distance=300, prominence=0.5, plot=False):
    vertical_profile = image.mean(axis=1)
    deriv = np.abs(np.gradient(vertical_profile))

    peaks, _ = find_peaks(
        deriv,
        distance=expected_distance,
        prominence=prominence
    )

    # Select the two top-most lines (smallest y-values)
    if len(peaks) <= 2:
        line_positions = sorted(peaks.tolist())
    else:
        line_positions = sorted(peaks)[:2]

    if plot:
        plt.figure(figsize=(6, 6))
        plt.imshow(image, cmap='gray')
        img_center_x = image.shape[1] // 2

        plt.scatter(
            [img_center_x] * len(line_positions),
            line_positions,
            s=80,
            facecolors='none',
            edgecolors='red',
            linewidths=2,
            label="Detected Line"
        )

        plt.title("Detected Horizontal Lines")
        plt.legend()
        plt.tight_layout()
        plt.show()

    return line_positions

def extract_vertical_profile(image, topline, botline, prominence=0.15, plot=False):
    # Locate brightest pixel
    max_row, max_col = np.unravel_index(np.argmax(image), image.shape)

    # Extract vertical slice
    col_start = max(max_col - 3, 0)
    col_end   = min(max_col + 3, image.shape[1] - 1)
    vertical_slice = image[:, col_start:col_end+1]
    profile = vertical_slice.mean(axis=1)

    # Normalize 
    profile_norm = (profile - profile.min()) / (profile.max() - profile.min())

    # Find peaks
    peak_positions, _ = find_peaks(
        profile_norm,
        distance=20,
        height=0.01,
        prominence=prominence
    )
    peak_positions = np.asarray(peak_positions)

    if len(peak_positions) < 1:
        raise RuntimeError("No maxima detected.")

    # Convert pixel indices to meters
    num_rows = len(profile_norm)
    mperpixel = 5e-2 / (topline - botline)

    y_from_bottom = (num_rows - 1 - peak_positions) * mperpixel

    # Central maximum 
    brightest_m = (num_rows - 1 - max_row) * mperpixel

    maxima_meters = y_from_bottom - brightest_m

    full_distances = (num_rows - 1 - np.arange(num_rows)) * mperpixel
    full_distances_rel = full_distances - brightest_m

    if plot:
        # Profile plot
        plt.figure(figsize=(5, 6))
        plt.plot(full_distances_rel, profile_norm, label="Normalized Intensity")
        plt.scatter(
            maxima_meters,
            profile_norm[peak_positions],
            s=50,
            color='red',
            label="Detected maxima"
        )
        plt.axvline(0, color='k', linestyle='--', alpha=0.6,
                    label="Brightest maximum")
        plt.xlabel("Distance from brightest maximum (m)")
        plt.ylabel("Normalized intensity")
        plt.title("Vertical Intensity Profile")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

        # Plot with marked maxima
        plt.figure(figsize=(6, 6))
        plt.imshow(image, cmap='gray')
        plt.colorbar(label="Intensity")

        # Mark detected maxima
        plt.scatter(
            np.full_like(peak_positions, max_col),
            peak_positions,
            s=60,
            facecolors='none',
            edgecolors='red',
            linewidths=1.5,
            label="Detected maxima"
        )

        plt.scatter(
            max_col,
            max_row,
            s=100,
            marker='x',
            color='yellow',
            linewidths=2,
            label="Brightest pixel"
        )

        plt.title("Detected Maxima on Original Image")
        plt.legend()
        plt.tight_layout()
        plt.show()

    return profile_norm, maxima_meters, full_distances

# image paths
image1 = "C:/Users/gunne/Desktop/IU and Purdue classes/PHYS 401 Advanced Physics Lab II/Machinist Scale Diffraction/32ndin_5.jpg"
image2 = "C:/Users/gunne/Desktop/IU and Purdue classes/PHYS 401 Advanced Physics Lab II/Machinist Scale Diffraction/1mm_5.jpg"

# read image
im1 = cv2.imread(image1, cv2.IMREAD_GRAYSCALE)
im2 = cv2.imread(image2, cv2.IMREAD_GRAYSCALE)

# Find pixels between lines
topline1, botline1 = find_horizontal_lines(im1, plot=False)
topline2, botline2 = find_horizontal_lines(im2, plot=False)

# Find resolution
mm_per_pixel1 = (botline1 - topline1) / 5e-2
mm_per_pixel2 = (botline2 - topline2) / 5e-2
print(mm_per_pixel1)
print(mm_per_pixel2)

a, maxima1, b = extract_vertical_profile(im1, topline1, botline1, prominence=0.08, plot=True)

# Remove outliers 
maxima1 = np.delete(maxima1, 7)

maxima1 = abs(maxima1)
print(maxima1)

a, maxima2, b = extract_vertical_profile(im2, topline2, botline2, prominence=0.05, plot=True)

# Remove outliers
maxima2 = np.delete(maxima2, 3)

maxima2 = abs(maxima2)
print(maxima2)