#!/usr/bin/env python3
import cv2
import sys
import rembg
from pathlib import Path
from plantcv import plantcv as pcv

def main():
    if len(sys.argv) != 2:
        print("Usage: ./transformator.py <leaf_image>")
        sys.exit(1)
    input_image = Path(sys.argv[1])
    if not input_image.exists():
        print(f"❌ File not found: {input_image}")
        sys.exit(1)

    output_folder = Path("data/transformed")
    output_folder.mkdir(parents=True, exist_ok=True)

    img, _, _ = pcv.readimage(filename=str(input_image))
    pcv.print_image(img, str(output_folder / "figure_IV_1_original.jpg"))
    print("✅ Figure IV.1: Original image saved.")

    # --- STEP 2: Gaussian blur ---
    # what the hell is even that mighty shit
    img_no_bg = rembg.remove(img)
    # channel -'l'=lightness, 'a'=green-magenta, 'b'=blue-yellow
    img_gray = pcv.rgb2gray_lab(rgb_img=img_no_bg, channel='l')
    bin_mask = pcv.threshold.binary(gray_img=img_gray, threshold=35, object_type="light")
    blur = pcv.gaussian_blur(img=img_gray, ksize=(3, 3))
    masked_image = pcv.apply_mask(img=img, mask=blur, mask_color='black')
    pcv.print_image(blur, str(output_folder / "figure_IV_2_gaussian_blur.jpg"))
    print("✅ Figure IV.2: Gaussian blur saved.")
    pcv.print_image(masked_image, str(output_folder / "figure_IV_3_mask.jpg"))
    print("✅ Figure IV.3: Mask saved.")

    # --- STEP 5: Define ROI & filter mask --- th
    roi = pcv.roi.rectangle(img=img, x=0, y=0, h=0, w=0)
    filtered_mask = pcv.roi.filter(mask=bin_mask, roi=roi, roi_type="partial")
    pcv.print_image(filtered_mask, str(output_folder / "figure_IV_4_roi_objects.jpg"))
    print("✅ Figure IV.4: ROI objects saved.")

    # --- STEP 6: Analyze shape traits --- doesnt work bruh
    shape_img = pcv.analyze.size(img=img, labeled_mask=filtered_mask)
    pcv.print_image(shape_img, str(output_folder / "figure_IV_5_analyze_object.jpg"))
    print("✅ Figure IV.5: Analyze object saved.")

    # not sure we need that
    # Save out results (JSON format)
    # pcv.outputs.save_results(filename="leaf_features.json", outformat="json")
    # print("✅ Leaf features saved to leaf_features.json")

    # --- STEP 7: Pseudolandmarks ---
    top_pts, bottom_pts, center_v = pcv.homology.x_axis_pseudolandmarks(
        img=img, mask=filtered_mask
    )

    # ne rabotaet huita
    # Draw pseudolandmarks on a copy of the original image
    # pseudo_img = img.copy()
    # for pt in top_pts:
    #     x, y = int(pt[0][0]), int(pt[0][1])
    #     cv2.circle(pseudo_img, (x, y), 3, (0, 0, 255), -1)  # Red
    # for pt in bottom_pts:
    #     x, y = int(pt[0][0]), int(pt[0][1])
    #     cv2.circle(pseudo_img, (x, y), 3, (255, 0, 0), -1)  # Blue
    # for pt in center_v:
    #     x, y = int(pt[0][0]), int(pt[0][1])
    #     cv2.circle(pseudo_img, (x, y), 3, (0, 255, 0), -1)  # Green

    # pcv.print_image(pseudo_img, str(output_folder / "figure_IV_6_pseudolandmarks.jpg"))
    # print("✅ Figure IV.6: Pseudolandmarks saved.")

    print("\n🌿 All transformations complete. Check output images and leaf_features.json in the current folder.")


if __name__ == "__main__":
    main()
