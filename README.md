## Summary
This repository contains Python modules for analyzing kchip microscopy images, designed to be integrated into the Blainey Lab kchip analysis pipeline. 

A kchip is a microwell array used for high-throughput screening, where each well is meant to hold exactly two droplets, each containing a different compound and labeled with a fluorescent dye barcode. Because the readout depends on knowing which two droplets share a well, wells that are loaded incorrectly (a single droplet, three droplets, or a bubble) can't be used.

Previously, the lab used Hough transform to detect droplets and then paired closest droplets together. This often produced incorrect pairs or discarded valid wells on inconsistently loaded chips, rendering those experiments unusable. These modules use YOLOv8 to locate and categorize wells on a kchip from TIFF images, find droplets within each well with scikit-image, and measure each droplet’s dye intensity under different channels.

Note: I wrote the code in this repository (well detection, droplet detection, dye measurement, and plotting) and trained the well-detection model. The rest of the pipeline was written by other lab members and is not included, so this repository is only for documentation and is not meant to run on its own.

## Results
I hand-labeled every well in frames from two held-out experiments, one where the kchip was loaded properly and consistently (1,380 wells), and one where it was loaded inconsistently (1,072 wells). 

| Consistent loading | Inconsistent loading |
| :--- | :--- |
| <img width="409" height="344" alt="Screenshot 2026-12-20 at 12 59 11 PM" src="https://github.com/user-attachments/assets/9cc1cc35-ab2a-4142-8c30-375f25850cea" /> | <img width="409" height="347" alt="Screenshot 2026-12-20 at 12 59 18 PM" src="https://github.com/user-attachments/assets/860abeea-ce7c-4e2a-b1c6-98a814842ccf" /> |

Wells were labeled as “good” (2 full droplets, paired) or “bad” (single droplet, triple droplet, bubble, or abnormally sized droplets). Below are the results of my YOLOv8-based pipeline versus the old Hough transform method. A well was predicted good if two droplets were identified and paired within it, and any other outcome was predicted bad.

| | Hough transform | YOLOv8 |
| :--- | :--- | :--- |
| **Consistent loading** | <img width="512" height="400" alt="goog hough" src="https://github.com/user-attachments/assets/1e2bcaab-aa26-4968-bd08-d0af5301b532" /> | <img width="512" height="402" alt="good yolo" src="https://github.com/user-attachments/assets/c334ee69-cef2-4665-b41e-2a396b107159" /> |
| **Inconsistent loading** | <img width="512" height="411" alt="badhough" src="https://github.com/user-attachments/assets/bc7c72da-4eeb-4fde-9acd-1d9fe10cdb82" /> | <img width="512" height="410" alt="bad yolo" src="https://github.com/user-attachments/assets/7422b9b1-18a0-4c49-8b54-5086d98aa646" /> |

## How it works:
##1. Finding wells
**Image normalization:** Images are summed across all three fluorescent channels and normalized.

**Tiling:** Each frame is tiled into a 10x10 grid of smaller squares, which overlaps with neighboring tiles on each edge by 20% of the tiles’ width, to account for tiles that may be cut off by the tiling process.

**Well detection:** The fine-tuned YOLOv8 model is applied to these 320x320 squares, categorizing wells into 4 categories, shown below: good (white), single (red), bubble (yellow), and triple (black). A first round of non-max suppression (IoU 0.3, ranked by confidence) removes duplicate boxes inside the tile.

<img width="246" height="255" alt="Screenshot 2026-12-20 at 2 14 40 PM" src="https://github.com/user-attachments/assets/9db8544d-2a07-4a99-8b7c-253fe98c8e5d" />                       <img width="254" height="254" alt="Screenshot 2026-12-20 at 2 14 46 PM" src="https://github.com/user-attachments/assets/419798d6-b3dc-41be-82d4-2b08becd0aba" />

**Coordinate correction:** Each tile's boxes are shifted by the tile's position in the frame.

**Handling duplicates:** For overlapping boxes on tile borders, a second round of non-max suppression (IoU 0.3) then ranks boxes by area, so when the same well was found in two tiles, the more complete box is kept. A full frame looks as below:

<img width="615" height="612" alt="Screenshot 2026-12-20 at 2 15 07 PM" src="https://github.com/user-attachments/assets/a1f18752-9e19-42db-aa64-82135cbd3e23" />


### 2. Finding droplets

**Cropping:** Single well images are cropped from the frame, with a margin of 20% of the well size on each side.

**Droplet detection:** Droplets are identified in each well crop using a difference-of-Gaussians blob detector. A well is kept only if it contains exactly two droplets that are roughly aligned.

<img width="454" height="412" alt="Screenshot 2026-12-20 at 2 15 23 PM" src="https://github.com/user-attachments/assets/e13a5f4c-d6ff-47c3-a95c-66826552ecce" />


**Dye intensity:** Each dye channel is smoothed with a 5x5 box filter, and the value at each droplet's center is recorded in all fluorescent channels.

