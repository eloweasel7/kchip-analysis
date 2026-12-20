## Summary
This repository contains Python modules for analyzing kchip microscopy images, designed to be integrated into the Blainey Lab kchip analysis pipeline. 

A kchip is a microwell array used for high-throughput screening, where each well is meant to hold exactly two droplets, each containing a different compound and labeled with a fluorescent dye barcode. Because the readout depends on knowing which two droplets share a well, wells that are loaded incorrectly (a single droplet, three droplets, or a bubble) can't be used.

Previously, the lab used Hough transform to detect droplets and then paired closest droplets together. This often results in incorrect pairs when applied to inconsistently loaded chips, rendering those experiments unusable. These modules use YOLOv8 to locate and categorize wells on a kchip from TIFF images, find droplets within each well with scikit-image, and measure each droplet’s dye intensity under different channels.

Note: I wrote the code in this repository (well detection, droplet detection, dye measurement, and plotting) and trained the well-detection model. The rest of the pipeline was written by other lab members and is not included, so this repository is only for documentation and is not meant to run on its own.

## Results
I hand-labeled every well in two frames from separate experiments that the model never saw, one where the kchip was loaded properly and consistently (1,380 wells), and one where it was loaded inconsistently (1,072 wells). 

| Consistent loading | Inconsistent loading |
| :--- | :--- |
| <img width="409" height="344" alt="Screenshot 2026-12-20 at 12 59 11 PM" src="https://github.com/user-attachments/assets/9cc1cc35-ab2a-4142-8c30-375f25850cea" /> | !<img width="409" height="347" alt="Screenshot 2026-12-20 at 12 59 18 PM" src="https://github.com/user-attachments/assets/860abeea-ce7c-4e2a-b1c6-98a814842ccf" /> |

Wells were labeled as “good” or “bad”. Wells the model did not detect were counted as predicted bad. As shown below, white boxes are good wells. Red boxes are bad wells (single, triple, or bubble).
