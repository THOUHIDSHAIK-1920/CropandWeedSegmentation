# Crop and Weed Segmentation Using Digital Image Processing

## 1. Project Title
Crop and Weed Segmentation Using Digital Image Processing

## 2. Problem Statement
In modern agriculture, the indiscriminate use of herbicides leads to environmental pollution, increased farming costs, and potential health hazards. To enable precision agriculture and targeted spraying, it is essential to accurately distinguish crops from weeds in the field.

## 3. Objective
The main objective of this project is to develop a complete C++ desktop application that processes agricultural field images using digital image processing techniques to segment and identify crop and weed regions accurately, without relying on deep learning.

## 4. Existing System
Existing manual weeding is labor-intensive and time-consuming. Blanket herbicide spraying wastes chemicals and harms the environment. While deep learning solutions exist, they require heavy computational resources, large datasets, and specialized hardware, making them unsuitable for low-power edge devices in some agricultural settings.

## 5. Proposed System
This project proposes a lightweight, rule-based digital image processing pipeline using C++ and OpenCV. It utilizes color space conversions (HSV, ExG) to robustly detect vegetation from soil. Morphological operations are applied to clean the masks, and contour-based heuristics (area and shape) are used to differentiate larger crop plants from smaller, scattered weed patches.

## 6. Technologies Used
* **C++17**: Core programming language.
* **OpenCV (Open Source Computer Vision Library)**: For all image processing algorithms.
* **Dear ImGui / GLFW**: For rendering a modern, hardware-accelerated user interface.
* **CMake**: Build system.

## 7. System Workflow
1. **Input**: User uploads a field image.
2. **Preprocessing**: Image is resized (if too large) and smoothed using Gaussian blur to reduce noise.
3. **Vegetation Extraction**: Color space is converted to HSV. The Excess Green (ExG) index is calculated. These are combined to extract only green vegetation, ignoring soil and rocks.
4. **Morphological Operations**: Opening and Closing operations are applied to remove small noise and fill holes in the vegetation mask.
5. **Segmentation**: Contours are extracted from the cleaned mask. Area-based thresholding separates large contours (crops) from small contours (weeds).
6. **Analysis**: Area (in pixels) and percentage cover for both crop and weed are calculated.
7. **Export**: Results are displayed in the GUI and can be saved to the disk.

## 8. Image-Processing Techniques Used
* **Gaussian Filtering**: Noise reduction.
* **Color Space Conversion**: BGR to HSV & Lab.
* **Color Thresholding (`cv::inRange`)**: Extracting specific green hues.
* **Image Arithmetic (`bitwise_and`)**: Combining multiple masks.
* **Morphological Opening (`cv::morphologyEx`)**: Erosion followed by dilation.
* **Contour Detection (`cv::findContours`)**: Finding connected components.

## 9. Project Architecture
```
CropWeedSegmentation/
├── CMakeLists.txt
├── README.md
├── include/
│   ├── Analyzer.h
│   ├── Gui.h
│   ├── ImageProcessor.h
│   ├── Segmenter.h
│   └── VegetationDetector.h
├── src/
│   ├── Analyzer.cpp
│   ├── Gui.cpp
│   ├── ImageProcessor.cpp
│   ├── Segmenter.cpp
│   ├── VegetationDetector.cpp
│   └── main.cpp
└── data/
    └── sample_images/
```

## 10. Installation Requirements
* **Compiler**: A C++17 compatible compiler (MSVC, GCC, or Clang).
* **CMake**: Version 3.14 or higher.
* **OpenCV**: Must be installed and accessible by CMake. 
    * *Windows users*: It is recommended to use `vcpkg` (`vcpkg install opencv`) or download the pre-built binaries from the OpenCV website and set the `OpenCV_DIR` environment variable to point to the `build` folder.
* **OpenGL**: Provided by the OS.

## 11. How to Build (Windows / Linux)
1. Open a terminal/command prompt in the project root directory.
2. Create a build directory: `mkdir build && cd build`
3. Run CMake configuration: `cmake ..`
   *(If OpenCV is not in a standard path, you may need to specify it: `cmake .. -DOpenCV_DIR=C:/path/to/opencv/build`)*
4. Build the project: `cmake --build . --config Release`

## 12. How to Run
After a successful build, run the executable:
* **Windows**: `.\Release\CropWeedApp.exe` (or `.\Debug\CropWeedApp.exe`)
* **Linux/macOS**: `./CropWeedApp`

## 13. How to Add Images
Images can be placed anywhere, but it's recommended to place them in the `data/sample_images/` folder. In the application GUI, type the relative or absolute path to the image in the "Image Path" text box.

## 14. Expected Outputs
* **Preprocessed Image**: Smoothed, resized version of the original.
* **Raw & Clean Masks**: Binary images showing detected vegetation.
* **Crop & Weed Masks**: Separated binary images.
* **Result**: The original image with Blue contours around crops and Red bounding boxes around weeds.
* **Analysis**: A text report displaying pixel areas and percentages.

## 15. Limitations
This project uses traditional image processing, which relies heavily on color and size thresholds. It assumes:
* Vegetation is significantly greener than the soil.
* Crops are generally larger or more connected than weeds.
If a weed is the exact same size and color as the crop, this heuristic approach will misclassify it. Changing lighting conditions (shadows, overexposure) might require tuning the HSV thresholds.

## 16. Future Enhancements
* Implementing Machine Learning (e.g., SVM or Random Forest) using shape and texture features for better classification.
* Integration with Deep Learning (YOLO/Mask R-CNN) via OpenCV's DNN module for state-of-the-art accuracy.
* Adding a slider in the GUI to adjust the area threshold dynamically in real-time.
