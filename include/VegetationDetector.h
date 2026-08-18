#pragma once

#include <opencv2/opencv.hpp>

class VegetationDetector {
public:
    VegetationDetector();
    ~VegetationDetector() = default;

    // Generates a vegetation mask from HSV and BGR images
    void detect(const cv::Mat& bgrImage, const cv::Mat& hsvImage);

    // Apply morphological operations to clean up the mask
    void applyMorphology();

    // Getters
    cv::Mat getRawMask() const { return rawMask; }
    cv::Mat getCleanMask() const { return cleanMask; }

    // Parameters for HSV thresholding (can be adjusted)
    int hsvLower[3] = {30, 40, 40};
    int hsvUpper[3] = {85, 255, 255};

private:
    cv::Mat rawMask;
    cv::Mat cleanMask;
};
