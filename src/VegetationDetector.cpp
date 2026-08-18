#include "VegetationDetector.h"

VegetationDetector::VegetationDetector() {
}

void VegetationDetector::detect(const cv::Mat& bgrImage, const cv::Mat& hsvImage) {
    if (hsvImage.empty() || bgrImage.empty()) return;

    // 1. HSV based vegetation extraction
    cv::Mat hsvMask;
    cv::Scalar lowerBound(hsvLower[0], hsvLower[1], hsvLower[2]);
    cv::Scalar upperBound(hsvUpper[0], hsvUpper[1], hsvUpper[2]);
    cv::inRange(hsvImage, lowerBound, upperBound, hsvMask);

    // 2. Excess Green (ExG) index
    // ExG = 2G - R - B
    cv::Mat exgMask = cv::Mat::zeros(bgrImage.size(), CV_8UC1);
    for (int y = 0; y < bgrImage.rows; ++y) {
        for (int x = 0; x < bgrImage.cols; ++x) {
            cv::Vec3b pixel = bgrImage.at<cv::Vec3b>(y, x);
            int b = pixel[0];
            int g = pixel[1];
            int r = pixel[2];
            
            int exg = 2 * g - r - b;
            if (exg > 30) { // Threshold for ExG
                exgMask.at<uchar>(y, x) = 255;
            }
        }
    }

    // Combine HSV mask and ExG mask
    cv::bitwise_and(hsvMask, exgMask, rawMask);
}

void VegetationDetector::applyMorphology() {
    if (rawMask.empty()) return;

    // Morphological Opening (remove small noise)
    cv::Mat kernelOpen = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::morphologyEx(rawMask, cleanMask, cv::MORPH_OPEN, kernelOpen);

    // Morphological Closing (fill small holes)
    cv::Mat kernelClose = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7));
    cv::morphologyEx(cleanMask, cleanMask, cv::MORPH_CLOSE, kernelClose);
}
