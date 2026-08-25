#include "ImageProcessor.h"
#include <iostream>

ImageProcessor::ImageProcessor() {
}

bool ImageProcessor::loadImage(const std::string& path) {
    originalImage = cv::imread(path, cv::IMREAD_COLOR);
    if (originalImage.empty()) {
        std::cerr << "Failed to load image: " << path << std::endl;
        return false;
    }
    return true;
}

void ImageProcessor::setFrame(const cv::Mat& frame) {
    if(!frame.empty()) {
        originalImage = frame.clone();
        preprocess();
        convertColorSpaces();
    }
}

void ImageProcessor::preprocess() {
    if (originalImage.empty()) return;

    // Resize if too large to speed up processing
    if (originalImage.cols > MAX_WIDTH) {
        double scale = (double)MAX_WIDTH / originalImage.cols;
        cv::resize(originalImage, preprocessedImage, cv::Size(), scale, scale, cv::INTER_AREA);
    } else {
        preprocessedImage = originalImage.clone();
    }

    // Apply Gaussian Blur to reduce noise
    cv::GaussianBlur(preprocessedImage, preprocessedImage, cv::Size(5, 5), 0);
}

void ImageProcessor::convertColorSpaces() {
    if (preprocessedImage.empty()) return;

    cv::cvtColor(preprocessedImage, hsvImage, cv::COLOR_BGR2HSV);
    cv::cvtColor(preprocessedImage, labImage, cv::COLOR_BGR2Lab);
}
