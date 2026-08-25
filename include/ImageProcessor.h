#pragma once

#include <opencv2/opencv.hpp>
#include <string>

class ImageProcessor {
public:
    ImageProcessor();
    ~ImageProcessor() = default;

    // Load image from path and store in originalImage
    bool loadImage(const std::string& path);

    // Set frame directly for video processing
    void setFrame(const cv::Mat& frame);

    // Getters for processed images
    cv::Mat getOriginalImage() const { return originalImage; }
    cv::Mat getPreprocessedImage() const { return preprocessedImage; }
    cv::Mat getHsvImage() const { return hsvImage; }

    // Preprocessing pipeline (resize, blur)
    void preprocess();

    // Color conversion
    void convertColorSpaces();

private:
    cv::Mat originalImage;
    cv::Mat preprocessedImage;
    cv::Mat hsvImage;
    cv::Mat labImage;

    // Constants for preprocessing
    const int MAX_WIDTH = 800;
};
