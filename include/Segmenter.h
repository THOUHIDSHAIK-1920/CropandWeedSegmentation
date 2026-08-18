#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

class Segmenter {
public:
    Segmenter();
    ~Segmenter() = default;

    // Segment crop vs weed based on contours
    void segment(const cv::Mat& bgrImage, const cv::Mat& vegetationMask);

    // Getters
    cv::Mat getCropMask() const { return cropMask; }
    cv::Mat getWeedMask() const { return weedMask; }
    cv::Mat getResultImage() const { return resultImage; }

    int getNumWeeds() const { return numWeeds; }
    int getNumCrops() const { return numCrops; }

    // Area threshold to separate crop (larger) and weed (smaller)
    double areaThreshold = 500.0;

private:
    cv::Mat cropMask;
    cv::Mat weedMask;
    cv::Mat resultImage;

    int numWeeds;
    int numCrops;
};
