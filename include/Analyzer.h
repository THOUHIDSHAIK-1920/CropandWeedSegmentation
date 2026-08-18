#pragma once

#include <opencv2/opencv.hpp>
#include <string>

class Analyzer {
public:
    Analyzer();
    ~Analyzer() = default;

    // Analyze the segmentation results
    void analyze(const cv::Mat& cropMask, const cv::Mat& weedMask);

    // Generate a simple text report
    std::string getReport(int numCrops, int numWeeds) const;

    // Getters
    double getTotalVegetationArea() const { return totalVegetationArea; }
    double getCropArea() const { return cropArea; }
    double getWeedArea() const { return weedArea; }
    double getCropPercentage() const { return cropPercentage; }
    double getWeedPercentage() const { return weedPercentage; }

private:
    double totalVegetationArea;
    double cropArea;
    double weedArea;
    double cropPercentage;
    double weedPercentage;
};
