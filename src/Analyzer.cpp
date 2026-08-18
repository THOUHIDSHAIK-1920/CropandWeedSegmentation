#include "Analyzer.h"
#include <sstream>
#include <iomanip>

Analyzer::Analyzer() 
    : totalVegetationArea(0), cropArea(0), weedArea(0), 
      cropPercentage(0), weedPercentage(0) {
}

void Analyzer::analyze(const cv::Mat& cropMask, const cv::Mat& weedMask) {
    if (cropMask.empty() || weedMask.empty()) return;

    // Count non-zero pixels
    cropArea = cv::countNonZero(cropMask);
    weedArea = cv::countNonZero(weedMask);
    totalVegetationArea = cropArea + weedArea;

    if (totalVegetationArea > 0) {
        cropPercentage = (cropArea / totalVegetationArea) * 100.0;
        weedPercentage = (weedArea / totalVegetationArea) * 100.0;
    } else {
        cropPercentage = 0.0;
        weedPercentage = 0.0;
    }
}

std::string Analyzer::getReport(int numCrops, int numWeeds) const {
    std::stringstream ss;
    ss << "=== Segmentation Analysis Report ===\n";
    ss << "Total Vegetation Area: " << totalVegetationArea << " px\n";
    ss << "Estimated Crop Area:   " << cropArea << " px\n";
    ss << "Estimated Weed Area:   " << weedArea << " px\n";
    ss << std::fixed << std::setprecision(2);
    ss << "Crop Percentage:       " << cropPercentage << " %\n";
    ss << "Weed Percentage:       " << weedPercentage << " %\n";
    ss << "Detected Crop Regions: " << numCrops << "\n";
    ss << "Detected Weed Regions: " << numWeeds << "\n";
    ss << "====================================\n";
    return ss.str();
}
