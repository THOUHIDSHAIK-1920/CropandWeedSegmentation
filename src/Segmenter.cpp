#include "Segmenter.h"

Segmenter::Segmenter() : numWeeds(0), numCrops(0) {
}

void Segmenter::segment(const cv::Mat& bgrImage, const cv::Mat& vegetationMask) {
    if (vegetationMask.empty() || bgrImage.empty()) return;

    cropMask = cv::Mat::zeros(vegetationMask.size(), CV_8UC1);
    weedMask = cv::Mat::zeros(vegetationMask.size(), CV_8UC1);
    resultImage = bgrImage.clone();

    numCrops = 0;
    numWeeds = 0;
    weedRectangles.clear();

    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    
    // Find contours of the vegetation
    cv::findContours(vegetationMask, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    for (size_t i = 0; i < contours.size(); i++) {
        double area = cv::contourArea(contours[i]);
        if (area < 10) continue; // Ignore tiny noise

        if (area > areaThreshold) {
            // It's a Crop
            cv::drawContours(cropMask, contours, (int)i, cv::Scalar(255), cv::FILLED);
            cv::drawContours(resultImage, contours, (int)i, cv::Scalar(255, 0, 0), 2); // Blue for crop
            numCrops++;
        } else {
            // It's a Weed
            cv::drawContours(weedMask, contours, (int)i, cv::Scalar(255), cv::FILLED);
            
            // Draw bounding box for weed
            cv::Rect boundingBox = cv::boundingRect(contours[i]);
            cv::rectangle(resultImage, boundingBox, cv::Scalar(0, 0, 255), 2); // Red for weed
            weedRectangles.push_back(boundingBox);
            numWeeds++;
        }
    }
}

void Segmenter::maskOutWeed(const cv::Rect& weedRect) {
    // Fill the weed rectangle with black on the mask to remove it
    cv::rectangle(weedMask, weedRect, cv::Scalar(0), cv::FILLED);
    
    // Draw a green checkmark or text on the result image to show it's removed
    cv::rectangle(resultImage, weedRect, cv::Scalar(0, 255, 0), 2); // Green means removed
    cv::putText(resultImage, "REMOVED", cv::Point(weedRect.x, weedRect.y - 5), 
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
}
