#pragma once

#include "imgui.h"
#include <opencv2/opencv.hpp>
#include <string>
#include <map>

#include "ImageProcessor.h"
#include "VegetationDetector.h"
#include "Segmenter.h"
#include "Analyzer.h"

class Gui {
public:
    Gui();
    ~Gui() = default;

    void render();
    void cleanup();

private:
    void renderSidebar();
    void renderMainContent();

    // Helper to convert cv::Mat to OpenGL Texture for ImGui
    void updateTexture(const std::string& name, const cv::Mat& image);

    // Application state
    enum class State {
        HOME,
        PROCESSING,
        SEGMENTATION,
        ANALYSIS
    };
    State currentState = State::HOME;

    // Image path input
    char imagePathBuffer[256] = "data/sample_images/sample1.jpg";

    // Modules
    ImageProcessor processor;
    VegetationDetector detector;
    Segmenter segmenter;
    Analyzer analyzer;

    // OpenGL Texture IDs
    std::map<std::string, unsigned int> textures;
    std::map<std::string, cv::Size> textureSizes;

    bool processCompleted = false;
};
