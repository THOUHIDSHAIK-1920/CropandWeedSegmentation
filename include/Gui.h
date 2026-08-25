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
        ANALYSIS,
        DASHBOARD // New central state for live machine feed
    };
    State currentState = State::HOME;

    // Simulation & Live Modes
    enum class CameraMode {
        STATIC,
        LIVE,
        SIMULATION
    };
    CameraMode cameraMode = CameraMode::STATIC;

    enum class MachineState {
        ACTIVE,
        SCANNING,
        DETECTED,
        MOVING_TO_TARGET,
        PLUCKING,
        REMOVED
    };
    MachineState machineState = MachineState::ACTIVE;

    cv::VideoCapture cap;
    cv::Mat simulationBaseImage;
    int simulationScrollY = 0;
    const int SIMULATION_WINDOW_HEIGHT = 720;
    int simulationSpeed = 2; // Can be adjusted

    int totalWeedsRemoved = 0;
    int totalWeedsDetected = 0;
    int totalCropsDetected = 0;
    
    cv::Rect currentTargetWeed;
    cv::Point machinePos; // Position of the robotic arm end effector (x, y)
    int pluckingTimer = 0;

    void processRealTimeFrame();
    void renderLiveDashboard();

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
