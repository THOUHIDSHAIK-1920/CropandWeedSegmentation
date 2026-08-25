#include "Gui.h"
#include <GLFW/glfw3.h>
#include <iostream>

Gui::Gui() {
}

void Gui::cleanup() {
    for (auto const& [name, id] : textures) {
        glDeleteTextures(1, &id);
    }
    textures.clear();
}

void Gui::updateTexture(const std::string& name, const cv::Mat& image) {
    if (image.empty()) return;

    cv::Mat converted;
    // OpenGL needs RGB or Grayscale, OpenCV uses BGR by default
    if (image.channels() == 3) {
        cv::cvtColor(image, converted, cv::COLOR_BGR2RGB);
    } else {
        // For grayscale (like masks), duplicate channel to RGB
        cv::cvtColor(image, converted, cv::COLOR_GRAY2RGB);
    }

    if (textures.find(name) == textures.end()) {
        unsigned int textureID;
        glGenTextures(1, &textureID);
        textures[name] = textureID;
    }

    unsigned int textureID = textures[name];
    glBindTexture(GL_TEXTURE_2D, textureID);
    
    // Setup filtering
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    
    // Upload image data
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, converted.cols, converted.rows, 0, GL_RGB, GL_UNSIGNED_BYTE, converted.data);
    
    textureSizes[name] = cv::Size(converted.cols, converted.rows);
}

void Gui::render() {
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    
    ImGuiWindowFlags windowFlags = ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize | 
                                   ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoTitleBar |
                                   ImGuiWindowFlags_NoBringToFrontOnFocus;

    ImGui::Begin("Main App", nullptr, windowFlags);

    // Split into Sidebar (Left) and Content (Right)
    ImGui::Columns(2, "MainColumns");
    static bool initial_column_width_set = false;
    if (!initial_column_width_set) {
        ImGui::SetColumnWidth(0, 250.0f);
        initial_column_width_set = true;
    }

    renderSidebar();

    ImGui::NextColumn();

    renderMainContent();

    if (cameraMode != CameraMode::STATIC) {
        processRealTimeFrame();
    }

    ImGui::Columns(1);
    ImGui::End();
}

void Gui::renderSidebar() {
    ImGui::Text("CROP & WEED SEGMENTATION");
    ImGui::Separator();
    ImGui::Spacing();

    if (ImGui::Selectable("Home", currentState == State::HOME)) currentState = State::HOME;
    if (ImGui::Selectable("Image Processing", currentState == State::PROCESSING)) currentState = State::PROCESSING;
    if (ImGui::Selectable("Segmentation", currentState == State::SEGMENTATION)) currentState = State::SEGMENTATION;
    if (ImGui::Selectable("Analysis", currentState == State::ANALYSIS)) currentState = State::ANALYSIS;
    if (ImGui::Selectable("Live Dashboard", currentState == State::DASHBOARD)) currentState = State::DASHBOARD;
    
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    ImGui::Text("DEMO MODES");
    if (ImGui::RadioButton("Static Image", cameraMode == CameraMode::STATIC)) {
        cameraMode = CameraMode::STATIC;
        cap.release();
    }
    if (ImGui::RadioButton("Live Camera", cameraMode == CameraMode::LIVE)) {
        cameraMode = CameraMode::LIVE;
        cap.open(0);
        currentState = State::DASHBOARD;
        machineState = MachineState::SCANNING;
    }
    if (ImGui::RadioButton("Simulation", cameraMode == CameraMode::SIMULATION)) {
        cameraMode = CameraMode::SIMULATION;
        simulationBaseImage = cv::imread(imagePathBuffer);
        simulationScrollY = 0;
        currentState = State::DASHBOARD;
        machineState = MachineState::SCANNING;
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    // Analysis Controls
    ImGui::InputText("Image Path", imagePathBuffer, IM_ARRAYSIZE(imagePathBuffer));
    
    if (ImGui::Button("Start Analysis", ImVec2(-1, 0))) {
        if (processor.loadImage(imagePathBuffer)) {
            processor.preprocess();
            processor.convertColorSpaces();
            
            detector.detect(processor.getPreprocessedImage(), processor.getHsvImage());
            detector.applyMorphology();
            
            segmenter.segment(processor.getPreprocessedImage(), detector.getCleanMask());
            
            analyzer.analyze(segmenter.getCropMask(), segmenter.getWeedMask());
            
            // Update Textures for UI
            updateTexture("Original", processor.getOriginalImage());
            updateTexture("Preprocessed", processor.getPreprocessedImage());
            updateTexture("HSV", processor.getHsvImage());
            updateTexture("Raw Mask", detector.getRawMask());
            updateTexture("Clean Mask", detector.getCleanMask());
            updateTexture("Crop Mask", segmenter.getCropMask());
            updateTexture("Weed Mask", segmenter.getWeedMask());
            updateTexture("Result", segmenter.getResultImage());
            
            processCompleted = true;
            currentState = State::PROCESSING;
        } else {
            ImGui::OpenPopup("Error");
        }
    }

    if (ImGui::BeginPopupModal("Error", NULL, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::Text("Failed to load image. Check the path.");
        if (ImGui::Button("OK", ImVec2(120, 0))) { ImGui::CloseCurrentPopup(); }
        ImGui::EndPopup();
    }
}

void Gui::renderMainContent() {
    if (!processCompleted && currentState != State::HOME) {
        ImGui::Text("Please load an image and run analysis first.");
        return;
    }

    // Helper macro to draw images
    auto DrawImage = [&](const std::string& name) {
        if (textures.find(name) != textures.end()) {
            ImGui::Text("%s", name.c_str());
            float width = ImGui::GetColumnWidth() - 20;
            float height = width * (textureSizes[name].height / (float)textureSizes[name].width);
            ImGui::Image((void*)(intptr_t)textures[name], ImVec2(width, height));
            ImGui::Spacing();
        }
    };

    switch (currentState) {
        case State::DASHBOARD:
            renderLiveDashboard();
            break;

        case State::HOME:
            ImGui::Text("Welcome to Crop and Weed Segmentation System");
            ImGui::BulletText("Enter the path to a field image in the sidebar.");
            ImGui::BulletText("Click 'Start Analysis' to process.");
            if (processCompleted) {
                ImGui::Separator();
                DrawImage("Original");
            }
            break;

        case State::PROCESSING:
            DrawImage("Preprocessed");
            DrawImage("HSV");
            DrawImage("Raw Mask");
            DrawImage("Clean Mask");
            break;

        case State::SEGMENTATION:
            DrawImage("Crop Mask");
            DrawImage("Weed Mask");
            DrawImage("Result");
            break;

        case State::ANALYSIS:
            ImGui::Text("Statistical Analysis");
            ImGui::Separator();
            std::string report = analyzer.getReport(segmenter.getNumCrops(), segmenter.getNumWeeds());
            ImGui::TextUnformatted(report.c_str());
            
            if (ImGui::Button("Export Results")) {
                std::string base = imagePathBuffer;
                size_t lastSlash = base.find_last_of("/\\");
                if (lastSlash != std::string::npos) base = base.substr(lastSlash + 1);
                
                cv::imwrite("output_result_" + base, segmenter.getResultImage());
                cv::imwrite("output_crop_mask_" + base, segmenter.getCropMask());
                cv::imwrite("output_weed_mask_" + base, segmenter.getWeedMask());
                ImGui::OpenPopup("Exported");
            }

            if (ImGui::BeginPopupModal("Exported", NULL, ImGuiWindowFlags_AlwaysAutoResize)) {
                ImGui::Text("Results exported to application directory.");
                if (ImGui::Button("OK", ImVec2(120, 0))) { ImGui::CloseCurrentPopup(); }
                ImGui::EndPopup();
            }
            break;
    }
}

void Gui::processRealTimeFrame() {
    cv::Mat frame;
    
    if (cameraMode == CameraMode::LIVE) {
        if (!cap.isOpened() || !cap.read(frame)) return;
    } else if (cameraMode == CameraMode::SIMULATION) {
        if (simulationBaseImage.empty()) return;
        
        int h = simulationBaseImage.rows;
        int w = simulationBaseImage.cols;
        int cropH = SIMULATION_WINDOW_HEIGHT;
        if (cropH > h) cropH = h;
        
        // Machine scanning only progresses if not plucking or moving
        if (machineState == MachineState::SCANNING || machineState == MachineState::ACTIVE) {
            simulationScrollY += simulationSpeed;
            if (simulationScrollY + cropH >= h) {
                simulationScrollY = 0; // loop back
            }
        }
        
        cv::Rect cropRegion(0, simulationScrollY, w, cropH);
        frame = simulationBaseImage(cropRegion).clone();
    }
    
    if (frame.empty()) return;

    processor.setFrame(frame);
    detector.detect(processor.getPreprocessedImage(), processor.getHsvImage());
    detector.applyMorphology();
    segmenter.segment(processor.getPreprocessedImage(), detector.getCleanMask());
    
    totalWeedsDetected = segmenter.getNumWeeds();
    totalCropsDetected = segmenter.getNumCrops();
    
    // Machine Logic
    if (machineState == MachineState::ACTIVE || machineState == MachineState::SCANNING) {
        machineState = MachineState::SCANNING;
        
        const auto& weeds = segmenter.getWeedRectangles();
        if (!weeds.empty()) {
            // Pick the first weed
            currentTargetWeed = weeds[0];
            machineState = MachineState::DETECTED;
            
            // Set machine start pos at bottom center
            machinePos = cv::Point(frame.cols / 2, frame.rows);
        }
    } 
    else if (machineState == MachineState::DETECTED) {
        machineState = MachineState::MOVING_TO_TARGET;
    }
    else if (machineState == MachineState::MOVING_TO_TARGET) {
        cv::Point targetCenter(currentTargetWeed.x + currentTargetWeed.width/2, currentTargetWeed.y + currentTargetWeed.height/2);
        
        // Move towards target
        int speed = 10;
        int dx = targetCenter.x - machinePos.x;
        int dy = targetCenter.y - machinePos.y;
        float dist = std::sqrt(dx*dx + dy*dy);
        
        if (dist < speed) {
            machinePos = targetCenter;
            machineState = MachineState::PLUCKING;
            pluckingTimer = 20; // FPS based frames
        } else {
            machinePos.x += (dx / dist) * speed;
            machinePos.y += (dy / dist) * speed;
        }
    }
    else if (machineState == MachineState::PLUCKING) {
        pluckingTimer--;
        if (pluckingTimer <= 0) {
            machineState = MachineState::REMOVED;
            totalWeedsRemoved++;
        }
    }
    else if (machineState == MachineState::REMOVED) {
        // Weed is removed, resume scanning
        machineState = MachineState::SCANNING;
    }

    // If a weed is currently targeted and we are plucking/removed, visually remove it from the pipeline
    if (machineState == MachineState::PLUCKING || machineState == MachineState::REMOVED || machineState == MachineState::MOVING_TO_TARGET) {
        if (machineState == MachineState::PLUCKING) {
             cv::circle(segmenter.getResultImage(), machinePos, 15, cv::Scalar(0, 255, 255), -1);
             cv::putText(segmenter.getResultImage(), "PLUCKING", machinePos, cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 0), 2);
        }
        
        if (machineState == MachineState::REMOVED) {
             segmenter.maskOutWeed(currentTargetWeed);
        }
        
        // Draw the robotic arm (Line from bottom center to machinePos)
        cv::line(segmenter.getResultImage(), cv::Point(frame.cols / 2, frame.rows), machinePos, cv::Scalar(200, 200, 200), 10);
        cv::circle(segmenter.getResultImage(), machinePos, 8, cv::Scalar(100, 100, 255), -1);
    }
    
    analyzer.analyze(segmenter.getCropMask(), segmenter.getWeedMask());
    updateTexture("Live Result", segmenter.getResultImage());
}

void Gui::renderLiveDashboard() {
    ImGui::Text("SMART WEED REMOVAL SYSTEM");
    ImGui::Separator();
    
    ImGui::Columns(2, "DashColumns");
    ImGui::SetColumnWidth(0, ImGui::GetWindowWidth() * 0.7f);
    
    // Left side - Video Feed
    if (textures.find("Live Result") != textures.end()) {
        float width = ImGui::GetColumnWidth() - 20;
        float height = width * (textureSizes["Live Result"].height / (float)textureSizes["Live Result"].width);
        ImGui::Image((void*)(intptr_t)textures["Live Result"], ImVec2(width, height));
    } else {
        ImGui::Text("Starting Camera/Simulation...");
    }
    
    ImGui::NextColumn();
    // Right side - Stats and Status
    ImGui::Text("MACHINE STATUS");
    ImGui::Separator();
    
    std::string mStatus = "ACTIVE";
    std::string action = "WAITING";
    
    if (machineState == MachineState::SCANNING) action = "SCANNING FIELD";
    else if (machineState == MachineState::DETECTED) action = "WEED DETECTED";
    else if (machineState == MachineState::MOVING_TO_TARGET) action = "MOVING TO TARGET";
    else if (machineState == MachineState::PLUCKING) action = "PLUCKING WEED...";
    else if (machineState == MachineState::REMOVED) action = "WEED REMOVED ✓";
    
    if (cameraMode == CameraMode::LIVE) mStatus = "LIVE CAMERA";
    else if (cameraMode == CameraMode::SIMULATION) mStatus = "SIMULATION";
    
    ImGui::TextColored(ImVec4(0.0f, 1.0f, 0.0f, 1.0f), "Mode: %s", mStatus.c_str());
    ImGui::TextColored(ImVec4(1.0f, 1.0f, 0.0f, 1.0f), "Action: %s", action.c_str());
    ImGui::Spacing();
    
    ImGui::Text("STATISTICS");
    ImGui::Separator();
    char buf[128];
    sprintf(buf, "%d", totalCropsDetected);
    ImGui::LabelText(buf, "Crops Detected");
    
    sprintf(buf, "%d", totalWeedsDetected);
    ImGui::LabelText(buf, "Weeds Detected");
    
    sprintf(buf, "%d", totalWeedsRemoved);
    ImGui::LabelText(buf, "Weeds Removed");
    
    ImGui::Spacing();
    ImGui::Separator();
    if (machineState == MachineState::MOVING_TO_TARGET || machineState == MachineState::PLUCKING) {
        ImGui::Text("Current Target:");
        ImGui::Text("X: %d, Y: %d", currentTargetWeed.x, currentTargetWeed.y);
    }
    
    ImGui::Columns(1);
}

