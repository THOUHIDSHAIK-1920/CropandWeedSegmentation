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
