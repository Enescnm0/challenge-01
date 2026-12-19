#pragma once
/*
 * Native C++17 ONNXRuntime + TI AM67A C7x-MMA 4-TOPS TIDL NPU Dedektoru
 * - OrtSessionOptionsAppendExecutionProvider_Tidl ile dogrudan C7x-MMA NPU (Core 1 / Core 2)
 * - 6-cikti ham YOLOv8n DFL + NMS dekoderi (<0.15 ms)
 * - Sifir Python GIL, sifir gereksiz kopya
 */

#include <onnxruntime_cxx_api.h>
#include "core/providers/tidl/tidl_provider_factory.h"
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "tracker_mpc.hpp"

class TidlNpuDetector {
public:
    TidlNpuDetector(Ort::Env& env, const std::string& onnx_path, const std::string& artifacts_dir,
                    int core_number = 1, int imgsz = 320, float conf_thres = 0.56f, float iou_thres = 0.45f)
        : imgsz_(imgsz), conf_thres_(conf_thres), iou_thres_(iou_thres), core_number_(core_number) {
        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(2);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);

        if (!artifacts_dir.empty()) {
            c_api_tidl_options tidl_opts{};
            OrtStatus* def_st = OrtSessionsOptionsSetDefault_Tidl(&tidl_opts);
            if (def_st != nullptr) Ort::GetApi().ReleaseStatus(def_st);
            std::strncpy(tidl_opts.artifacts_folder, artifacts_dir.c_str(), sizeof(tidl_opts.artifacts_folder) - 1);
            tidl_opts.core_number = core_number_;
            tidl_opts.debug_level = 0;

            OrtStatus* st = OrtSessionOptionsAppendExecutionProvider_Tidl(so, &tidl_opts);
            if (st == nullptr) {
                provider_ = "TIDLExecutionProvider";
            } else {
                const OrtApi& api = Ort::GetApi();
                std::cerr << "[UYARI] TIDL Core " << core_number_ << " eklenemedi: "
                          << api.GetErrorMessage(st) << " -> CPU'ya geciliyor\n";
                api.ReleaseStatus(st);
                provider_ = "CPUExecutionProvider";
            }
        }

        session_ = std::make_unique<Ort::Session>(env, onnx_path.c_str(), so);
        Ort::AllocatorWithDefaultOptions alloc;

        auto in_name = session_->GetInputNameAllocated(0, alloc);
        input_name_str_ = in_name.get();
        input_names_.push_back(input_name_str_.c_str());

        size_t n_out = session_->GetOutputCount();
        output_name_strs_.reserve(n_out);
        for (size_t i = 0; i < n_out; ++i) {
            auto on = session_->GetOutputNameAllocated(i, alloc);
            output_name_strs_.push_back(on.get());
        }
        for (const auto& s : output_name_strs_) output_names_.push_back(s.c_str());

        input_shape_ = {1, 3, imgsz_, imgsz_};
        mem_info_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        canvas_ = cv::Mat(imgsz_, imgsz_, CV_8UC3, cv::Scalar(114, 114, 114));
        clahe_ = cv::createCLAHE(2.2, cv::Size(8, 8));
    }

    const std::string& provider() const { return provider_; }
    int imgsz() const { return imgsz_; }

    std::vector<Detection> detect(const cv::Mat& frame_bgr) {
        const int orig_h = frame_bgr.rows;
        const int orig_w = frame_bgr.cols;

        // Letterbox into reusable canvas_
        float r = std::min(float(imgsz_) / orig_h, float(imgsz_) / orig_w);
        int nw = std::max(1, int(std::round(orig_w * r)));
        int nh = std::max(1, int(std::round(orig_h * r)));
        int dw = (imgsz_ - nw) / 2;
        int dh = (imgsz_ - nh) / 2;

        canvas_.setTo(cv::Scalar(114, 114, 114));
        cv::resize(frame_bgr, resized_, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);

        // Fast local-contrast boost on small resized_ ROI (<0.4ms) -> separates dark drones from brown/cluttered backgrounds
        cv::cvtColor(resized_, ycrcb_, cv::COLOR_BGR2YCrCb);
        cv::extractChannel(ycrcb_, y_ch_, 0);
        clahe_->apply(y_ch_, y_eq_);
        cv::insertChannel(y_eq_, ycrcb_, 0);
        cv::cvtColor(ycrcb_, resized_, cv::COLOR_YCrCb2BGR);

        resized_.copyTo(canvas_(cv::Rect(dw, dh, nw, nh)));

        // Fast NEON C++ BGR->RGB + /255.0 + HWC->NCHW
        cv::dnn::blobFromImage(canvas_, blob_, 1.0 / 255.0, cv::Size(), cv::Scalar(), true, false, CV_32F);

        Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
            mem_info_, reinterpret_cast<float*>(blob_.data), size_t(3 * imgsz_ * imgsz_),
            input_shape_.data(), input_shape_.size());

        auto outputs = session_->Run(Ort::RunOptions{nullptr},
                                     input_names_.data(), &in_tensor, 1,
                                     output_names_.data(), output_names_.size());

        return decode_rawhead_6(outputs, orig_w, orig_h, r, float(dw), float(dh));
    }

private:
    std::vector<Detection> decode_rawhead_6(std::vector<Ort::Value>& outs,
                                            int orig_w, int orig_h, float ratio, float dw, float dh) {
        // Pair box (C=64) and cls (C=1) maps by (fh, fw)
        struct MapInfo {
            const float* data = nullptr;
            int c = 0, h = 0, w = 0;
        };
        std::vector<MapInfo> boxes, clss;
        for (auto& ov : outs) {
            auto shape = ov.GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 4) continue;
            MapInfo mi{ov.GetTensorData<float>(), int(shape[1]), int(shape[2]), int(shape[3])};
            if (mi.c == 64) boxes.push_back(mi);
            else clss.push_back(mi);
        }

        const float conf_clamped = std::clamp(conf_thres_, 1e-6f, 1.0f - 1e-6f);
        const float logit_thres = std::log(conf_clamped / (1.0f - conf_clamped));

        std::vector<Detection> cands;
        for (const auto& bm : boxes) {
            const MapInfo* cm = nullptr;
            for (const auto& c : clss) {
                if (c.h == bm.h && c.w == bm.w) { cm = &c; break; }
            }
            if (!cm) continue;

            const int fh = bm.h, fw = bm.w, hw = fh * fw;
            const float stride = float(imgsz_) / float(fh);
            const float* cdata = cm->data;
            const float* bdata = bm.data;

            for (int y = 0; y < fh; ++y) {
                for (int x = 0; x < fw; ++x) {
                    int idx = y * fw + x;
                    float logit = cdata[idx];
                    if (logit < logit_thres) continue;
                    float score = 1.0f / (1.0f + std::exp(-logit));

                    // DFL decode: 4 sides x 16 bins
                    float ltrb[4];
                    for (int s = 0; s < 4; ++s) {
                        float mx = -1e9f;
                        float vals[16];
                        for (int b = 0; b < 16; ++b) {
                            float v = bdata[(s * 16 + b) * hw + idx];
                            vals[b] = v;
                            if (v > mx) mx = v;
                        }
                        float sum_e = 0.0f, acc = 0.0f;
                        for (int b = 0; b < 16; ++b) {
                            float e = std::exp(vals[b] - mx);
                            sum_e += e;
                            acc += e * float(b);
                        }
                        ltrb[s] = acc / std::max(1e-9f, sum_e);
                    }

                    float ax = float(x) + 0.5f;
                    float ay = float(y) + 0.5f;
                    float x1 = std::clamp(((ax - ltrb[0]) * stride - dw) / ratio, 0.0f, float(orig_w - 1));
                    float y1 = std::clamp(((ay - ltrb[1]) * stride - dh) / ratio, 0.0f, float(orig_h - 1));
                    float x2 = std::clamp(((ax + ltrb[2]) * stride - dw) / ratio, 0.0f, float(orig_w - 1));
                    float y2 = std::clamp(((ay + ltrb[3]) * stride - dh) / ratio, 0.0f, float(orig_h - 1));
                    if (x2 - x1 >= 3.0f && y2 - y1 >= 3.0f) {
                        cands.push_back(Detection{x1, y1, x2, y2, score, 0});
                    }
                }
            }
        }

        // Greedy NMS
        std::sort(cands.begin(), cands.end(), [](const Detection& a, const Detection& b) { return a.conf > b.conf; });
        std::vector<Detection> keep;
        std::vector<bool> sup(cands.size(), false);
        for (size_t i = 0; i < cands.size(); ++i) {
            if (sup[i]) continue;
            keep.push_back(cands[i]);
            for (size_t j = i + 1; j < cands.size(); ++j) {
                if (sup[j]) continue;
                float ix1 = std::max(cands[i].x1, cands[j].x1);
                float iy1 = std::max(cands[i].y1, cands[j].y1);
                float ix2 = std::min(cands[i].x2, cands[j].x2);
                float iy2 = std::min(cands[i].y2, cands[j].y2);
                float inter = std::max(0.0f, ix2 - ix1) * std::max(0.0f, iy2 - iy1);
                float ua = cands[i].w() * cands[i].h() + cands[j].w() * cands[j].h() - inter;
                if (inter / std::max(1.0f, ua) > iou_thres_) sup[j] = true;
            }
        }
        return keep;
    }

    int imgsz_;
    float conf_thres_;
    float iou_thres_;
    int core_number_;
    std::string provider_ = "CPUExecutionProvider";
    std::unique_ptr<Ort::Session> session_;
    std::string input_name_str_;
    std::vector<const char*> input_names_;
    std::vector<std::string> output_name_strs_;
    std::vector<const char*> output_names_;
    std::vector<int64_t> input_shape_;
    Ort::MemoryInfo mem_info_{nullptr};
    cv::Mat canvas_, resized_, blob_, ycrcb_, y_ch_, y_eq_;
    cv::Ptr<cv::CLAHE> clahe_;
};
