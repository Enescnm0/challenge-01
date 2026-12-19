/*
 * T3 Gemstone O1 Obsidian — Saf C++17 Gercek Ucus Gorev Bilgisayari (gemstone_flight_cpp)
 * =======================================================================================
 * - IMX296 Global Shutter (imx296_fast_fov, 704x544 NV12, 0-gecikme double-buffer thread)
 * - Cift Cekirdekli Tam 4-TOPS C7x-MMA NPU (ONNXRuntime TIDL C++ API, Core 1 + Core 2)
 * - Siki-Kutulu ByteTrack + 4-Eksenli MPC (N=10) + IMU Sanal Gimbal + Cikis-Yonlu Arama
 * - Dahili ArduCopter MAVLink v2 (udpin:127.0.0.1:14551, Guvenlik Kilidi: Sadece ARMED+GUIDED)
 * - Donmasiz Wi-Fi H.264 RTP HUD Yayini (v4l2h264enc, gop=12, bitrate=1.6Mbps, in-place ROI HUD)
 */

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "mavlink_v2.hpp"
#include "npu_detector.hpp"
#include "tracker_mpc.hpp"

static std::atomic<bool> g_stop{false};
static void handle_signal(int) { g_stop.store(true); }

// ---------------- Zero-Copy IMX296 NV12 Pipe Reader ----------------
class IMX296PipeCpp {
public:
    IMX296PipeCpp(const std::string& bin_path, int w, int h)
        : bin_path_(bin_path), w_(w), h_(h), fbytes_(size_t(w) * h * 3 / 2) {
        bufs_[0].resize(fbytes_);
        bufs_[1].resize(fbytes_);
    }

    ~IMX296PipeCpp() { stop(); }

    bool start() {
        // Configure CSI0 media pipeline
        int rc = std::system(
            "pkill -9 -x imx296_fast_fov imx296_phone_isp imx296_60fps 2>/dev/null || true; "
            "media-ctl -d /dev/media0 -V '\"imx296 5-001a\":0 [fmt:SBGGR10_1X10/1456x1088 field:none]' 2>/dev/null || true; "
            "media-ctl -d /dev/media0 -V '\"cdns_csi2rx.30101000.csi-bridge\":0 [fmt:SBGGR10_1X10/1456x1088 field:none]' 2>/dev/null || true; "
            "media-ctl -d /dev/media0 -V '\"30102000.ticsi2rx\":0 [fmt:SBGGR10_1X10/1456x1088 field:none]' 2>/dev/null || true; "
            "v4l2-ctl -d /dev/video2 --set-fmt-video=width=1456,height=1088,pixelformat=BG10 >/dev/null 2>&1 || true");
        (void)rc;

        std::string cmd = bin_path_ + " 2>/dev/null";
        pipe_ = popen(cmd.c_str(), "r");
        if (!pipe_) return false;
        running_ = true;
        reader_ = std::thread(&IMX296PipeCpp::reader_loop, this);
        return true;
    }

    bool read_latest(uint64_t& last_seq, cv::Mat& out_bgr, int timeout_ms = 2000) {
        std::unique_lock<std::mutex> lk(mtx_);
        bool ok = cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                               [&] { return g_stop.load() || !running_ || (ready_idx_ >= 0 && seq_ != last_seq); });
        if (!ok || g_stop.load() || !running_ || ready_idx_ < 0 || seq_ == last_seq) return false;

        int ridx = ready_idx_;
        last_seq = seq_;
        // Copy raw NV12 quickly (~0.15ms) and release lock before BGR convert
        local_nv12_ = bufs_[ridx];
        lk.unlock();

        cv::Mat nv12_mat(h_ * 3 / 2, w_, CV_8UC1, local_nv12_.data());
        cv::cvtColor(nv12_mat, out_bgr, cv::COLOR_YUV2BGR_NV12);
        return true;
    }

    void stop() {
        running_ = false;
        cv_.notify_all();
        int rc = std::system("pkill -9 -x imx296_fast_fov imx296_phone_isp imx296_60fps 2>/dev/null || true");
        (void)rc;
        if (reader_.joinable()) reader_.join();
        if (pipe_) { pclose(pipe_); pipe_ = nullptr; }
    }

private:
    void reader_loop() {
        int fd = fileno(pipe_);
        while (running_ && !g_stop.load()) {
            int widx = write_idx_;
            size_t got = 0;
            uint8_t* dst = bufs_[widx].data();
            while (got < fbytes_ && running_ && !g_stop.load()) {
                ssize_t r = ::read(fd, dst + got, fbytes_ - got);
                if (r <= 0) {
                    running_ = false;
                    cv_.notify_all();
                    return;
                }
                got += size_t(r);
            }
            if (got == fbytes_) {
                {
                    std::lock_guard<std::mutex> lk(mtx_);
                    ready_idx_ = widx;
                    write_idx_ = 1 - widx;
                    seq_++;
                }
                cv_.notify_one();
            }
        }
    }

    std::string bin_path_;
    int w_, h_;
    size_t fbytes_;
    FILE* pipe_ = nullptr;
    std::vector<uint8_t> bufs_[2], local_nv12_;
    int write_idx_ = 0, ready_idx_ = -1;
    uint64_t seq_ = 0;
    std::atomic<bool> running_{false};
    std::mutex mtx_;
    std::condition_variable cv_;
    std::thread reader_;
};

// ---------------- Tear-Free, In-Place Async H.264 RTP HUD Streamer ----------------
struct HudPacket {
    cv::Mat frame;
    bool has_lock = false;
    TrackState locked;
    std::vector<TrackState> all_tracks;
    PursuitCommand cmd;
    AttitudeState att;
    float fps = 0.0f;
    bool tx_active = false;
    bool pilot_override = false;
    bool alt_recovering = false;
    cv::Rect zoom_roi;
    std::string zoom_label;
};

class AsyncHudStreamerCpp {
public:
    AsyncHudStreamerCpp(const std::string& host, int port, int w, int h, int fps = 25, int bitrate = 1600000)
        : w_(w), h_(h) {
        // Wi-Fi dostu: gop=12 (her ~0.5sn IDR keyframe -> yari ekran donmasi SIFIR!), bitrate=1.6Mbps
        char cmd[512];
        std::snprintf(
            cmd, sizeof(cmd),
            "gst-launch-1.0 -q fdsrc ! "
            "rawvideoparse format=nv12 width=%d height=%d framerate=%d/1 colorimetry=bt601 ! "
            "queue max-size-buffers=1 leaky=downstream ! "
            "v4l2h264enc extra-controls=\"controls,video_bitrate=%d,video_gop_size=12,prepend_sps_and_pps_to_idr=1\" ! "
            "h264parse ! rtph264pay pt=96 mtu=1200 config-interval=1 ! "
            "udpsink host=%s port=%d sync=false 2>/dev/null",
            w_, h_, fps, bitrate, host.c_str(), port);
        std::printf("[UDP-HUD-CPP] Donanimsal H.264 RTP (GOP=12, 1.6Mbps) -> %s:%d (%dx%d@%d)\n",
                    host.c_str(), port, w_, h_, fps);
        std::fflush(stdout);
        pipe_ = popen(cmd, "w");
        nv12_buf_.resize(size_t(w_) * h_ * 3 / 2);
        running_ = true;
        worker_ = std::thread(&AsyncHudStreamerCpp::loop, this);
    }

    ~AsyncHudStreamerCpp() { stop(); }

    void submit(HudPacket&& pkt) {
        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<float>(now - last_sub_).count() < (1.0f / 25.0f)) return;
        last_sub_ = now;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            pending_ = std::move(pkt);
            has_pending_ = true;
        }
        cv_.notify_one();
    }

    void stop() {
        running_ = false;
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        if (pipe_) {
            std::fflush(pipe_);
            int rc = std::system("pkill -INT -x gst-launch-1.0 2>/dev/null || true");
            (void)rc;
            pclose(pipe_);
            pipe_ = nullptr;
        }
    }

private:
    static void draw_hud_inplace(HudPacket& p) {
        cv::Mat& img = p.frame;
        int w = img.cols, h = img.rows;
        int cx = w / 2, cy = h / 2;

        cv::Scalar col(0, 180, 255); // SEARCHING
        if (p.cmd.mode == "TRACKING") col = cv::Scalar(255, 200, 0);
        else if (p.cmd.mode == "CENTER_LOCKED") col = cv::Scalar(60, 255, 60);
        else if (p.cmd.mode == "COASTING") col = cv::Scalar(0, 140, 255);

        // Zoom ROI box if active
        if (p.zoom_roi.width > 0) {
            cv::rectangle(img, p.zoom_roi, cv::Scalar(255, 220, 0), 1);
            if (!p.zoom_label.empty()) {
                cv::putText(img, p.zoom_label, cv::Point(p.zoom_roi.x + 6, std::max(18, p.zoom_roi.y + 18)),
                            cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 220, 0), 1);
            }
        }

        // Crosshair
        cv::line(img, {cx - 18, cy}, {cx + 18, cy}, col, 1);
        cv::line(img, {cx, cy - 18}, {cx, cy + 18}, col, 1);
        cv::circle(img, {cx, cy}, 22, col, 1);

        // Secondary tracks
        for (const auto& tr : p.all_tracks) {
            if (p.has_lock && tr.track_id == p.locked.track_id) continue;
            cv::rectangle(img, cv::Point(int(tr.x1()), int(tr.y1())),
                          cv::Point(int(tr.x2()), int(tr.y2())), cv::Scalar(160, 160, 160), 1);
        }

        // Locked target
        if (p.has_lock) {
            int x1 = int(p.locked.x1()), y1 = int(p.locked.y1());
            int x2 = int(p.locked.x2()), y2 = int(p.locked.y2());
            int tx = int(p.locked.cx), ty = int(p.locked.cy);
            cv::rectangle(img, {x1, y1}, {x2, y2}, col, 2);
            cv::circle(img, {tx, ty}, 4, cv::Scalar(0, 0, 255), -1);
            cv::line(img, {cx, cy}, {tx, ty}, col, 1);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "S500 #%d | %.2f | %.1fm",
                          p.locked.track_id, p.locked.conf, p.locked.distance_m);
            cv::putText(img, lbl, {x1, std::max(18, y1 - 6)}, cv::FONT_HERSHEY_SIMPLEX, 0.50, col, 2);
        }

        // Ultra-fast ROI-only panel darkening (NO full-frame copy or addWeighted!)
        int pw = std::min(430, w - 16), ph = 172;
        cv::Mat roi = img(cv::Rect(8, 8, pw, ph));
        roi *= 0.28; // In-place NEON multiply on small ROI only (~0.1ms!)
        cv::rectangle(img, {8, 8, pw, ph}, col, 1);

        char l1[128], l2[128], l3[128], l4[128], l5[128], l6[128];
        std::snprintf(l1, sizeof(l1), "T3 GEMSTONE O1 C++ 4-TOPS NPU | %.1f FPS", p.fps);
        std::snprintf(l2, sizeof(l2), "DURUM: %s | %s", p.cmd.mode.c_str(), p.cmd.status_text.c_str());
        std::snprintf(l3, sizeof(l3), "MPC: vx=%+.2f vy=%+.2f vz=%+.2f yaw=%+.1f deg/s",
                      p.cmd.vx_forward_mps, p.cmd.vy_right_mps, p.cmd.vz_down_mps, p.cmd.yaw_rate_deg_s());
        std::snprintf(l4, sizeof(l4), "FC: %s (%s) Alt=%.1fm | R=%+.1f P=%+.1f",
                      p.att.mode_name(), p.att.armed ? "ARMED" : "DIS", p.att.rel_alt_m,
                      p.att.roll_deg(), p.att.pitch_deg());
        const char* tx_lbl = p.pilot_override ? "KUMANDA DEVRALDI!"
                             : (p.alt_recovering ? "IRTIFA>15m -> 10m INIS"
                             : (p.tx_active ? "AKTIF (GUIDED)" : "KILITLI (GUVENLI)"));
        std::snprintf(l5, sizeof(l5), "TX: %s | %s", tx_lbl,
                      p.zoom_label.empty() ? "GENIS ACI 1.0x" : p.zoom_label.c_str());
        std::snprintf(l6, sizeof(l6), "MOT PWM: M1=%u M2=%u M3=%u M4=%u us",
                      p.att.motor_pwm[0], p.att.motor_pwm[1], p.att.motor_pwm[2], p.att.motor_pwm[3]);

        cv::putText(img, l1, {16, 30}, cv::FONT_HERSHEY_SIMPLEX, 0.50, {240, 240, 240}, 2);
        cv::putText(img, l2, {16, 56}, cv::FONT_HERSHEY_SIMPLEX, 0.48, col, 1);
        cv::putText(img, l3, {16, 82}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {140, 255, 175}, 1);
        cv::putText(img, l4, {16, 108}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {255, 210, 140}, 1);
        cv::putText(img, l5, {16, 134}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {180, 220, 255}, 1);
        cv::putText(img, l6, {16, 160}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {255, 255, 140}, 1);
    }

    void write_nv12(const cv::Mat& bgr) {
        if (!pipe_) return;
        cv::Mat src = (bgr.cols == w_ && bgr.rows == h_) ? bgr : cv::Mat();
        if (src.empty()) cv::resize(bgr, src, cv::Size(w_, h_));
        cv::cvtColor(src, i420_, cv::COLOR_BGR2YUV_I420);
        const size_t y_sz = size_t(w_) * h_;
        const size_t uv_sz = y_sz / 4;
        std::memcpy(nv12_buf_.data(), i420_.data, y_sz);
        const uint8_t* u = i420_.data + y_sz;
        const uint8_t* v = u + uv_sz;
        uint8_t* dst = nv12_buf_.data() + y_sz;
        for (size_t i = 0; i < uv_sz; ++i) {
            dst[2 * i] = u[i];
            dst[2 * i + 1] = v[i];
        }
        size_t wr = std::fwrite(nv12_buf_.data(), 1, nv12_buf_.size(), pipe_);
        (void)wr;
        std::fflush(pipe_);
    }

    void loop() {
        while (running_) {
            HudPacket pkt;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait_for(lk, std::chrono::milliseconds(100), [&] { return !running_ || has_pending_; });
                if (!running_) break;
                if (!has_pending_) continue;
                pkt = std::move(pending_);
                has_pending_ = false;
            }
            draw_hud_inplace(pkt);
            write_nv12(pkt.frame);
        }
    }

    int w_, h_;
    FILE* pipe_ = nullptr;
    cv::Mat i420_;
    std::vector<uint8_t> nv12_buf_;
    std::atomic<bool> running_{false};
    std::mutex mtx_;
    std::condition_variable cv_;
    HudPacket pending_;
    bool has_pending_ = false;
    std::chrono::steady_clock::time_point last_sub_{};
    std::thread worker_;
};

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::string model_path = "models/gemstone_o1_tidl_yolov8n_320_relu_npu.onnx";
    std::string artifacts_dir = "models/tidl_artifacts_am67a_320_relu";
    std::string cam_bin = "/home/gemstone/imx296-setup/imx296_fast_fov";
    std::string test_image = "";
    std::string gcs_ip = "";
    int gcs_port = 5000;
    int npu_cores = 2;
    int imgsz = 320;
    float conf = 0.70f;
    bool live_mav = true;
    bool auto_arm = true;
    bool auto_takeoff = true;
    bool bench_nogps = false;
    bool land_on_exit = true;
    bool adaptive_zoom = true;
    float max_alt_m = 15.0f;
    float recover_alt_m = 10.0f;
    float desired_dist_m = 7.0f;
    std::string log_csv_path = "motor_log.csv";
    int log_udp_port = 5005;
    int max_frames = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") model_path = next();
        else if (a == "--tidl-artifacts") artifacts_dir = next();
        else if (a == "--cam-bin") cam_bin = next();
        else if (a == "--test-image") test_image = next();
        else if (a == "--stream-gcs-ip") gcs_ip = next();
        else if (a == "--stream-gcs-port") gcs_port = std::stoi(next());
        else if (a == "--npu-cores") npu_cores = std::stoi(next());
        else if (a == "--imgsz") imgsz = std::stoi(next());
        else if (a == "--conf") conf = std::stof(next());
        else if (a == "--no-mavlink") live_mav = false;
        else if (a == "--auto-arm") auto_arm = true;
        else if (a == "--no-auto-arm") auto_arm = false;
        else if (a == "--auto-takeoff") auto_takeoff = true;
        else if (a == "--no-auto-takeoff") auto_takeoff = false;
        else if (a == "--bench-nogps") bench_nogps = true;
        else if (a == "--no-land-on-exit") land_on_exit = false;
        else if (a == "--log-csv") log_csv_path = next();
        else if (a == "--max-alt") max_alt_m = std::stof(next());
        else if (a == "--recover-alt") recover_alt_m = std::stof(next());
        else if (a == "--desired-dist") desired_dist_m = std::stof(next());
        else if (a == "--no-zoom") adaptive_zoom = false;
        else if (a == "--adaptive-zoom") adaptive_zoom = true;
        else if (a == "--max-frames") max_frames = std::stoi(next());
    }

    float low_conf = std::max(0.25f, std::min(conf * 0.78f, conf - 0.05f));
    std::printf("==================================================================\n");
    std::printf(" T3 GEMSTONE O1 — SAF C++17 GERCEK UCUS (4-TOPS NPU + MPC + MAVLINK)\n");
    std::printf(" Model : %s (%dpx, Conf=%.2f, NPU=%d cekirdek, Zoom=%s)\n",
                model_path.c_str(), imgsz, conf, npu_cores, adaptive_zoom ? "2.0x" : "KAPALI");
    std::printf(" HUD   : %s:%d (GOP=12, 1.6Mbps Wi-Fi Donmasiz)\n",
                gcs_ip.empty() ? "KAPALI" : gcs_ip.c_str(), gcs_port);
    std::printf("==================================================================\n");
    std::fflush(stdout);

    Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "gemstone_flight_cpp");
    auto det1 = std::make_unique<TidlNpuDetector>(env, model_path, artifacts_dir, 1, imgsz, low_conf, 0.45f);
    std::unique_ptr<TidlNpuDetector> det2;
    if (npu_cores == 2 && det1->provider().find("TIDL") != std::string::npos) {
        det2 = std::make_unique<TidlNpuDetector>(env, model_path, artifacts_dir, 2, imgsz, low_conf, 0.45f);
    }
    std::printf("[NPU-CPP] Core1=%s %s\n", det1->provider().c_str(),
                det2 ? ("+ Core2=" + det2->provider() + " (TAM 4-TOPS!)").c_str() : "");
    std::fflush(stdout);

    // Sirali NPU isitma (OpenVX/TIVX graf baslatma kilidini onler!)
    {
        cv::Mat dummy(imgsz, imgsz, CV_8UC3, cv::Scalar(114, 114, 114));
        det1->detect(dummy);
        if (det2) det2->detect(dummy);
    }

    MavlinkBridgeCpp mav(14551, live_mav, 3.0f, max_alt_m, recover_alt_m, land_on_exit, bench_nogps);
    if (live_mav) {
        if (!mav.connect(8.0f)) {
            std::printf("[UYARI] ArduCopter MAVLink baglanamadi, guvenli izleme modunda devam ediliyor.\n");
        } else if (auto_arm) {
            mav.auto_guided_and_arm(auto_takeoff, 5.0f);
        }
    }

    // Motor & MPC CSV log dosyasi + PC'ye canli UDP:5005 telemetri
    FILE* log_fp = nullptr;
    if (!log_csv_path.empty()) {
        log_fp = std::fopen(log_csv_path.c_str(), "w");
        if (log_fp) {
            std::fprintf(log_fp, "t_s,frame,fc_mode,armed,alt_m,roll_deg,pitch_deg,mpc_mode,locked,conf,dist_m,vx_mps,vy_mps,vz_mps,yaw_deg_s,m1_pwm,m2_pwm,m3_pwm,m4_pwm,tx_active\n");
            std::fflush(log_fp);
        }
    }
    int log_sock = -1;
    sockaddr_in log_addr{};
    if (!gcs_ip.empty() && log_udp_port > 0) {
        log_sock = socket(AF_INET, SOCK_DGRAM, 0);
        log_addr.sin_family = AF_INET;
        log_addr.sin_addr.s_addr = inet_addr(gcs_ip.c_str());
        log_addr.sin_port = htons(static_cast<uint16_t>(log_udp_port));
    }

    // S500 (0.50m * 1.15) @ HFOV=72deg -> target_size_ratio = 0.3957 / desired_dist_m (7.0m -> 0.0565)
    float target_ratio = std::clamp(0.3957f / std::max(2.0f, desired_dist_m), 0.025f, 0.18f);
    TargetTrackerCpp tracker(0.50f, 72.0f, conf, low_conf, 2, 12);
    MPCPursuitCpp mpc(72.0f, target_ratio, 3.8f, 28.0f);

    std::unique_ptr<IMX296PipeCpp> cam;
    cv::Mat static_img;
    if (!test_image.empty()) {
        static_img = cv::imread(test_image);
        if (static_img.empty()) { std::fprintf(stderr, "Test gorseli okunamadi: %s\n", test_image.c_str()); return 1; }
    } else {
        int cw = (cam_bin.find("60fps") != std::string::npos) ? 960 : 704;
        cam = std::make_unique<IMX296PipeCpp>(cam_bin, cw, 544);
        if (!cam->start()) { std::fprintf(stderr, "IMX296 pipe acilamadi!\n"); return 1; }
    }

    std::unique_ptr<AsyncHudStreamerCpp> hud;
    uint64_t last_seq = 0;
    int frame_idx = 0;
    float fps_ema = 30.0f;
    auto prev_tp = std::chrono::steady_clock::now();
    bool last_has_lock = false;
    TrackState last_locked{};

    auto detect_with_roi = [](TidlNpuDetector* d, const cv::Mat& img, const cv::Rect& roi) -> std::vector<Detection> {
        if (roi.width <= 0) return d->detect(img);
        auto res = d->detect(img(roi));
        for (auto& det : res) {
            det.x1 += roi.x; det.x2 += roi.x;
            det.y1 += roi.y; det.y2 += roi.y;
        }
        return res;
    };

    auto choose_roi = [&](int fw, int fh, int idx, std::string& label) -> cv::Rect {
        label.clear();
        if (!adaptive_zoom) return {};
        if (last_has_lock && !last_locked.is_coasting && std::max(last_locked.width, last_locked.height) < 120.0f) {
            int rw = std::min(fw, std::max(320, fw / 2));
            int rh = std::min(fh, std::max(256, fh / 2));
            int x1 = std::clamp(int(std::round(last_locked.cx)) - rw / 2, 0, fw - rw);
            int y1 = std::clamp(int(std::round(last_locked.cy)) - rh / 2, 0, fh - rh);
            label = "ROI ZOOM 2.0x LOCK";
            return {x1, y1, rw, rh};
        }
        if (!last_has_lock && (idx % 4 == 3)) {
            int rw = std::min(fw, std::max(320, fw / 2));
            int rh = std::min(fh, std::max(256, fh / 2));
            label = "ZOOM 2.0x TARAMA";
            return {(fw - rw) / 2, (fh - rh) / 2, rw, rh};
        }
        return {};
    };

    struct Pending {
        std::future<std::vector<Detection>> fut;
        cv::Mat frame;
        cv::Rect roi;
        std::string rlabel;
        bool active = false;
    } pend;

    auto t_start_log = std::chrono::steady_clock::now();
    auto process_done = [&](cv::Mat& fr, const std::vector<Detection>& dets,
                            const cv::Rect& roi, const std::string& rlabel) {
        auto now = std::chrono::steady_clock::now();
        float dt = std::clamp(std::chrono::duration<float>(now - prev_tp).count(), 0.001f, 0.25f);
        prev_tp = now;
        fps_ema = 0.85f * fps_ema + 0.15f * (1.0f / dt);

        mav.poll();
        const auto& att = mav.state();

        TrackState locked{};
        std::vector<TrackState> all_tr;
        bool has_lock = tracker.update(dets, fr.cols, fr.rows, dt, locked, all_tr);
        last_has_lock = has_lock;
        if (has_lock) last_locked = locked;

        PursuitCommand cmd = mpc.compute(has_lock ? &locked : nullptr, fr.cols, fr.rows, dt,
                                         att.roll_rad, att.pitch_rad);
        bool sent = mav.send_body_velocity(cmd.vx_forward_mps, cmd.vy_right_mps,
                                           cmd.vz_down_mps, cmd.yaw_rate_rad_s);

        // Motor PWM & MPC komutu CSV loglama (yerel + PC UDP:5005)
        {
            char row[256];
            float t_sec = std::chrono::duration<float>(now - t_start_log).count();
            int n = std::snprintf(
                row, sizeof(row),
                "%.3f,%d,%s,%d,%.2f,%.2f,%.2f,%s,%d,%.2f,%.2f,%.3f,%.3f,%.3f,%.2f,%u,%u,%u,%u,%d\n",
                t_sec, frame_idx, att.mode_name(), att.armed ? 1 : 0, att.rel_alt_m,
                att.roll_deg(), att.pitch_deg(), cmd.mode.c_str(),
                has_lock ? 1 : 0, has_lock ? locked.conf : 0.0f, has_lock ? locked.distance_m : 0.0f,
                cmd.vx_forward_mps, cmd.vy_right_mps, cmd.vz_down_mps, cmd.yaw_rate_deg_s(),
                att.motor_pwm[0], att.motor_pwm[1], att.motor_pwm[2], att.motor_pwm[3],
                sent ? 1 : 0);
            if (log_fp && n > 0) {
                std::fwrite(row, 1, size_t(n), log_fp);
                if (frame_idx % 10 == 0) std::fflush(log_fp);
            }
            if (log_sock >= 0 && n > 0) {
                sendto(log_sock, row, size_t(n), 0, reinterpret_cast<sockaddr*>(&log_addr), sizeof(log_addr));
            }
        }

        if (frame_idx % 30 == 0) {
            std::printf("[UCUS-CPP] %s%s | %.1f FPS | FC:%s(%s) Alt=%.1fm R=%+.1f P=%+.1f | "
                        "MPC:%s Locked=%s (%.2f) | vx=%+.2f yaw=%+.1f | MOT:[%u,%u,%u,%u] | %s\n",
                        det1->provider().c_str(), det2 ? "(x2)" : "", fps_ema,
                        att.mode_name(), att.armed ? "ARM" : "DIS", att.rel_alt_m,
                        att.roll_deg(), att.pitch_deg(), cmd.mode.c_str(),
                        has_lock ? "True" : "False", has_lock ? locked.conf : 0.0f,
                        cmd.vx_forward_mps, cmd.yaw_rate_deg_s(),
                        att.motor_pwm[0], att.motor_pwm[1], att.motor_pwm[2], att.motor_pwm[3],
                        sent ? "TX:AKTIF" : "TX:KILITLI(GUVENLI)");
            std::fflush(stdout);
        }

        if (!gcs_ip.empty()) {
            if (!hud) hud = std::make_unique<AsyncHudStreamerCpp>(gcs_ip, gcs_port, fr.cols, fr.rows, 25, 1600000);
            HudPacket hp;
            hp.frame = std::move(fr);
            hp.has_lock = has_lock;
            hp.locked = locked;
            hp.all_tracks = std::move(all_tr);
            hp.cmd = cmd;
            hp.att = att;
            hp.fps = fps_ema;
            hp.tx_active = sent;
            hp.pilot_override = mav.pilot_override();
            hp.alt_recovering = mav.alt_recovering();
            hp.zoom_roi = roi;
            hp.zoom_label = rlabel;
            hud->submit(std::move(hp));
        }
        frame_idx++;
    };

    auto t_start = std::chrono::steady_clock::now();
    int submit_idx = 0;
    while (!g_stop.load()) {
        cv::Mat frame;
        if (cam) {
            if (!cam->read_latest(last_seq, frame, 2500)) break;
        } else {
            frame = static_img.clone();
        }

        std::string rlabel;
        cv::Rect roi = choose_roi(frame.cols, frame.rows, submit_idx, rlabel);

        if (det2) {
            TidlNpuDetector* worker = (submit_idx % 2 == 0) ? det1.get() : det2.get();
            submit_idx++;
            cv::Mat frame_copy = frame;
            auto fut = std::async(std::launch::async, [&, worker, frame_copy, roi]() {
                return detect_with_roi(worker, frame_copy, roi);
            });
            if (pend.active) {
                auto prev_dets = pend.fut.get();
                process_done(pend.frame, prev_dets, pend.roi, pend.rlabel);
                if (max_frames > 0 && frame_idx >= max_frames) { pend.active = false; break; }
            }
            pend.fut = std::move(fut);
            pend.frame = std::move(frame);
            pend.roi = roi;
            pend.rlabel = rlabel;
            pend.active = true;
        } else {
            auto dets = detect_with_roi(det1.get(), frame, roi);
            process_done(frame, dets, roi, rlabel);
            if (max_frames > 0 && frame_idx >= max_frames) break;
        }
    }

    if (pend.active) {
        auto prev_dets = pend.fut.get();
        process_done(pend.frame, prev_dets, pend.roi, pend.rlabel);
    }

    float tot_s = std::max(0.001f, std::chrono::duration<float>(std::chrono::steady_clock::now() - t_start).count());
    std::printf("[TAMAM-CPP] Islenen toplam kare: %d | Ortalama Hiz: %.1f FPS\n", frame_idx, frame_idx / tot_s);

    // Clean teardown order: HUD -> Camera -> MAVLink -> Logs -> NPU sessions
    if (hud) hud->stop();
    if (cam) cam->stop();
    mav.close_sock();
    if (log_fp) std::fclose(log_fp);
    if (log_sock >= 0) ::close(log_sock);
    det2.reset();
    det1.reset();
    return 0;
}
