#pragma once
/*
 * Native C++17:
 * 1) Siki-Kutulu Kalman Filtresi + ByteTrack 2-Asamali Takipci (TargetTrackerCpp)
 * 2) 4-Eksenli Kaydirmali Ufuklu MPC (N=10) + IMU Sanal Gimbal + Cikis-Yonlu Arama (MPCPursuitCpp)
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

struct Detection {
    float x1, y1, x2, y2;
    float conf;
    int cls_id;

    float cx() const { return 0.5f * (x1 + x2); }
    float cy() const { return 0.5f * (y1 + y2); }
    float w() const { return std::max(1.0f, x2 - x1); }
    float h() const { return std::max(1.0f, y2 - y1); }
};

struct TrackState {
    int track_id = -1;
    float cx = 0, cy = 0, width = 0, height = 0;
    float vx_px_s = 0, vy_px_s = 0;
    float conf = 0;
    int hits = 0;
    int missed_frames = 0;
    bool is_coasting = false;
    float distance_m = 0;

    float x1() const { return cx - 0.5f * width; }
    float y1() const { return cy - 0.5f * height; }
    float x2() const { return cx + 0.5f * width; }
    float y2() const { return cy + 0.5f * height; }
};

struct PursuitCommand {
    std::string mode = "SEARCHING";
    float err_x_norm = 0.0f;
    float err_y_norm = 0.0f;
    float err_dist_m = 0.0f;
    float vx_forward_mps = 0.0f;
    float vy_right_mps = 0.0f;
    float vz_down_mps = 0.0f;
    float yaw_rate_rad_s = 0.0f;
    float imu_roll_deg = 0.0f;
    float imu_pitch_deg = 0.0f;
    std::string status_text = "ILK TESPIT BEKLENIYOR";

    float yaw_rate_deg_s() const { return yaw_rate_rad_s * 57.2957795f; }
    float climb_rate_up_mps() const { return -vz_down_mps; }
};

// ---------------- Tight-Box Alpha-Beta-Gamma / Damped Kalman Tracker ----------------
class TargetTrackerCpp {
public:
    TargetTrackerCpp(float wingspan_m = 0.50f, float hfov_deg = 72.0f,
                     float high_conf = 0.70f, float low_conf = 0.56f,
                     int min_hits = 2, int max_coast = 12)
        : wingspan_m_(wingspan_m), hfov_deg_(hfov_deg),
          high_conf_(high_conf), low_conf_(low_conf),
          min_hits_(min_hits), max_coast_(max_coast) {}

    bool update(const std::vector<Detection>& dets, int frame_w, int frame_h, float dt,
                TrackState& locked_out, std::vector<TrackState>& all_out) {
        dt = std::clamp(dt, 0.001f, 0.25f);
        all_out.clear();

        // 1) Predict all active tracks (damped vw/vh so boxes NEVER bloat!)
        for (auto& tr : tracks_) {
            tr.cx += tr.vx * dt;
            tr.cy += tr.vy * dt;
            tr.w = std::max(4.0f, tr.w + tr.vw * dt * 0.25f);
            tr.h = std::max(4.0f, tr.h + tr.vh * dt * 0.25f);
            tr.vx *= 0.92f;
            tr.vy *= 0.92f;
            tr.vw *= 0.40f;
            tr.vh *= 0.40f;
            tr.missed++;
        }

        // Split detections into high & low confidence
        std::vector<int> hi_idx, lo_idx;
        for (int i = 0; i < static_cast<int>(dets.size()); ++i) {
            if (dets[i].conf >= high_conf_) hi_idx.push_back(i);
            else if (dets[i].conf >= low_conf_) lo_idx.push_back(i);
        }

        std::vector<bool> tr_matched(tracks_.size(), false);
        std::vector<bool> det_used(dets.size(), false);
        float diag = std::hypot(float(frame_w), float(frame_h));

        auto match_pass = [&](const std::vector<int>& cand_dets) {
            for (int di : cand_dets) {
                if (det_used[di]) continue;
                const auto& d = dets[di];
                int best_t = -1;
                float best_score = -1.0f;
                for (int ti = 0; ti < static_cast<int>(tracks_.size()); ++ti) {
                    if (tr_matched[ti]) continue;
                    float iou = calc_iou(tracks_[ti], d);
                    float dist_n = std::hypot(tracks_[ti].cx - d.cx(), tracks_[ti].cy - d.cy()) / std::max(1.0f, diag);
                    if (iou >= 0.10f || dist_n <= 0.35f) {
                        float sc = iou + (1.0f - dist_n);
                        if (tracks_[ti].id == locked_id_) sc += 0.35f;
                        if (sc > best_score) {
                            best_score = sc;
                            best_t = ti;
                        }
                    }
                }
                if (best_t >= 0) {
                    auto& tr = tracks_[best_t];
                    float alpha_p = 0.72f, alpha_s = 0.65f;
                    float nvx = std::clamp((d.cx() - tr.cx) / dt, -400.0f, 400.0f);
                    float nvy = std::clamp((d.cy() - tr.cy) / dt, -400.0f, 400.0f);
                    tr.vx = 0.75f * tr.vx + 0.25f * nvx;
                    tr.vy = 0.75f * tr.vy + 0.25f * nvy;
                    tr.vw = std::clamp((d.w() - tr.w) / dt, -120.0f, 120.0f);
                    tr.vh = std::clamp((d.h() - tr.h) / dt, -120.0f, 120.0f);
                    tr.cx = alpha_p * d.cx() + (1.0f - alpha_p) * tr.cx;
                    tr.cy = alpha_p * d.cy() + (1.0f - alpha_p) * tr.cy;
                    tr.w = alpha_s * d.w() + (1.0f - alpha_s) * tr.w;
                    tr.h = alpha_s * d.h() + (1.0f - alpha_s) * tr.h;
                    tr.conf = d.conf;
                    tr.hits++;
                    tr.missed = 0;
                    tr_matched[best_t] = true;
                    det_used[di] = true;
                }
            }
        };

        match_pass(hi_idx);
        match_pass(lo_idx);

        // Spawn new tracks for unmatched high-conf detections
        for (int di : hi_idx) {
            if (det_used[di]) continue;
            const auto& d = dets[di];
            InternalTrack nt;
            nt.id = next_id_++;
            nt.cx = d.cx(); nt.cy = d.cy();
            nt.w = d.w(); nt.h = d.h();
            nt.conf = d.conf;
            nt.hits = 1;
            nt.missed = 0;
            tracks_.push_back(nt);
        }

        // Prune dead tracks
        tracks_.erase(
            std::remove_if(tracks_.begin(), tracks_.end(),
                           [&](const InternalTrack& t) { return t.missed > max_coast_; }),
            tracks_.end());

        // Select locked target (Python TargetQuadcopterTracker ile birebir hizli kilit + aninda yeniden kilit)
        int lock_idx = -1;
        for (int i = 0; i < static_cast<int>(tracks_.size()); ++i) {
            if (tracks_[i].id == locked_id_) {
                lock_idx = i;
                break;
            }
        }
        if (lock_idx >= 0 && tracks_[lock_idx].missed >= 3) {
            for (int i = 0; i < static_cast<int>(tracks_.size()); ++i) {
                if (tracks_[i].missed == 0 && tracks_[i].conf >= low_conf_) {
                    lock_idx = -1; // Aktif yeni tespit var -> hayalet izi birak, hemen yeniden kilitle
                    break;
                }
            }
        }
        if (lock_idx < 0) {
            float cx_mid = frame_w * 0.5f, cy_mid = frame_h * 0.5f;
            float best_cost = 1e9f;
            for (int i = 0; i < static_cast<int>(tracks_.size()); ++i) {
                if (tracks_[i].hits >= min_hits_ && tracks_[i].missed == 0) {
                    float cost = std::hypot(tracks_[i].cx - cx_mid, tracks_[i].cy - cy_mid) / (0.3f + tracks_[i].conf);
                    if (cost < best_cost) { best_cost = cost; lock_idx = i; }
                }
            }
            // Hic hits>=min_hits yoksa ilk tespitte (hits>=1, missed==0) aninda kilitle!
            if (lock_idx < 0) {
                for (int i = 0; i < static_cast<int>(tracks_.size()); ++i) {
                    if (tracks_[i].missed == 0) {
                        float cost = std::hypot(tracks_[i].cx - cx_mid, tracks_[i].cy - cy_mid) / (0.3f + tracks_[i].conf);
                        if (cost < best_cost) { best_cost = cost; lock_idx = i; }
                    }
                }
            }
            locked_id_ = (lock_idx >= 0) ? tracks_[lock_idx].id : -1;
        }

        for (const auto& t : tracks_) {
            TrackState ts;
            ts.track_id = t.id;
            ts.cx = t.cx; ts.cy = t.cy;
            ts.width = t.w; ts.height = t.h;
            ts.vx_px_s = t.vx; ts.vy_px_s = t.vy;
            ts.conf = t.conf;
            ts.hits = t.hits;
            ts.missed_frames = t.missed;
            ts.is_coasting = (t.missed > 0);
            ts.distance_m = estimate_dist(t.w, frame_w);
            all_out.push_back(ts);
        }

        if (lock_idx >= 0) {
            locked_out = all_out[lock_idx];
            return true;
        }
        return false;
    }

private:
    struct InternalTrack {
        int id = -1;
        float cx = 0, cy = 0, w = 10, h = 10;
        float vx = 0, vy = 0, vw = 0, vh = 0;
        float conf = 0;
        int hits = 0;
        int missed = 0;
    };

    static float calc_iou(const InternalTrack& t, const Detection& d) {
        float ax1 = t.cx - 0.5f * t.w, ay1 = t.cy - 0.5f * t.h;
        float ax2 = t.cx + 0.5f * t.w, ay2 = t.cy + 0.5f * t.h;
        float ix1 = std::max(ax1, d.x1), iy1 = std::max(ay1, d.y1);
        float ix2 = std::min(ax2, d.x2), iy2 = std::min(ay2, d.y2);
        float inter = std::max(0.0f, ix2 - ix1) * std::max(0.0f, iy2 - iy1);
        if (inter <= 0.0f) return 0.0f;
        float ua = t.w * t.h + d.w() * d.h() - inter;
        return inter / std::max(1.0f, ua);
    }

    float estimate_dist(float bw_px, int frame_w) const {
        float f_px = (frame_w * 0.5f) / std::tan(hfov_deg_ * 0.5f * 0.0174532925f);
        float d = (wingspan_m_ * 1.15f * f_px) / std::max(4.0f, bw_px);
        return std::clamp(d, 0.4f, 120.0f);
    }

    float wingspan_m_, hfov_deg_, high_conf_, low_conf_;
    int min_hits_, max_coast_;
    std::vector<InternalTrack> tracks_;
    int next_id_ = 1;
    int locked_id_ = -1;
};

// ---------------- 4-Axis Receding-Horizon MPC (N=10, <0.01ms) ----------------
class ScalarHorizonMPC {
public:
    static constexpr int N = 10;

    ScalarHorizonMPC(double dt_mpc, double b_gain, double q_err, double r_u, double r_du,
                     double u_max, double du_max_rate, double vel_decay = 0.85)
        : dt_(dt_mpc), b_(b_gain), q_(q_err), r_(r_u), rd_(r_du),
          u_max_(u_max), du_max_rate_(du_max_rate), gamma_(vel_decay) {
        double S[N][N]{};
        double D[N][N]{};
        double g_pow = 1.0, ed_acc = 0.0;
        for (int k = 0; k < N; ++k) {
            P_e_[k] = 1.0;
            ed_acc += dt_ * g_pow;
            P_ed_[k] = ed_acc;
            g_pow *= gamma_;
            for (int j = 0; j <= k; ++j) S[k][j] = dt_ * b_;
            D[k][k] = 1.0;
            if (k > 0) D[k][k - 1] = -1.0;
        }
        // H = 2 * (q * S^T S + r * I + rd * D^T D)
        double H[N][N]{};
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                double sts = 0.0, dtd = 0.0;
                for (int k = 0; k < N; ++k) {
                    sts += S[k][i] * S[k][j];
                    dtd += D[k][i] * D[k][j];
                }
                H[i][j] = 2.0 * (q_ * sts + (i == j ? r_ : 0.0) + rd_ * dtd);
                S_t_[i][j] = S[j][i];
            }
        }
        invert_matrix(H, H_inv_);
    }

    double solve(double e0, double ed0, double step_dt) {
        double e_free[N], f[N];
        for (int k = 0; k < N; ++k) e_free[k] = P_e_[k] * e0 + P_ed_[k] * ed0;
        for (int i = 0; i < N; ++i) {
            double s = 0.0;
            for (int k = 0; k < N; ++k) s += S_t_[i][k] * e_free[k];
            f[i] = -2.0 * q_ * s;
        }
        f[0] -= 2.0 * rd_ * u_prev_;

        // Only u[0] is needed (receding horizon): dot(H_inv[0], -f)
        double u0_unc = 0.0;
        for (int j = 0; j < N; ++j) u0_unc -= H_inv_[0][j] * f[j];

        double du_lim = du_max_rate_ * std::clamp(step_dt, 0.001, 0.25);
        double lo = std::max(-u_max_, u_prev_ - du_lim);
        double hi = std::min(u_max_, u_prev_ + du_lim);
        u_prev_ = std::clamp(u0_unc, lo, hi);
        return u_prev_;
    }

    void set_prev(double v) { u_prev_ = std::clamp(v, -u_max_, u_max_); }

private:
    static void invert_matrix(const double A[N][N], double inv[N][N]) {
        double aug[N][2 * N]{};
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) aug[i][j] = A[i][j];
            aug[i][N + i] = 1.0;
        }
        for (int i = 0; i < N; ++i) {
            double piv = aug[i][i];
            for (int j = 0; j < 2 * N; ++j) aug[i][j] /= piv;
            for (int k = 0; k < N; ++k) {
                if (k == i) continue;
                double fac = aug[k][i];
                for (int j = 0; j < 2 * N; ++j) aug[k][j] -= fac * aug[i][j];
            }
        }
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) inv[i][j] = aug[i][N + j];
    }

    double dt_, b_, q_, r_, rd_, u_max_, du_max_rate_, gamma_;
    double P_e_[N]{}, P_ed_[N]{}, S_t_[N][N]{}, H_inv_[N][N]{};
    double u_prev_ = 0.0;
};

class MPCPursuitCpp {
public:
    MPCPursuitCpp(float hfov_deg = 72.0f, float target_size_ratio = 0.07f,
                  float max_fwd = 3.8f, float search_yaw_deg_s = 28.0f)
        : hfov_deg_(hfov_deg), target_size_ratio_(target_size_ratio),
          search_yaw_rad_s_(search_yaw_deg_s * 0.0174532925f),
          yaw_mpc_(0.10, 1.0 / std::max(0.25, std::tan(0.5 * hfov_deg * 0.0174532925)), 18.0, 0.8, 1.8, 65.0 * 0.0174532925, 180.0 * 0.0174532925, 0.85),
          vx_mpc_(0.10, 0.28, 12.0, 0.45, 1.2, max_fwd, 3.5, 0.80),
          vy_mpc_(0.10, 0.35, 6.0, 1.2, 1.5, 1.6, 3.5, 0.80),
          vz_mpc_(0.10, 0.40, 14.0, 0.8, 1.6, 1.6, 2.8, 0.82) {}

    PursuitCommand compute(const TrackState* target, int fw, int fh, float dt,
                           float imu_roll_rad, float imu_pitch_rad) {
        dt = std::clamp(dt, 0.001f, 0.25f);
        PursuitCommand cmd;
        cmd.imu_roll_deg = imu_roll_rad * 57.2957795f;
        cmd.imu_pitch_deg = imu_pitch_rad * 57.2957795f;

        if (!target) {
            search_elapsed_s_ += dt;
            float vx = float(vx_mpc_.solve(0.0, 0.0, dt)) * 0.5f;
            float vy = float(vy_mpc_.solve(0.0, 0.0, dt)) * 0.5f;
            float yaw_cmd = 0.0f, vz = 0.0f;

            if (!ever_detected_) {
                if (search_elapsed_s_ < 5.0f) {
                    cmd.status_text = "ILK TESPIT BEKLENIYOR (SABIT)";
                } else {
                    float ph = std::sin((search_elapsed_s_ - 5.0f) * 0.55f);
                    yaw_cmd = 0.45f * search_yaw_rad_s_ * (ph >= 0.0f ? 1.0f : -1.0f);
                    cmd.status_text = "SEKTOR TARAMASI";
                }
            } else {
                float dir_x = (last_exit_x_ >= 0.0f) ? 1.0f : -1.0f;
                yaw_cmd = dir_x * search_yaw_rad_s_;
                cmd.status_text = (dir_x > 0.0f) ? "CIKIS ARAMA: SAG" : "CIKIS ARAMA: SOL";
                if (search_elapsed_s_ < 3.5f && std::abs(last_exit_y_) > 0.18f) {
                    vz = (last_exit_y_ > 0.0f) ? 0.55f : -0.55f;
                    cmd.status_text += (vz > 0.0f) ? "+ASAGI" : "+YUKARI";
                }
            }
            yaw_mpc_.set_prev(yaw_cmd);
            vz_mpc_.set_prev(vz);
            cmd.mode = "SEARCHING";
            cmd.vx_forward_mps = vx;
            cmd.vy_right_mps = vy;
            cmd.vz_down_mps = vz;
            cmd.yaw_rate_rad_s = yaw_cmd;
            return cmd;
        }

        ever_detected_ = true;
        search_elapsed_s_ = 0.0f;

        // 3D NED Virtual Gimbal IMU Roll/Pitch compensation
        float half_w = std::max(1.0f, 0.5f * fw);
        float half_h = std::max(1.0f, 0.5f * fh);
        float du = target->cx - half_w;
        float dv = target->cy - half_h;
        float c_phi = std::cos(imu_roll_rad), s_phi = std::sin(imu_roll_rad);
        float du_u = du * c_phi - dv * s_phi;
        float dv_u = du * s_phi + dv * c_phi;
        float fx = half_w / std::max(0.1f, std::tan(0.5f * hfov_deg_ * 0.0174532925f));
        float dv_hor = dv_u - fx * std::tan(std::clamp(imu_pitch_rad, -0.75f, 0.75f));

        float ex = std::clamp(du_u / half_w, -1.5f, 1.5f);
        float ey = std::clamp(dv_hor / half_h, -1.5f, 1.5f);
        float vx_n = std::clamp(target->vx_px_s / half_w, -2.5f, 2.5f);
        float vy_n = std::clamp(target->vy_px_s / half_h, -2.5f, 2.5f);

        float pred_x = ex + 0.35f * vx_n;
        if (std::abs(pred_x) > 0.04f) last_exit_x_ = pred_x;
        last_exit_y_ = ey + 0.35f * vy_n;

        float sz_ratio = std::max(target->width / std::max(1.0f, float(fw)),
                                  target->height / std::max(1.0f, float(fh)));
        float diff_r = target_size_ratio_ - sz_ratio;
        float eff_sz = (std::abs(diff_r) <= 0.006f) ? 0.0f : (diff_r / std::max(0.03f, target_size_ratio_));

        float eff_ex = (std::abs(ex) < 0.035f) ? 0.0f : ex;
        float eff_ey = (std::abs(ey) < 0.035f) ? 0.0f : ey;

        float yaw_r = float(yaw_mpc_.solve(eff_ex, vx_n, dt));
        float vx_raw = float(vx_mpc_.solve(eff_sz, 0.0, dt));
        float vy_raw = float(vy_mpc_.solve(eff_ex, vx_n, dt));
        float vz_raw = float(vz_mpc_.solve(eff_ey, vy_n, dt));

        float align = std::cos(1.5707963f * std::min(1.0f, std::abs(ex)));
        float vx = (vx_raw > 0.0f) ? (vx_raw * align) : vx_raw;
        float vy = vy_raw, vz = vz_raw;

        if (target->is_coasting) {
            float dec = std::max(0.25f, std::pow(0.85f, float(target->missed_frames)));
            vx *= dec; vy *= dec; vz *= dec;
            cmd.mode = "COASTING";
        } else {
            cmd.mode = (std::abs(ex) < 0.035f && std::abs(ey) < 0.035f) ? "CENTER_LOCKED" : "TRACKING";
        }

        cmd.err_x_norm = ex;
        cmd.err_y_norm = ey;
        cmd.err_dist_m = diff_r * 100.0f;
        cmd.vx_forward_mps = vx;
        cmd.vy_right_mps = vy;
        cmd.vz_down_mps = vz;
        cmd.yaw_rate_rad_s = yaw_r;
        cmd.status_text = (std::abs(diff_r) <= 0.006f) ? "MPC MESAFE KORUNUYOR"
                          : ((diff_r > 0.0f) ? "MPC YAKLASIYOR" : "MPC GERI DENGELIYOR");
        return cmd;
    }

private:
    float hfov_deg_, target_size_ratio_, search_yaw_rad_s_;
    ScalarHorizonMPC yaw_mpc_, vx_mpc_, vy_mpc_, vz_mpc_;
    bool ever_detected_ = false;
    float last_exit_x_ = 0.0f, last_exit_y_ = 0.0f, search_elapsed_s_ = 0.0f;
};
