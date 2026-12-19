#pragma once
/*
 * Sifir-Bagimlilikli MAVLink v2 UDP Koprusu (T3 Gemstone O1 Dahili ArduCopter)
 * - Dinlenen port: udpin:127.0.0.1:14551 (SERIAL2)
 * - Okunan mesajlar: HEARTBEAT (#0), ATTITUDE (#30), GLOBAL_POSITION_INT (#33)
 * - Gonderilen mesajlar: COMMAND_LONG (#76), SET_POSITION_TARGET_LOCAL_NED (#84)
 * - Gercek Ucus Guvenlik Kilidi: Yalnizca ARMED && GUIDED (custom_mode == 4) iken komut yollar!
 */

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

struct AttitudeState {
    float roll_rad = 0.0f;
    float pitch_rad = 0.0f;
    float yaw_rad = 0.0f;
    float rel_alt_m = 0.0f;
    uint32_t custom_mode = 0;
    bool armed = false;
    bool connected = false;
    uint8_t sys_id = 1;
    uint8_t comp_id = 1;
    uint16_t motor_pwm[4] = {0, 0, 0, 0};

    float roll_deg() const { return roll_rad * 57.2957795f; }
    float pitch_deg() const { return pitch_rad * 57.2957795f; }
    const char* mode_name() const {
        switch (custom_mode) {
            case 0: return "STABILIZE";
            case 2: return "ALT_HOLD";
            case 3: return "AUTO";
            case 4: return "GUIDED";
            case 5: return "LOITER";
            case 6: return "RTL";
            case 9: return "LAND";
            case 16: return "POSHOLD";
            case 17: return "BRAKE";
            case 20: return "GUIDED_NOGPS";
            default: return "OTHER";
        }
    }
};

class MavlinkBridgeCpp {
public:
    static constexpr uint16_t VELOCITY_YAWRATE_TYPEMASK = 0b010111000111; // 1479
    static constexpr uint8_t MAV_FRAME_BODY_OFFSET_NED = 9;

    MavlinkBridgeCpp(int listen_port = 14551, bool live = true, float min_alt = 3.0f,
                     float max_alt = 15.0f, float recover_alt = 10.0f, bool land_on_exit = true,
                     bool nogps_mode = false)
        : listen_port_(listen_port), live_(live), min_alt_(min_alt),
          max_alt_(max_alt), recover_alt_(recover_alt), land_on_exit_(land_on_exit),
          nogps_mode_(nogps_mode) {
        boot_tp_ = std::chrono::steady_clock::now();
    }

    ~MavlinkBridgeCpp() { close_sock(); }

    bool connect(float timeout_s = 10.0f) {
        if (!live_) return true;
        sock_ = socket(AF_INET, SOCK_DGRAM, 0);
        if (sock_ < 0) return false;

        int reuse = 1;
        setsockopt(sock_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = inet_addr("127.0.0.1");
        addr.sin_port = htons(static_cast<uint16_t>(listen_port_));
        if (bind(sock_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            close_sock();
            return false;
        }
        fcntl(sock_, F_SETFL, O_NONBLOCK);

        std::printf("[MAVLINK-CPP] Baglaniliyor: udpin:127.0.0.1:%d ...\n", listen_port_);
        std::fflush(stdout);

        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(int(timeout_s * 1000));
        while (std::chrono::steady_clock::now() < deadline) {
            poll();
            if (state_.connected) {
                std::printf("[MAVLINK-CPP] Dahili Otopilot Heartbeat Alindi! (SysID=%u, CompID=%u, Mode=%s, Armed=%s)\n",
                            state_.sys_id, state_.comp_id, state_.mode_name(), state_.armed ? "True" : "False");
                std::fflush(stdout);
                request_message_interval(30, 30); // ATTITUDE @ 30 Hz
                request_message_interval(33, 15); // GLOBAL_POSITION_INT @ 15 Hz
                request_message_interval(36, 20); // SERVO_OUTPUT_RAW (Motor PWM M1..M4) @ 20 Hz
                return true;
            }
            usleep(10000);
        }
        return false;
    }

    void poll() {
        if (!live_ || sock_ < 0) return;
        uint8_t buf[512];
        sockaddr_in from{};
        socklen_t from_len = sizeof(from);
        while (true) {
            ssize_t n = recvfrom(sock_, buf, sizeof(buf), 0, reinterpret_cast<sockaddr*>(&from), &from_len);
            if (n <= 0) break;
            if (!has_peer_) {
                peer_addr_ = from;
                has_peer_ = true;
            }
            parse_bytes(buf, static_cast<size_t>(n));
        }
    }

    bool set_mode(uint32_t custom_mode, const char* label) {
        if (!live_ || sock_ < 0 || !has_peer_) return false;
        // COMMAND_LONG (#76): MAV_CMD_DO_SET_MODE (176), param1=1 (CUSTOM_MODE_ENABLED), param2=custom_mode
        uint8_t p[33]{};
        float p1 = 1.0f;
        float p2 = static_cast<float>(custom_mode);
        uint16_t cmd = 176;
        std::memcpy(p + 0, &p1, 4);
        std::memcpy(p + 4, &p2, 4);
        std::memcpy(p + 28, &cmd, 2);
        p[30] = state_.sys_id;
        p[31] = state_.comp_id;
        p[32] = 0;
        for (int i = 0; i < 3; ++i) {
            send_mavlink2(76, 152, p, 33);
            usleep(40000);
        }
        std::printf("[MAVLINK-CPP] Mod komutu gonderildi -> %s (custom_mode=%u)\n", label, custom_mode);
        std::fflush(stdout);
        return true;
    }

    bool arm_vehicle(bool arm = true) {
        if (!live_ || sock_ < 0 || !has_peer_) return false;
        // COMMAND_LONG (#76): MAV_CMD_COMPONENT_ARM_DISARM (400), param1=1 (ARM) / 0 (DISARM)
        uint8_t p[33]{};
        float p1 = arm ? 1.0f : 0.0f;
        float p2 = 0.0f; // Zorla arm (21196) KAPALI -> otopilot PreArm guvenligi korunur!
        uint16_t cmd = 400;
        std::memcpy(p + 0, &p1, 4);
        std::memcpy(p + 4, &p2, 4);
        std::memcpy(p + 28, &cmd, 2);
        p[30] = state_.sys_id;
        p[31] = state_.comp_id;
        p[32] = 0;
        send_mavlink2(76, 152, p, 33);
        std::printf("[MAVLINK-CPP] %s komutu gonderildi (PreArm guvenligi aktif)\n", arm ? "ARM" : "DISARM");
        std::fflush(stdout);
        return true;
    }

    bool takeoff(float alt_m = 5.0f) {
        if (!live_ || sock_ < 0 || !has_peer_) return false;
        // COMMAND_LONG (#76): MAV_CMD_NAV_TAKEOFF (22), param7=alt_m
        uint8_t p[33]{};
        std::memcpy(p + 24, &alt_m, 4);
        uint16_t cmd = 22;
        std::memcpy(p + 28, &cmd, 2);
        p[30] = state_.sys_id;
        p[31] = state_.comp_id;
        p[32] = 0;
        send_mavlink2(76, 152, p, 33);
        std::printf("[MAVLINK-CPP] TAKEOFF komutu gonderildi (hedef=%.1fm -> havada GUIDED aktif)\n", alt_m);
        std::fflush(stdout);
        return true;
    }

    uint32_t target_guided_mode() const { return nogps_mode_ ? 20u : 4u; }

    void auto_guided_and_arm(bool do_takeoff = false, float takeoff_alt_m = 5.0f) {
        if (!live_ || !state_.connected) return;
        const uint32_t gmode = target_guided_mode();
        const char* glabel = nogps_mode_ ? "GUIDED_NOGPS" : "GUIDED";
        if (state_.custom_mode != gmode) {
            set_mode(gmode, glabel);
            auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count() < 2.0f) {
                poll();
                if (state_.custom_mode == gmode) break;
                usleep(20000);
            }
        }
        if (state_.custom_mode == gmode) {
            ever_guided_ = true;
            if (!state_.armed) {
                arm_vehicle(true);
                auto t0 = std::chrono::steady_clock::now();
                while (std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count() < 2.0f) {
                    poll();
                    if (state_.armed) break;
                    usleep(20000);
                }
                if (!state_.armed) {
                    std::printf("[UYARI] ARM reddedildi (PreArm kontrolu). Mission Planner'da PreArm mesajina bakin.\n");
                    std::fflush(stdout);
                }
            }
            if (state_.armed && do_takeoff && !nogps_mode_) {
                usleep(300000);
                takeoff(takeoff_alt_m);
                std::printf("[MAVLINK-CPP] Kalkis (TAKEOFF) tamamlanmasi bekleniyor (hiz komutlari 3 sn bekletiliyor)...\n");
                std::fflush(stdout);
                auto t0 = std::chrono::steady_clock::now();
                while (std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count() < 3.0f) {
                    poll();
                    if (state_.rel_alt_m >= 2.5f) break;
                    usleep(20000);
                }
                std::printf("[MAVLINK-CPP] Kalkis fazindan cikildi (Alt=%.2fm, MOT=[%u,%u,%u,%u]) -> MPC takip AKTIF!\n",
                            state_.rel_alt_m, state_.motor_pwm[0], state_.motor_pwm[1],
                            state_.motor_pwm[2], state_.motor_pwm[3]);
                std::fflush(stdout);
            } else if (state_.armed && nogps_mode_) {
                std::printf("[MAVLINK-CPP] GUIDED_NOGPS (GPS'siz Kapali Alan Testi) AKTIF -> Motorlar MPC'ye aninda tepki verecek!\n");
                std::fflush(stdout);
            }
        }
    }

    const AttitudeState& state() const { return state_; }
    bool pilot_override() const { return pilot_override_; }
    bool alt_recovering() const { return alt_recovering_; }
    uint64_t packets_sent() const { return packets_sent_; }
    uint64_t packets_blocked() const { return packets_blocked_; }

    bool can_transmit() const {
        return live_ && sock_ >= 0 && has_peer_ && state_.connected && state_.armed &&
               (state_.custom_mode == target_guided_mode()) && !pilot_override_;
    }

    bool send_body_velocity(float vx, float vy, float vz, float yaw_rate_rad_s, bool force = false) {
        auto now = std::chrono::steady_clock::now();
        float dt_send = std::chrono::duration<float>(now - last_send_tp_).count();
        if (!force && dt_send < (1.0f / 25.0f)) return false;
        last_send_tp_ = now;

        if (!live_) {
            packets_sent_++;
            return true;
        }
        if (!force && !can_transmit()) {
            packets_blocked_++;
            return false;
        }

        uint32_t t_ms = static_cast<uint32_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(now - boot_tp_).count());

        // GPS'siz kapali alan modu (GUIDED_NOGPS -> SET_ATTITUDE_TARGET #82, CRC_EXTRA=49)
        if (nogps_mode_) {
            float pitch = std::clamp(-vx * 0.06f, -0.26f, 0.26f); // ileri (+vx) -> burun asagi (-pitch)
            float roll  = std::clamp( vy * 0.08f, -0.26f, 0.26f); // saga  (+vy) -> saga yat (+roll)
            float yaw   = state_.yaw_rad;
            float thrust = force ? 0.0f : std::clamp(0.45f - vz * 0.12f, 0.20f, 0.72f);

            float cr = std::cos(roll * 0.5f),  sr = std::sin(roll * 0.5f);
            float cp = std::cos(pitch * 0.5f), sp = std::sin(pitch * 0.5f);
            float cy = std::cos(yaw * 0.5f),   sy = std::sin(yaw * 0.5f);
            float q[4] = {
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy
            };

            uint8_t p[39]{};
            std::memcpy(p + 0, &t_ms, 4);
            std::memcpy(p + 4, q, 16);
            // body_roll_rate (20..23), body_pitch_rate (24..27) = 0 (ignored by mask)
            std::memcpy(p + 28, &yaw_rate_rad_s, 4);
            std::memcpy(p + 32, &thrust, 4);
            p[36] = state_.sys_id;
            p[37] = state_.comp_id;
            p[38] = 0b00000011; // Ignore roll_rate & pitch_rate; use q (attitude) + yaw_rate + thrust
            send_mavlink2(82, 49, p, 39);
            packets_sent_++;
            return true;
        }

        // Irtifa tavan / taban guvenligi:
        // >15m olursa LAND YAPMADAN yumusakca 10m'ye inip goreve devam eder!
        float safe_vx = vx;
        float safe_vy = vy;
        float safe_vz = vz;
        if (state_.rel_alt_m > max_alt_) {
            alt_recovering_ = true;
        } else if (alt_recovering_ && state_.rel_alt_m <= recover_alt_ + 0.3f) {
            alt_recovering_ = false;
        }
        if (alt_recovering_) {
            safe_vz = 1.0f; // NED +1.0 m/s = yumusak asagi inis (10m'ye kadar)
            safe_vx *= 0.5f;
            safe_vy *= 0.5f;
        } else if (state_.rel_alt_m < min_alt_ && safe_vz > 0.0f) {
            safe_vz = 0.0f; // 3m altina inis engelli
        }

        // MAVLink SET_POSITION_TARGET_LOCAL_NED (#84, payload 53 byte, wire-order sorted!)
        uint8_t p[53]{};
        auto put_u32 = [&](int off, uint32_t v) { std::memcpy(p + off, &v, 4); };
        auto put_f32 = [&](int off, float v) { std::memcpy(p + off, &v, 4); };
        auto put_u16 = [&](int off, uint16_t v) { std::memcpy(p + off, &v, 2); };

        put_u32(0, t_ms);
        // x, y, z = 0 (bytes 4..15)
        put_f32(16, safe_vx);
        put_f32(20, safe_vy);
        put_f32(24, safe_vz);
        // afx, afy, afz, yaw = 0 (bytes 28..43)
        put_f32(44, yaw_rate_rad_s);
        put_u16(48, VELOCITY_YAWRATE_TYPEMASK);
        p[50] = state_.sys_id;
        p[51] = state_.comp_id;
        p[52] = MAV_FRAME_BODY_OFFSET_NED;

        send_mavlink2(84, 143, p, 53);
        packets_sent_++;
        return true;
    }

    void close_sock() {
        if (sock_ >= 0) {
            // Sadece kontrol bizdeyken (ARMED + GUIDED, kumanda devralmadiysa) frenle ve LAND yap!
            if (can_transmit()) {
                send_body_velocity(0, 0, 0, 0, true);
                if (land_on_exit_) {
                    std::printf("[MAVLINK-CPP] Kod kapatiliyor -> Dron LAND moduna aliniyor!\n");
                    std::fflush(stdout);
                    set_mode(9, "LAND");
                }
            }
            ::close(sock_);
            sock_ = -1;
        }
    }

private:
    static uint16_t crc_accumulate(uint8_t b, uint16_t crc) {
        uint8_t tmp = b ^ static_cast<uint8_t>(crc & 0xFF);
        tmp ^= static_cast<uint8_t>(tmp << 4);
        return static_cast<uint16_t>((crc >> 8) ^ (static_cast<uint16_t>(tmp) << 8) ^
                                     (static_cast<uint16_t>(tmp) << 3) ^ (tmp >> 4));
    }

    void send_mavlink2(uint32_t msg_id, uint8_t crc_extra, const uint8_t* payload, uint8_t len) {
        if (sock_ < 0 || !has_peer_) return;
        // MAVLink v2 zero-trimming of trailing zero bytes (min 1 byte)
        while (len > 1 && payload[len - 1] == 0) len--;
        uint8_t pkt[280];
        pkt[0] = 0xFD;
        pkt[1] = len;
        pkt[2] = 0; // incompat_flags
        pkt[3] = 0; // compat_flags
        pkt[4] = seq_++;
        pkt[5] = 255; // GCS/Companion SysID
        pkt[6] = 191; // MAV_COMP_ID_ONBOARD_COMPUTER
        pkt[7] = static_cast<uint8_t>(msg_id & 0xFF);
        pkt[8] = static_cast<uint8_t>((msg_id >> 8) & 0xFF);
        pkt[9] = static_cast<uint8_t>((msg_id >> 16) & 0xFF);
        std::memcpy(pkt + 10, payload, len);

        uint16_t crc = 0xFFFF;
        for (int i = 1; i < 10 + len; ++i) crc = crc_accumulate(pkt[i], crc);
        crc = crc_accumulate(crc_extra, crc);
        pkt[10 + len] = static_cast<uint8_t>(crc & 0xFF);
        pkt[11 + len] = static_cast<uint8_t>((crc >> 8) & 0xFF);

        sendto(sock_, pkt, 12 + len, 0, reinterpret_cast<sockaddr*>(&peer_addr_), sizeof(peer_addr_));
    }

    void request_message_interval(uint32_t msg_id, int hz) {
        // COMMAND_LONG (#76, CRC_EXTRA=152, payload 33 bytes)
        uint8_t p[33]{};
        float p1 = static_cast<float>(msg_id);
        float p2 = 1000000.0f / static_cast<float>(std::max(1, hz));
        uint16_t cmd = 511; // MAV_CMD_SET_MESSAGE_INTERVAL
        std::memcpy(p + 0, &p1, 4);
        std::memcpy(p + 4, &p2, 4);
        std::memcpy(p + 28, &cmd, 2);
        p[30] = state_.sys_id;
        p[31] = state_.comp_id;
        p[32] = 0; // confirmation
        send_mavlink2(76, 152, p, 33);
    }

    void parse_bytes(const uint8_t* data, size_t n) {
        size_t i = 0;
        while (i < n) {
            if (data[i] == 0xFD && i + 12 <= n) {
                uint8_t plen = data[i + 1];
                size_t total = 12 + plen;
                if (i + total > n) break;
                uint8_t sys = data[i + 5];
                uint8_t comp = data[i + 6];
                uint32_t msgid = uint32_t(data[i + 7]) | (uint32_t(data[i + 8]) << 8) | (uint32_t(data[i + 9]) << 16);
                handle_msg(msgid, sys, comp, data + i + 10, plen);
                i += total;
            } else if (data[i] == 0xFE && i + 8 <= n) {
                uint8_t plen = data[i + 1];
                size_t total = 8 + plen;
                if (i + total > n) break;
                uint8_t sys = data[i + 3];
                uint8_t comp = data[i + 4];
                uint32_t msgid = data[i + 5];
                handle_msg(msgid, sys, comp, data + i + 6, plen);
                i += total;
            } else {
                ++i;
            }
        }
    }

    void handle_msg(uint32_t msgid, uint8_t sys, uint8_t comp, const uint8_t* raw, uint8_t plen) {
        uint8_t p[64]{};
        std::memcpy(p, raw, std::min<size_t>(plen, sizeof(p)));
        if (msgid == 0) { // HEARTBEAT
            uint8_t mtype = p[4];
            if (mtype == 6) return; // Ignore GCS heartbeat
            uint32_t cmode = 0;
            std::memcpy(&cmode, p + 0, 4);
            uint8_t bmode = p[6];
            state_.sys_id = sys ? sys : 1;
            state_.comp_id = comp ? comp : 1;
            state_.custom_mode = cmode;
            state_.armed = (bmode & 128) != 0;
            state_.connected = true;
            // Kumanda devralma algilamasi: GUIDED / GUIDED_NOGPS'dan baska moda gecilirse kontrol pilota birakilir!
            if (cmode == target_guided_mode()) {
                ever_guided_ = true;
                if (pilot_override_) {
                    pilot_override_ = false;
                    std::printf("[MAVLINK-CPP] Pilot tekrar %s moda aldi -> Otonom takip DEVAM!\n", state_.mode_name());
                    std::fflush(stdout);
                }
            } else if (ever_guided_ && !pilot_override_) {
                pilot_override_ = true;
                std::printf("[MAVLINK-CPP] KUMANDA DEVRALDI (Mode=%s) -> Otonom komutlar DURDURULDU!\n", state_.mode_name());
                std::fflush(stdout);
            }
        } else if (msgid == 30) { // ATTITUDE
            std::memcpy(&state_.roll_rad, p + 4, 4);
            std::memcpy(&state_.pitch_rad, p + 8, 4);
            std::memcpy(&state_.yaw_rad, p + 12, 4);
        } else if (msgid == 33) { // GLOBAL_POSITION_INT
            int32_t rel_alt_mm = 0;
            std::memcpy(&rel_alt_mm, p + 16, 4);
            state_.rel_alt_m = static_cast<float>(rel_alt_mm) / 1000.0f;
        } else if (msgid == 36) { // SERVO_OUTPUT_RAW (wire-order: time_usec[0..3], servo1..8[4..19], port[20])
            std::memcpy(&state_.motor_pwm[0], p + 4, 2);
            std::memcpy(&state_.motor_pwm[1], p + 6, 2);
            std::memcpy(&state_.motor_pwm[2], p + 8, 2);
            std::memcpy(&state_.motor_pwm[3], p + 10, 2);
        }
    }

    int listen_port_;
    bool live_;
    float min_alt_;
    float max_alt_;
    float recover_alt_;
    bool land_on_exit_;
    bool nogps_mode_ = false;
    bool ever_guided_ = false;
    bool pilot_override_ = false;
    bool alt_recovering_ = false;
    int sock_ = -1;
    sockaddr_in peer_addr_{};
    bool has_peer_ = false;
    uint8_t seq_ = 0;
    AttitudeState state_{};
    std::chrono::steady_clock::time_point boot_tp_;
    std::chrono::steady_clock::time_point last_send_tp_{};
    uint64_t packets_sent_ = 0;
    uint64_t packets_blocked_ = 0;
};
