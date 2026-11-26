#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <poll.h>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>

#include "robot_sdk/sdk_client.hpp"

using Clock = std::chrono::steady_clock;

namespace {

volatile std::sig_atomic_t g_interrupted = 0;

void interrupt_handler(int) { g_interrupted = 1; }

struct Euler {
  double roll = 0.0;
  double pitch = 0.0;
  double yaw = 0.0;
};

Euler quat_xyzw_to_euler(double x, double y, double z, double w) {
  Euler e;
  double sinr_cosp = 2.0 * (w * x + y * z);
  double cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
  e.roll = std::atan2(sinr_cosp, cosr_cosp);
  double sinp = 2.0 * (w * y - z * x);
  e.pitch = std::abs(sinp) >= 1.0 ? std::copysign(M_PI / 2.0, sinp) : std::asin(sinp);
  double siny_cosp = 2.0 * (w * z + x * y);
  double cosy_cosp = 1.0 - 2.0 * (y * y + z * z);
  e.yaw = std::atan2(siny_cosp, cosy_cosp);
  return e;
}

bool normalize_velocity_for_move(double vx, double wz, int speed_level,
                                 float& forward_norm, float& yaw_norm) {
  // M1 SDK Move() takes normalized [-1, 1] scaled by speed_level.
  // Conservative physical ceilings per speed_level (verified against sdk_type_zh.md & m1_hl_test.cpp):
  //   level 1 (low):    max_v ~ 0.6 m/s, max_w ~ 0.8 rad/s
  //   level 2 (medium): max_v ~ 1.0 m/s, max_w ~ 1.0 rad/s
  //   level 3 (high):   max_v ~ 1.5 m/s, max_w ~ 1.2 rad/s
  double v_scale = 0.6;
  double w_scale = 0.8;
  if (speed_level == 2) {
    v_scale = 1.0;
    w_scale = 1.0;
  } else if (speed_level == 3) {
    v_scale = 1.5;
    w_scale = 1.2;
  } else if (speed_level != 1) {
    return false;
  }
  forward_norm = static_cast<float>(std::clamp(vx / v_scale, -1.0, 1.0));
  yaw_norm = static_cast<float>(std::clamp(wz / w_scale, -1.0, 1.0));
  return std::isfinite(forward_norm) && std::isfinite(yaw_norm);
}

class BridgeFeedback final : public robot_sdk::IDataCallback,
                             public robot_sdk::IControlCallback {
 public:
  std::mutex mutex;
  robot_sdk::RobotState state{};
  robot_sdk::ImuData imu{};
  robot_sdk::MotionData mc{};
  Clock::time_point state_rx{};
  Clock::time_point imu_rx{};
  Clock::time_point mc_rx{};
  int state_seq = 0;
  int imu_seq = 0;
  int mc_seq = 0;

  std::atomic<int> take_ack{-2};
  std::atomic<int> release_ack{-2};
  std::atomic<bool> owned{false};
  std::atomic<bool> allow_stair{true};

  void OnRobotStateData(const robot_sdk::RobotState& value) override {
    std::lock_guard<std::mutex> lock(mutex);
    state = value;
    state_rx = Clock::now();
    ++state_seq;
  }

  void OnImuData(const robot_sdk::ImuData& value) override {
    std::lock_guard<std::mutex> lock(mutex);
    imu = value;
    imu_rx = Clock::now();
    ++imu_seq;
  }

  void OnMcData(const robot_sdk::MotionData& value) override {
    std::lock_guard<std::mutex> lock(mutex);
    mc = value;
    mc_rx = Clock::now();
    ++mc_seq;
  }

  void OnTakeControlAck(const robot_sdk::TakeControlAck& ack) override {
    take_ack = static_cast<int>(ack.error_code);
    owned = (ack.error_code == 0);
  }

  void OnReleaseControlAck(const robot_sdk::ReleaseControlAck& ack) override {
    release_ack = static_cast<int>(ack.error_code);
    if (ack.error_code == 0) owned = false;
  }

  void OnControlLost(const robot_sdk::ControlLostInfo&) override {
    owned = false;
  }

  int ready_speed_level(bool* tilt_ok = nullptr) {
    std::lock_guard<std::mutex> lock(mutex);
    auto now = Clock::now();
    int level = static_cast<int>(state.speed_level);
    int machine = static_cast<int>(state.machine_status);
    int motion = static_cast<int>(state.motion_status);
    // Allow both WALK (2) and STAIR (9) when allow_stair is enabled.
    bool motion_ok = (motion == static_cast<int>(robot_sdk::MotionStatus::MOTION_STATUS_WALK)) ||
                     (allow_stair.load() &&
                      motion == static_cast<int>(robot_sdk::MotionStatus::MOTION_STATUS_STAIR));
    bool fresh = state_seq > 0 && (now - state_rx) <= std::chrono::milliseconds(2000);
    bool estop_clear = (static_cast<int>(state.hardware_emergency_status) == 1) &&
                       (static_cast<int>(state.software_emergency_status) == 1);
    bool head_fwd = (static_cast<int>(state.head_direction) == 1);

    bool attitude_safe = true;
    if (imu_seq > 0 && (now - imu_rx) <= std::chrono::milliseconds(500)) {
      Euler e = quat_xyzw_to_euler(imu.quat_x, imu.quat_y, imu.quat_z, imu.quat_w);
      // Hard safety envelope: >35 deg roll or >38 deg pitch triggers tilt cutoff.
      if (std::abs(e.roll) > 0.61 || std::abs(e.pitch) > 0.66) {
        attitude_safe = false;
      }
    }
    if (tilt_ok) *tilt_ok = attitude_safe;

    if (!fresh || machine != 2 || !motion_ok || !head_fwd || !estop_clear ||
        !attitude_safe || level < 1 || level > 3) {
      return 0;
    }
    return level;
  }

  void print_state(bool connected) {
    bool tilt_ok = true;
    int level = ready_speed_level(&tilt_ok);
    std::lock_guard<std::mutex> lock(mutex);
    auto now = Clock::now();
    double state_age = state_seq ? std::chrono::duration<double>(now - state_rx).count() : 9999.0;
    double imu_age = imu_seq ? std::chrono::duration<double>(now - imu_rx).count() : 9999.0;
    double mc_age = mc_seq ? std::chrono::duration<double>(now - mc_rx).count() : 9999.0;

    Euler e{};
    if (imu_seq > 0) {
      e = quat_xyzw_to_euler(imu.quat_x, imu.quat_y, imu.quat_z, imu.quat_w);
    }

    auto finite_or = [](double v) { return std::isfinite(v) ? v : 0.0; };
    std::cout << std::fixed << std::setprecision(5)
              << "{\"kind\":\"state\""
              << ",\"connected\":" << (connected ? "true" : "false")
              << ",\"ready\":" << (level != 0 ? "true" : "false")
              << ",\"tilt_ok\":" << (tilt_ok ? "true" : "false")
              << ",\"owned\":" << (owned.load() ? "true" : "false")
              << ",\"take_ack\":" << take_ack.load()
              << ",\"release_ack\":" << release_ack.load()
              << ",\"state_seq\":" << state_seq
              << ",\"imu_seq\":" << imu_seq
              << ",\"mc_seq\":" << mc_seq
              << ",\"state_age\":" << state_age
              << ",\"imu_age\":" << imu_age
              << ",\"mc_age\":" << mc_age
              << ",\"machine\":" << static_cast<int>(state.machine_status)
              << ",\"motion\":" << static_cast<int>(state.motion_status)
              << ",\"speed_level\":" << static_cast<int>(state.speed_level)
              << ",\"hw_estop\":" << static_cast<int>(state.hardware_emergency_status)
              << ",\"sw_estop\":" << static_cast<int>(state.software_emergency_status)
              << ",\"reported_vx\":" << finite_or(state.speed.line)
              << ",\"reported_wz\":" << finite_or(state.speed.angle)
              << ",\"imu_roll\":" << finite_or(e.roll)
              << ",\"imu_pitch\":" << finite_or(e.pitch)
              << ",\"imu_yaw\":" << finite_or(e.yaw)
              << ",\"imu_gx\":" << finite_or(imu.gyro_x)
              << ",\"imu_gy\":" << finite_or(imu.gyro_y)
              << ",\"imu_gz\":" << finite_or(imu.gyro_z)
              << ",\"imu_ax\":" << finite_or(imu.acc_x)
              << ",\"imu_ay\":" << finite_or(imu.acc_y)
              << ",\"imu_az\":" << finite_or(imu.acc_z)
              << ",\"mc_pos\":[" << finite_or(mc.position[0]) << ","
                                 << finite_or(mc.position[1]) << ","
                                 << finite_or(mc.position[2]) << "]"
              << ",\"mc_vel\":[" << finite_or(mc.v_world[0]) << ","
                                 << finite_or(mc.v_world[1]) << ","
                                 << finite_or(mc.v_world[2]) << "]"
              << ",\"mc_omega\":[" << finite_or(mc.omega_world[0]) << ","
                                   << finite_or(mc.omega_world[1]) << ","
                                   << finite_or(mc.omega_world[2]) << "]"
              << "}" << std::endl;
  }
};

}  // namespace

int main(int argc, char** argv) {
  std::string ip = "192.168.168.168";
  std::string port = "8082";
  double max_vx_fwd = 0.45;
  double max_vx_rev = 0.20;
  double max_wz = 0.60;
  int watchdog_ms = 450;
  int imu_hz = 50;
  bool use_move_velocity = true;
  bool self_test = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--ip" && i + 1 < argc) ip = argv[++i];
    else if (arg == "--port" && i + 1 < argc) port = argv[++i];
    else if (arg == "--max-vx" && i + 1 < argc) max_vx_fwd = std::stod(argv[++i]);
    else if (arg == "--max-rev" && i + 1 < argc) max_vx_rev = std::stod(argv[++i]);
    else if (arg == "--max-wz" && i + 1 < argc) max_wz = std::stod(argv[++i]);
    else if (arg == "--watchdog-ms" && i + 1 < argc) watchdog_ms = std::stoi(argv[++i]);
    else if (arg == "--imu-hz" && i + 1 < argc) imu_hz = std::stoi(argv[++i]);
    else if (arg == "--normalized-move") use_move_velocity = false;
    else if (arg == "--self-test") self_test = true;
    else if (arg == "--help") {
      std::cout << "Usage: m1_dreamer_sdk_bridge [--ip 192.168.168.168] [--port 8082]\n"
                << "  [--max-vx 0.45] [--max-rev 0.20] [--max-wz 0.60] [--watchdog-ms 450]\n"
                << "  [--imu-hz 50] [--normalized-move] [--self-test]\n";
      return 0;
    }
  }

  if (self_test) {
    float f = 0.0f, w = 0.0f;
    bool ok = normalize_velocity_for_move(0.30, -0.40, 1, f, w);
    Euler e = quat_xyzw_to_euler(0.0, 0.0, 0.0, 1.0);
    std::cout << "{\"kind\":\"self_test\",\"ok\":" << (ok ? "true" : "false")
              << ",\"norm_f\":" << f << ",\"norm_w\":" << w
              << ",\"euler\":[" << e.roll << "," << e.pitch << "," << e.yaw << "]}" << std::endl;
    return ok ? 0 : 1;
  }

  std::signal(SIGINT, interrupt_handler);
  std::signal(SIGTERM, interrupt_handler);
  std::signal(SIGPIPE, SIG_IGN);

  robot_sdk::ConnectionConfig config;
  config.connect_timeout_ms = 5000;
  config.auto_reconnect = false;
  robot_sdk::SDKClient client([](const std::error_code&) {}, config,
                              robot_sdk::TransportProtocol::Udp);
  auto feedback = std::make_shared<BridgeFeedback>();
  client.SetDataCallback(feedback);
  client.SetControlCallback(feedback);

  auto err = client.Connect(ip, port, true);
  if (err || !client.IsConnected()) {
    std::cerr << "M1 SDK connect failed (" << ip << ":" << port << "): "
              << err.message() << std::endl;
    return 1;
  }

  // Enable high-rate IMU + MC odometry callbacks for onboard stair safety & stagnation detection.
  client.SetImuConfig(std::clamp(imu_hz, 0, 100), 500);
  client.SetMcConfig(true, 500);

  std::string input;
  auto last_status = Clock::time_point{};
  auto last_move_cmd = Clock::now();
  bool move_active = false;
  bool quitting = false;

  while (!g_interrupted && !quitting) {
    auto now = Clock::now();
    if (now - last_status >= std::chrono::milliseconds(50)) {
      feedback->print_state(client.IsConnected());
      last_status = now;
    }

    // Deadman watchdog: send zero velocity if controller stalls > watchdog_ms.
    if (move_active && feedback->owned.load() &&
        (now - last_move_cmd) > std::chrono::milliseconds(watchdog_ms)) {
      client.Move(0.0f, 0.0f, 0.0f, 100);
      move_active = false;
      std::cout << "{\"kind\":\"watchdog_zero\",\"elapsed_ms\":"
                << std::chrono::duration_cast<std::chrono::milliseconds>(now - last_move_cmd).count()
                << "}" << std::endl;
    }

    pollfd pfd{STDIN_FILENO, POLLIN, 0};
    int pr = poll(&pfd, 1, 20);
    if (pr < 0) break;
    if (pr == 0) continue;

    if (pfd.revents & POLLIN) {
      char buf[1024];
      ssize_t n = read(STDIN_FILENO, buf, sizeof(buf));
      if (n <= 0) break;
      input.append(buf, static_cast<std::size_t>(n));
      if (input.size() > 8192) break;

      std::size_t nl = 0;
      while ((nl = input.find('\n')) != std::string::npos) {
        std::string line = input.substr(0, nl);
        input.erase(0, nl + 1);
        std::istringstream iss(line);
        unsigned long token = 0;
        std::string op;
        bool sent = false;
        if (!(iss >> token >> op)) continue;

        if (op == "claim") {
          if (feedback->ready_speed_level() != 0 && !feedback->owned.load()) {
            feedback->take_ack = -1;
            feedback->release_ack = -2;
            sent = !client.TakeControl(200);
          }
        } else if (op == "stair") {
          if (feedback->owned.load()) {
            client.Move(0.0f, 0.0f, 0.0f, 100);
            move_active = false;
            sent = !client.Stair(1000);
          }
        } else if (op == "walk") {
          if (feedback->owned.load()) {
            client.Move(0.0f, 0.0f, 0.0f, 100);
            move_active = false;
            sent = !client.Walk(1000);
          }
        } else if (op == "move" || op == "move_vel") {
          double vx = 0.0, wz = 0.0;
          int level = feedback->ready_speed_level();
          if ((iss >> vx >> wz) && std::isfinite(vx) && std::isfinite(wz) &&
              level != 0 && feedback->owned.load()) {
            // Hard physical safety clamps; vy is strictly 0.0!
            vx = std::clamp(vx, -max_vx_rev, max_vx_fwd);
            wz = std::clamp(wz, -max_wz, max_wz);
            if (use_move_velocity && op == "move_vel") {
              sent = !client.MoveVelocity(static_cast<float>(vx), 0.0f,
                                          static_cast<float>(wz), 100);
            } else {
              float f_norm = 0.0f, w_norm = 0.0f;
              if (normalize_velocity_for_move(vx, wz, level, f_norm, w_norm)) {
                sent = !client.Move(0.0f, f_norm, w_norm, 100);
              }
            }
            if (sent) {
              last_move_cmd = Clock::now();
              move_active = (std::abs(vx) > 1e-4 || std::abs(wz) > 1e-4);
            }
          }
        } else if (op == "zero") {
          if (feedback->owned.load()) {
            sent = !client.Move(0.0f, 0.0f, 0.0f, 100);
            move_active = false;
          }
        } else if (op == "release") {
          if (feedback->owned.load()) {
            client.Move(0.0f, 0.0f, 0.0f, 100);
            move_active = false;
          }
          feedback->release_ack = -1;
          sent = !client.ReleaseControl(200);
          feedback->owned = false;
        } else if (op == "quit") {
          quitting = true;
          sent = true;
        }

        std::cout << "{\"kind\":\"send_result\",\"token\":" << token
                  << ",\"op\":\"" << op << "\",\"sent\":"
                  << (sent ? "true" : "false") << "}" << std::endl;
        if (quitting) break;
      }
    }
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) break;
  }

  if (feedback->owned.load()) {
    for (int i = 0; i < 3; ++i) {
      client.Move(0.0f, 0.0f, 0.0f, 100);
      std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
    client.ReleaseControl(200);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
  }
  client.Disconnect(true);
  return 0;
}
