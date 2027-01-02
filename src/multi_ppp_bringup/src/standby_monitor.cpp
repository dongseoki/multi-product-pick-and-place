// MuJoCo 시뮬레이터 프로세스 내부에서 동작하는 ros2_control 플러그인.
// 바깥 ROS 2 토픽에는 이전 회차의 잔류 데이터가 남아 있을 수 있으므로,
// 물리 엔진 내부 상태를 직접 읽어 다음 네 가지를 보장한다.
//   1. 리셋 직후의 위치·자세·속도·대기 명령이 회차 키프레임과 일치하는지 검증 (/simulation/check_standby)
//   2. 리셋 후 첫 물리 스텝에서 이전 회차의 낡은 제어 명령이 로봇을 움직이지 않도록 차단 (pre_step)
//   3. 가상 카메라·채점용 물리 스텝 스냅샷과 D06 접촉 분류 제공 (/simulation/capture_scene)
//   4. 제어 노드에 정답 좌표 없이 금지 접촉 알림만 발행 (/simulation/prohibited_contact)
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include <mujoco_ros2_control_plugins/mujoco_ros2_control_plugins_base.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <multi_ppp_interfaces/msg/prohibited_contact.hpp>
#include <multi_ppp_interfaces/srv/capture_scene.hpp>
#include <multi_ppp_interfaces/srv/check_standby.hpp>

namespace multi_ppp
{
using Capture = multi_ppp_interfaces::srv::CaptureScene;
using Check = multi_ppp_interfaces::srv::CheckStandby;
using ContactAlert = multi_ppp_interfaces::msg::ProhibitedContact;
using Plugin = mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase;

// v0 모델에서 로봇 충돌 geom의 contype 값과 금지 접촉 알림 발행 주기(50 Hz)다.
constexpr int kRobotContype = 1;
constexpr auto kContactPublishPeriod = std::chrono::milliseconds(20);

/**
 * D06 접촉 분류를 위해 장면 로드 시 한 번만 부여하는 geom 역할이다.
 */
enum class GeomRole : uint8_t
{
  Other = 0,
  Robot,
  TargetBody,
  TargetOther,
  PlacedBottle,
  BoxWall,
};

/**
 * 최초 금지 접촉의 사유를 물리 스레드에서 문자열 할당 없이 보존하기 위한 열거형이다.
 */
enum class ProhibitedReason : uint8_t
{
  None = 0,
  Print,
  Neighbor,
};

/**
 * 물리 스레드에서 ROS 스레드로 전달하는 세대별 금지 접촉·벽 접촉 요약이다.
 */
struct ContactSnapshot
{
  uint64_t generation{0};
  bool prohibited_contact{false};
  bool print_contact{false};
  bool neighboring_bottle_contact{false};
  bool box_wall_contact{false};
  uint64_t first_generation{0};
  double first_time_s{0.0};
  ProhibitedReason first_reason{ProhibitedReason::None};
  int first_geom_1{-1};
  int first_geom_2{-1};
};

/**
 * 회차를 시작하기 전에 시뮬레이터가 올바른 대기 상태인지 확인하고 D06 접촉을 감시하는 플러그인.
 */
class StandbyMonitor : public Plugin
{
public:
  /**
   * 장면이 예상한 구조인지 확인하고 geom 분류표와 서비스·금지 접촉 알림을 연다.
   *
   * @param node 서비스와 토픽을 열 때 사용할 ROS 2 노드.
   *   예: 시뮬레이터가 넘겨주는 노드.
   * @param model 로봇과 물체의 구조가 담긴 MuJoCo 모델.
   *   예: `v0.xml`을 읽은 모델이며, 움직이는 축의 명령이 7개다.
   * @return 준비를 마쳤으면 `true`, 장면이 예상과 다르면 `false`.
   *   예: `standby` 키프레임이 없으면 `false`다.
   */
  bool init(rclcpp::Node::SharedPtr node, const mjModel * model, mjData *) override
  {
    model_ = model;

    // 1. 시뮬레이션 모델의 기본 전제 확인:
    //    7축 구동기, mocap 바디 1개(packing_box), 자유 관절 bottle_target, standby 키프레임.
    int bottle = mj_name2id(model, mjOBJ_BODY, "bottle_target");
    int box = mj_name2id(model, mjOBJ_BODY, "packing_box");
    int standby = mj_name2id(model, mjOBJ_KEY, "standby");
    if (model->nu != 7 || model->nmocap != 1 || bottle < 0 || box < 0 || standby < 0 ||
      model->body_mocapid[box] != 0 || model->body_jntadr[bottle] < 0)
    {
      return false;
    }
    pickup_ = model->jnt_qposadr[model->body_jntadr[bottle]];

    const int gripper = mj_name2id(model, mjOBJ_ACTUATOR, "gripper_controller");
    if (gripper < 0 || std::abs(model->key_ctrl[standby * model->nu + gripper] - 0.15) > 1e-9) {
      return false;
    }

    // 2. standby 키프레임의 7축 제어 목표를 기준 대기 명령(hold_)으로 저장한다.
    for (int i = 0; i < model->nu; ++i) {
      int joint = model->actuator_trnid[2 * i];
      hold_[i] = model->key_ctrl[standby * model->nu + i];
      if (joint < 0 || !std::isfinite(hold_[i]) ||
        hold_[i] < model->jnt_range[2 * joint] || hold_[i] > model->jnt_range[2 * joint + 1] ||
        std::abs(model->key_qpos[standby * model->nq + model->jnt_qposadr[joint]] -
        hold_[i]) > 1e-9)
      {
        return false;
      }
    }

    // 3. 물리 스텝 중 문자열 비교나 동적 할당이 없도록 geom 분류표와 상태 버퍼를 한 번만 만든다.
    build_geom_roles(model);
    qpos_.resize(model->nq);
    frame_.qpos.resize(model->nq);
    frame_.qvel.resize(model->nv);

    // 4. 장면 스냅샷 서비스, 리셋 검증 서비스와 50 Hz 금지 접촉 알림 발행기를 연다.
    camera_ = node->create_service<Capture>(
      "/simulation/capture_scene",
      [this](const Capture::Request::SharedPtr, Capture::Response::SharedPtr result) {
        fill_capture_response(*result);
      });
    service_ = node->create_service<Check>(
      "/simulation/check_standby",
      [this](const Check::Request::SharedPtr request, Check::Response::SharedPtr result) {
        check(request->keyframe, *result);
      });
    contact_pub_ = node->create_publisher<ContactAlert>("/simulation/prohibited_contact", 10);
    contact_timer_ = node->create_wall_timer(
      kContactPublishPeriod, [this]() {publish_contact_alert();});
    return true;
  }

  /**
   * 시뮬레이터가 초기화된 직후의 상태를 복사하고 세대와 접촉 기록을 초기화한다.
   *
   * @param data 지금의 관절 각도·속도·물체 위치가 담긴 MuJoCo 상태.
   *   예: `episode_1` 키프레임을 막 불러온 상태.
   */
  void on_reset(mjData * data) override
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ++generation_;
    frame_.generation = 0;
    contact_steps_ = 0;
    robot_contact_steps_ = 0;
    live_contact_ = ContactSnapshot{};
    live_contact_.generation = generation_;
    published_contact_ = live_contact_;
    start_s_ = 0;

    std::copy_n(data->qpos, model_->nq, qpos_.begin());
    std::copy_n(data->mocap_pos, 3, box_.begin());
    std::copy_n(data->mocap_quat, 4, rotation_.begin());

    stationary_ = std::all_of(data->qvel, data->qvel + model_->nv,
      [](double v) {return std::abs(v) <= 1e-9;});

    hold_valid_ = matches(hold_, data->ctrl);
    for (int i = 0; i < model_->nu; ++i) {
      const int joint = model_->actuator_trnid[2 * i];
      const double position = data->qpos[model_->jnt_qposadr[joint]];
      hold_valid_ = hold_valid_ && std::abs(position - hold_[i]) <= 1e-3;
    }

    first_step_ = Pending;
  }

  /**
   * 물리 계산을 한 스텝 진행하기 직전에 접촉을 분류하고 장면을 복사하며 첫 스텝 명령을 확인한다.
   *
   * @param data 지금의 물리 상태와 제어 명령이 담긴 MuJoCo 상태.
   *   예: `data->ctrl`에는 7축의 목표 각도(rad)가 들어 있다.
   */
  void pre_step(mjData * data) override
  {
    // 1. 매 물리 스텝의 접촉을 누적하고 D06 기준의 금지 접촉·벽 접촉을 분류한다.
    if (data->ncon > 0) {
      ++contact_steps_;
      if (has_robot_contact(data)) {++robot_contact_steps_;}
      classify_contacts(data);
    }

    // 2. 물리 스레드가 멈추지 않도록 try_to_lock으로 스냅샷과 접촉 요약을 함께 갱신한다.
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    if (lock.owns_lock()) {
      frame_.generation = generation_;
      frame_.time_s = data->time;
      frame_.contact_steps = contact_steps_;
      frame_.robot_contact_steps = robot_contact_steps_;
      std::copy_n(data->qpos, model_->nq, frame_.qpos.begin());
      std::copy_n(data->qvel, model_->nv, frame_.qvel.begin());
      std::copy_n(data->mocap_pos, 3, frame_.box_position.begin());
      std::copy_n(data->mocap_quat, 4, frame_.box_rotation.begin());
      published_contact_ = live_contact_;
    }

    if (first_step_ != Pending) {return;}

    // 3. 리셋 뒤 첫 물리 스텝 종료 시각을 기록하고 낡은 제어 명령이 남아 있으면 차단한다.
    start_s_ = data->time + model_->opt.timestep;
    if (!matches(hold_, data->ctrl)) {
      std::copy(hold_.begin(), hold_.end(), data->ctrl);
      first_step_ = Stale;
    } else {
      first_step_ = Valid;
    }
  }

  /**
   * 시뮬레이터가 끝날 때 서비스·발행기·타이머를 닫는다.
   */
  void cleanup() override
  {
    contact_timer_.reset();
    contact_pub_.reset();
    camera_.reset();
    service_.reset();
  }

private:
  /**
   * 장면의 모든 geom에 대해 D06 접촉 분류 역할과 이름을 미리 캐싱한다.
   *
   * @param model 초기화된 MuJoCo 모델. 예: `v0.xml`을 읽은 모델.
   */
  void build_geom_roles(const mjModel * model)
  {
    geom_roles_.assign(model->ngeom, GeomRole::Other);
    geom_names_.resize(model->ngeom);
    for (int g = 0; g < model->ngeom; ++g) {
      const char * raw_gname = mj_id2name(model, mjOBJ_GEOM, g);
      geom_names_[g] = raw_gname ? std::string(raw_gname) : ("geom_" + std::to_string(g));
      if (model->geom_contype[g] == kRobotContype) {
        geom_roles_[g] = GeomRole::Robot;
        continue;
      }
      const std::string_view gname = geom_names_[g];
      const int body_id = model->geom_bodyid[g];
      const char * raw_bname = mj_id2name(model, mjOBJ_BODY, body_id);
      const std::string_view bname = raw_bname ? std::string_view(raw_bname) : std::string_view{};

      if (gname == "bottle_body") {
        geom_roles_[g] = GeomRole::TargetBody;
      } else if (bname == "bottle_target") {
        geom_roles_[g] = GeomRole::TargetOther;
      } else if (bname.rfind("bottle_placed_", 0) == 0) {
        geom_roles_[g] = GeomRole::PlacedBottle;
      } else if (gname.rfind("box_wall_", 0) == 0) {
        geom_roles_[g] = GeomRole::BoxWall;
      }
    }
  }

  /**
   * 접촉 사유 열거형을 D06 진단 문자열로 바꾼다.
   *
   * @param reason 최초 금지 접촉 사유 열거형. 예: `ProhibitedReason::Print`.
   * @return `"PRINT"`, `"NEIGHBOR"` 또는 빈 문자열. 예: `Print`이면 `"PRINT"`다.
   */
  static const char * reason_text(const ProhibitedReason reason)
  {
    if (reason == ProhibitedReason::Print) {return "PRINT";}
    if (reason == ProhibitedReason::Neighbor) {return "NEIGHBOR";}
    return "";
  }

  /**
   * geom 번호에 해당하는 캐싱된 이름을 반환한다.
   *
   * @param geom_id MuJoCo geom 인덱스. 예: `bottle_body`의 인덱스.
   * @return geom 이름 문자열. 범위를 벗어나면 빈 문자열이다.
   */
  std::string geom_name(const int geom_id) const
  {
    if (geom_id < 0 || static_cast<size_t>(geom_id) >= geom_names_.size()) {return "";}
    return geom_names_[geom_id];
  }

  /**
   * 로봇 또는 대상 병 역할인지 확인한다.
   *
   * @param role 분류된 geom 역할. 예: `GeomRole::Robot`.
   * @return 로봇 또는 대상 병이면 `true`, 아니면 `false`.
   */
  static bool is_robot_or_target(const GeomRole role)
  {
    return role == GeomRole::Robot || role == GeomRole::TargetBody ||
      role == GeomRole::TargetOther;
  }

  /**
   * 최초 금지 접촉의 세대·시각·사유·접촉쌍을 한 번만 기록하고 이후 덮어쓰지 않는다.
   *
   * @param time_s 접촉이 발생한 시뮬레이션 시각(초). 예: `1.250`.
   * @param reason 금지 접촉 사유. 예: `ProhibitedReason::Print`.
   * @param g1 첫 번째 geom 인덱스. 예: 로봇 손가락 geom ID.
   * @param g2 두 번째 geom 인덱스. 예: `bottle_body` geom ID.
   */
  void record_first_prohibited(
    const double time_s, const ProhibitedReason reason, const int g1, const int g2)
  {
    live_contact_.prohibited_contact = true;
    if (live_contact_.first_reason != ProhibitedReason::None) {return;}
    live_contact_.first_generation = generation_;
    live_contact_.first_time_s = time_s;
    live_contact_.first_reason = reason;
    live_contact_.first_geom_1 = g1;
    live_contact_.first_geom_2 = g2;
  }

  /**
   * 실제 접촉(dist <= 0)만 골라 대상 병 몸통, 기존 병, 박스 벽 접촉을 구분한다.
   *
   * @param data 직전 물리 스텝의 상태. 예: 접촉 목록 `data->contact`가 담긴 상태.
   */
  void classify_contacts(const mjData * data)
  {
    for (int i = 0; i < data->ncon; ++i) {
      // D06 기준에 따라 양의 간격을 가진 후보 접촉은 실제 접촉으로 집계하지 않는다.
      if (data->contact[i].dist > 0.0) {continue;}
      const int g1 = data->contact[i].geom[0];
      const int g2 = data->contact[i].geom[1];
      if (g1 < 0 || g2 < 0 || g1 >= model_->ngeom || g2 >= model_->ngeom) {continue;}
      const GeomRole r1 = geom_roles_[g1];
      const GeomRole r2 = geom_roles_[g2];

      if ((r1 == GeomRole::Robot && r2 == GeomRole::TargetBody) ||
        (r2 == GeomRole::Robot && r1 == GeomRole::TargetBody))
      {
        live_contact_.print_contact = true;
        record_first_prohibited(data->time, ProhibitedReason::Print, g1, g2);
      }
      if ((is_robot_or_target(r1) && r2 == GeomRole::PlacedBottle) ||
        (is_robot_or_target(r2) && r1 == GeomRole::PlacedBottle))
      {
        live_contact_.neighboring_bottle_contact = true;
        record_first_prohibited(data->time, ProhibitedReason::Neighbor, g1, g2);
      }
      if ((is_robot_or_target(r1) && r2 == GeomRole::BoxWall) ||
        (is_robot_or_target(r2) && r1 == GeomRole::BoxWall))
      {
        live_contact_.box_wall_contact = true;
      }
    }
  }

  /**
   * 물리 스텝에서 발견한 접촉 중 로봇이 닿은 것이 있는지 검사한다.
   *
   * @param data 직전 물리 스텝의 상태. 예: 병과 받침 사이 접촉이 담긴 상태.
   * @return 로봇이 닿았으면 `true`다. 예: 병이 받침에만 닿으면 `false`다.
   */
  bool has_robot_contact(const mjData * data) const
  {
    for (int i = 0; i < data->ncon; ++i) {
      for (int geom : data->contact[i].geom) {
        if (geom >= 0 && model_->geom_contype[geom] == kRobotContype) {return true;}
      }
    }
    return false;
  }

  /**
   * `/simulation/capture_scene` 응답에 최신 스냅샷과 접촉 분류 요약을 채운다.
   *
   * @param result 응답을 채울 서비스 결과 객체. 예: `CaptureScene::Response`.
   */
  void fill_capture_response(Capture::Response & result)
  {
    ContactSnapshot contact;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      result = frame_;
      contact = published_contact_;
    }
    result.prohibited_contact = contact.prohibited_contact;
    result.print_contact = contact.print_contact;
    result.neighboring_bottle_contact = contact.neighboring_bottle_contact;
    result.box_wall_contact = contact.box_wall_contact;
    result.first_prohibited_generation = contact.first_generation;
    result.first_prohibited_time_s = contact.first_time_s;
    result.first_prohibited_reason = reason_text(contact.first_reason);
    result.first_prohibited_geom_1 = geom_name(contact.first_geom_1);
    result.first_prohibited_geom_2 = geom_name(contact.first_geom_2);
  }

  /**
   * 제어 노드에 정답 좌표 없이 현재 세대의 금지 접촉 여부만 50 Hz로 발행한다.
   */
  void publish_contact_alert()
  {
    ContactSnapshot contact;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      contact = published_contact_;
    }
    if (contact.generation == 0) {return;}
    ContactAlert msg;
    msg.generation = contact.generation;
    msg.prohibited_contact = contact.prohibited_contact;
    msg.first_time_s = contact.first_time_s;
    msg.reason = reason_text(contact.first_reason);
    msg.geom_1 = geom_name(contact.first_geom_1);
    msg.geom_2 = geom_name(contact.first_geom_2);
    contact_pub_->publish(msg);
  }

  /**
   * 두 숫자 목록이 같은지 비교한다. 각 값의 차이가 1e-9 이하이면 같다고 본다.
   *
   * @param actual 확인할 값들. 예: 상자 위치 `{0.0646, 0.2178, -0.012}`(m).
   * @param expected 비교할 값들이 시작되는 주소. 예: 키프레임에 저장된 상자 위치.
   * @return 모든 값이 같으면 `true`, 하나라도 다르면 `false`.
   */
  template<typename Values>
  static bool matches(const Values & actual, const mjtNum * expected)
  {
    return std::equal(actual.begin(), actual.end(), expected,
      [](double a, double b) {return std::abs(a - b) <= 1e-9;});
  }

  /**
   * 초기화된 장면이 요청한 키프레임과 같은지 판정해 응답에 적는다.
   *
   * @param name 비교할 키프레임 이름. 예: `"episode_1"`.
   * @param result 판정 결과를 적을 응답. 예: 모두 맞으면 `ready`가 `true`다.
   */
  void check(const std::string & name, Check::Response & result)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    result.generation = generation_;
    result.mujoco_version = mj_versionString();

    if (name.empty()) {return;}

    const int key = mj_name2id(model_, mjOBJ_KEY, name.c_str());
    std::copy_n(qpos_.begin() + pickup_, 2, result.pickup_xy.begin());
    std::copy_n(box_.begin(), 2, result.box_xy.begin());
    result.command = hold_;
    result.first_step_checked = first_step_ == Valid;
    result.start_s = start_s_.load();

    if (!generation_ || key < 0) {
      result.reason = "missing reset or keyframe";
    } else if (!stationary_ || !hold_valid_ || first_step_ == Stale) {
      result.reason = "invalid velocity, joint position or standby command";
    } else if (!matches(qpos_, model_->key_qpos + key * model_->nq) ||
      !matches(box_, model_->key_mpos + key * 3) ||
      !matches(rotation_, model_->key_mquat + key * 4))
    {
      result.reason = "wrong joint, bottle or box pose";
    } else {
      result.ready = true;
    }
  }

  // init()에서 고정되는 불변 설정값
  const mjModel * model_{};
  int pickup_{};
  std::array<double, 7> hold_{};
  std::vector<GeomRole> geom_roles_;
  std::vector<std::string> geom_names_;

  enum FirstStep {Idle, Pending, Valid, Stale};
  std::atomic<FirstStep> first_step_{Idle};
  // 물리 스레드에서만 누적한다.
  uint64_t contact_steps_{};
  uint64_t robot_contact_steps_{};
  ContactSnapshot live_contact_{};

  // 물리 스레드와 ROS 스레드 간 공유 상태
  std::mutex mutex_;
  uint64_t generation_{};
  bool stationary_{false};
  bool hold_valid_{false};
  std::vector<double> qpos_;
  std::array<double, 3> box_{};
  std::array<double, 4> rotation_{};
  std::atomic<double> start_s_{0};
  Capture::Response frame_;
  ContactSnapshot published_contact_{};

  rclcpp::Service<Capture>::SharedPtr camera_;
  rclcpp::Service<Check>::SharedPtr service_;
  rclcpp::Publisher<ContactAlert>::SharedPtr contact_pub_;
  rclcpp::TimerBase::SharedPtr contact_timer_;
};
}  // namespace multi_ppp

PLUGINLIB_EXPORT_CLASS(multi_ppp::StandbyMonitor, mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase)
