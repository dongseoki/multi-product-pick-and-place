// MuJoCo 시뮬레이터 프로세스 내부에서 동작하는 ros2_control 플러그인.
// 바깥 ROS 2 토픽에는 이전 회차의 잔류 데이터가 남아 있을 수 있으므로,
// 물리 엔진 내부 상태를 직접 읽어 다음 세 가지를 보장한다.
//   1. 리셋 직후의 위치·자세·속도·대기 명령이 회차 키프레임과 일치하는지 검증 (/simulation/check_standby)
//   2. 리셋 후 첫 물리 스텝에서 이전 회차의 낡은 제어 명령이 로봇을 움직이지 않도록 차단 (pre_step)
//   3. 가상 카메라가 동일 물리 스텝의 장면 상태를 렌더링할 수 있도록 스냅샷 제공 (/simulation/capture_scene)
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <mutex>
#include <vector>

#include <mujoco_ros2_control_plugins/mujoco_ros2_control_plugins_base.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <multi_ppp_interfaces/srv/capture_scene.hpp>
#include <multi_ppp_interfaces/srv/check_standby.hpp>

namespace multi_ppp
{
using Capture = multi_ppp_interfaces::srv::CaptureScene;
using Check = multi_ppp_interfaces::srv::CheckStandby;
using Plugin = mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase;

class StandbyMonitor : public Plugin
{
public:
  // 플러그인 초기화 시 모델 구조와 standby 키프레임의 정합성을 먼저 검증하고,
  // 검증/스냅샷용 ROS 2 서비스를 등록한다. 전제가 하나라도 깨지면 로드를 실패시킨다.
  bool init(rclcpp::Node::SharedPtr node, const mjModel * model, mjData *) override
  {
    model_ = model;

    // 1. 시뮬레이션 모델의 기본 전제 확인:
    //    7축 구동기(팔 6 + 그리퍼 1), mocap 바디 1개(인덱스 0 = packing_box),
    //    자유 관절을 가진 bottle_target, 그리고 standby 키프레임이 모두 존재해야 한다.
    int bottle = mj_name2id(model, mjOBJ_BODY, "bottle_target");
    int box = mj_name2id(model, mjOBJ_BODY, "packing_box");
    int standby = mj_name2id(model, mjOBJ_KEY, "standby");
    if (model->nu != 7 || model->nmocap != 1 || bottle < 0 || box < 0 || standby < 0 ||
      model->body_mocapid[box] != 0 || model->body_jntadr[bottle] < 0)
    {
      return false;
    }
    // bottle_target 관절의 qpos 시작 인덱스를 기억해 두어 check()에서 xy 좌표를 바로 추출한다.
    pickup_ = model->jnt_qposadr[model->body_jntadr[bottle]];

    // standby 키프레임에서 그리퍼 대기 목표값이 설계값(0.15)인지 확인한다.
    const int gripper = mj_name2id(model, mjOBJ_ACTUATOR, "gripper_controller");
    if (gripper < 0 || std::abs(model->key_ctrl[standby * model->nu + gripper] - 0.15) > 1e-9) {
      return false;
    }

    // 2. standby 키프레임의 7축 제어 목표를 기준 대기 명령(hold_)으로 저장한다.
    //    각 값이 관절 가동 범위 안에 있고, standby의 관절 위치(key_qpos)와 일치해야 한다.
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

    // 3. 물리 스텝(pre_step) 중 동적 메모리 할당을 피하기 위해 상태 버퍼를 한 번만 확보한다.
    //    frame_은 시뮬레이션 측 가상 카메라 어댑터(StandbyObserver)만 읽는다.
    qpos_.resize(model->nq);
    frame_.qpos.resize(model->nq);
    frame_.qvel.resize(model->nv);

    // 4. 가상 카메라용 장면 스냅샷 서비스와 리셋 준비 상태 검증 서비스를 연다.
    camera_ = node->create_service<Capture>(
      "/simulation/capture_scene",
      [this](const Capture::Request::SharedPtr, Capture::Response::SharedPtr result) {
        std::lock_guard<std::mutex> lock(mutex_);
        *result = frame_;
      });
    service_ = node->create_service<Check>(
      "/simulation/check_standby",
      [this](const Check::Request::SharedPtr request, Check::Response::SharedPtr result) {
        check(request->keyframe, *result);
      });
    return true;
  }

  // ResetWorld로 키프레임이 복원된 직후(물리 재개 전) 호출된다.
  // 리셋 세대를 올리고, 그 순간의 실제 물리 상태를 고정 복사해 이후 check()의 판정 근거로 삼는다.
  void on_reset(mjData * data) override
  {
    std::lock_guard<std::mutex> lock(mutex_);
    // 리셋 횟수(세대)를 1 올려 이전 회차와 구분하고, 이전 회차의 카메라 스냅샷·시작 시각을 무효화한다.
    ++generation_;
    frame_.generation = 0;
    start_s_ = 0;

    // 리셋 직후의 관절·병(qpos) 및 상자(mocap) 상태를 복사한다.
    std::copy_n(data->qpos, model_->nq, qpos_.begin());
    std::copy_n(data->mocap_pos, 3, box_.begin());
    std::copy_n(data->mocap_quat, 4, rotation_.begin());

    // 모든 자유도의 속도가 사실상 0인지(정지 상태) 확인한다.
    stationary_ = std::all_of(data->qvel, data->qvel + model_->nv,
      [](double v) {return std::abs(v) <= 1e-9;});

    // 리셋 시점의 제어 명령(ctrl)과 실제 관절 위치가 대기 자세(hold_)에 맞는지 기록한다.
    hold_valid_ = matches(hold_, data->ctrl);
    for (int i = 0; i < model_->nu; ++i) {
      const int joint = model_->actuator_trnid[2 * i];
      const double position = data->qpos[model_->jnt_qposadr[joint]];
      hold_valid_ = hold_valid_ && std::abs(position - hold_[i]) <= 1e-3;
    }

    // 다음 pre_step()에서 리셋 후 첫 물리 스텝의 제어 명령을 검사하도록 표시한다.
    first_step_ = Pending;
  }

  // 매 물리 스텝 직전에 물리 스레드에서 호출된다.
  // 가상 카메라용 스냅샷을 갱신하고, 리셋 직후 첫 스텝에 한해 낡은 제어 명령 유입을 차단한다.
  void pre_step(mjData * data) override
  {
    // 1. 카메라 서비스 응답을 기다리느라 물리 스레드가 멈추지 않도록 try_to_lock을 사용한다.
    //    잠금을 얻었을 때만 같은 스텝의 세대·시각·관절·상자 상태를 한 번에 갱신한다.
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    if (lock.owns_lock()) {
      frame_.generation = generation_;
      frame_.time_s = data->time;
      std::copy_n(data->qpos, model_->nq, frame_.qpos.begin());
      std::copy_n(data->qvel, model_->nv, frame_.qvel.begin());
      std::copy_n(data->mocap_pos, 3, frame_.box_position.begin());
      std::copy_n(data->mocap_quat, 4, frame_.box_rotation.begin());
    }

    // 첫 스텝 검증이 이미 끝났거나 아직 리셋 전이면 여기서 종료한다.
    if (first_step_ != Pending) {return;}

    // 2. SimulationEnvironment가 인식 시작 전 정확히 1스텝을 진행하므로,
    //    이 첫 스텝이 끝나는 시각을 이번 회차의 공식 시작 시각(start_s_)으로 기록한다.
    start_s_ = data->time + model_->opt.timestep;

    // 3. 이전 회차 제어기가 남긴 낡은 명령이 첫 스텝을 구동하지 못하도록 감시한다.
    //    대기 명령(hold_)과 다르면 강제로 덮어써 로봇 튐을 막고 Stale로 표시해 준비 실패 처리한다.
    if (!matches(hold_, data->ctrl)) {
      std::copy(hold_.begin(), hold_.end(), data->ctrl);
      first_step_ = Stale;
    } else {
      first_step_ = Valid;
    }
  }

  void cleanup() override
  {
    camera_.reset();
    service_.reset();
  }

private:
  // 두 배열의 모든 원소가 수치 허용 오차(1e-9) 이내로 일치하는지 비교한다.
  template<typename Values>
  static bool matches(const Values & actual, const mjtNum * expected)
  {
    return std::equal(actual.begin(), actual.end(), expected,
      [](double a, double b) {return std::abs(a - b) <= 1e-9;});
  }

  // /simulation/check_standby 요청에 대해 리셋 직후 상태가 요청 키프레임과 일치하는지 판정한다.
  void check(const std::string & name, Check::Response & result)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    result.generation = generation_;
    result.mujoco_version = mj_versionString();

    // keyframe을 비워서 호출하면 현재 리셋 세대 번호와 MuJoCo 버전만 조회한다.
    // (ResetWorld 호출 전후로 generation이 정확히 1 증가했는지 확인하는 용도)
    if (name.empty()) {return;}

    const int key = mj_name2id(model_, mjOBJ_KEY, name.c_str());
    std::copy_n(qpos_.begin() + pickup_, 2, result.pickup_xy.begin());
    std::copy_n(box_.begin(), 2, result.box_xy.begin());
    result.command = hold_;
    result.first_step_checked = first_step_ == Valid;
    result.start_s = start_s_.load();

    // 리셋 존재 여부 → 정지·대기 명령·첫 스텝 유효성 → 관절·병·상자 목표 자세 순으로 검증한다.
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
  int pickup_{};                 // bottle_target 관절의 qpos 시작 인덱스 (xy 추출용)
  std::array<double, 7> hold_{}; // standby 키프레임에서 읽어 둔 7축 대기 유지 명령

  // 리셋 직후 첫 물리 스텝의 제어 명령 검증 상태
  // Idle(리셋 전) -> Pending(리셋 직후 검사 대기) -> Valid(정상) 또는 Stale(낡은 명령 감지·차단)
  enum FirstStep {Idle, Pending, Valid, Stale};
  std::atomic<FirstStep> first_step_{Idle};

  // 물리 스레드(on_reset, pre_step)와 ROS 서비스 스레드 간 공유 상태 (atomic 변수 외에는 mutex_로 보호)
  std::mutex mutex_;
  uint64_t generation_{};          // 누적 리셋 횟수 (회차·스냅샷 세대 구분용)
  bool stationary_{}, hold_valid_{};
  std::vector<double> qpos_;       // on_reset 시점의 전체 관절/자유물체 위치 스냅샷
  std::array<double, 3> box_{};    // on_reset 시점의 packing_box 위치 (x, y, z)
  std::array<double, 4> rotation_{}; // on_reset 시점의 packing_box 회전 (쿼터니언)
  std::atomic<double> start_s_{0}; // 첫 물리 스텝 종료 시각 (pre_step에서 잠금 없이 갱신)
  Capture::Response frame_;        // 가상 카메라에 전달할 최신 물리 스텝 스냅샷

  rclcpp::Service<Capture>::SharedPtr camera_;
  rclcpp::Service<Check>::SharedPtr service_;
};
}  // namespace multi_ppp

PLUGINLIB_EXPORT_CLASS(multi_ppp::StandbyMonitor, mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase)
