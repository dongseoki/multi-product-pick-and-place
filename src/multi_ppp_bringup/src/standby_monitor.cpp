// Read the live reset state before physics resumes. Topic samples may still be from the last trial.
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
  bool init(rclcpp::Node::SharedPtr node, const mjModel * model, mjData *) override
  {
    model_ = model;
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
    qpos_.resize(model->nq);
    // Preallocate once. Only the virtual camera adapter reads this simulation state.
    frame_.qpos.resize(model->nq);
    frame_.qvel.resize(model->nv);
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

  void on_reset(mjData * data) override
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ++generation_;
    frame_.generation = 0;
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

  void pre_step(mjData * data) override
  {
    // Never block the physics thread waiting for the camera service.
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    if (lock.owns_lock()) {
      frame_.generation = generation_;
      frame_.time_s = data->time;
      std::copy_n(data->qpos, model_->nq, frame_.qpos.begin());
      std::copy_n(data->qvel, model_->nv, frame_.qvel.begin());
      std::copy_n(data->mocap_pos, 3, frame_.box_position.begin());
      std::copy_n(data->mocap_quat, 4, frame_.box_rotation.begin());
    }
    if (first_step_ != Pending) {return;}
    // The environment advances exactly one step before it starts recognition.
    start_s_ = data->time + model_->opt.timestep;
    // A stale controller write must not drive the first step after a reset.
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
  template<typename Values>
  static bool matches(const Values & actual, const mjtNum * expected)
  {
    return std::equal(actual.begin(), actual.end(), expected,
      [](double a, double b) {return std::abs(a - b) <= 1e-9;});
  }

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

  const mjModel * model_{};
  int pickup_{};
  std::array<double, 7> hold_{};
  enum FirstStep {Idle, Pending, Valid, Stale};
  std::atomic<FirstStep> first_step_{Idle};
  std::mutex mutex_;
  uint64_t generation_{};
  bool stationary_{}, hold_valid_{};
  std::vector<double> qpos_;
  std::array<double, 3> box_{};
  std::array<double, 4> rotation_{};
  std::atomic<double> start_s_{0};
  Capture::Response frame_;
  rclcpp::Service<Capture>::SharedPtr camera_;
  rclcpp::Service<Check>::SharedPtr service_;
};
}  // namespace multi_ppp

PLUGINLIB_EXPORT_CLASS(multi_ppp::StandbyMonitor, mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase)
