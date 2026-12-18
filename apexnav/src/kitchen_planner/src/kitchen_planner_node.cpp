// The original ApexNav maps, target-centric fusion and frontier/TSP planner are
// reused. The Habitat action FSM is replaced by our physical six-token executor.
#include <exploration_manager/exploration_manager.h>
#include <exploration_manager/exploration_data.h>
#include <plan_env/map_ros.h>
#include <kitchen_planner/GetPlan.h>
#include <kitchen_planner/path_commitment.h>
#include <tf/transform_datatypes.h>
#include <boost/make_shared.hpp>
#include <limits>

using namespace apexnav_planner;

class KitchenPlanner {
  ros::NodeHandle nh_{"~"};
  ros::ServiceServer service_;
  std::unique_ptr<ExplorationManager> manager_;
  double radius_ = 0., margin_ = 0.;
  uint64_t last_sequence_ = 0;
  std::vector<Eigen::Vector2d> committed_path_;
  bool committed_path_complete_ = false;
  bool committed_target_ = false;
  Eigen::Vector2d committed_target_center_ = Eigen::Vector2d::Zero();
  Eigen::Vector2d committed_frontier_ = Eigen::Vector2d::Zero();
  bool committed_active_frontier_ = false;
  uint64_t path_version_ = 0;
  double waypoint_tolerance_ = .045, target_shift_ = .20;
  double frontier_match_ = .20;

  bool observedFree(const Eigen::Vector2d& p) {
    auto map = manager_->sdf_map_;
    return map->isInMap(p) && map->getOccupancy(p) == SDFMap2D::FREE;
  }

  bool free(const Eigen::Vector2d& p) {
    return observedFree(p) && manager_->sdf_map_->getInflateOccupancy(p) == 0;
  }

  double clearance(const Eigen::Vector2d& p, double yaw, double sign) {
    for (double d = .02; d <= .60; d += .02)
      if (!free(p + sign * d * Eigen::Vector2d(cos(yaw), sin(yaw))) ||
          !observedFree(p + sign * (d + radius_ + margin_) * Eigen::Vector2d(cos(yaw), sin(yaw))))
        return std::max(0., d - .02);
    return .60;
  }

  std::vector<Eigen::Vector2d> safePrefix(const std::vector<Eigen::Vector2d>& path, bool& complete) {
    complete = true;
    std::vector<Eigen::Vector2d> prefix;
    for (size_t i = 0; i < path.size(); ++i) {
      if (i == 0) {
        if (!free(path[i])) { complete = false; return prefix; }
        prefix.push_back(path[i]); continue;
      }
      double length = (path[i] - path[i - 1]).norm();
      int count = std::max(1, static_cast<int>(std::ceil(length / .02)));
      Eigen::Vector2d previous = path[i - 1];
      for (int j = 1; j <= count; ++j) {
        Eigen::Vector2d point = path[i - 1] + (path[i] - path[i - 1]) * (double(j) / count);
        if (!free(point)) {
          complete = false;
          if ((previous - prefix.back()).norm() > 1e-6) prefix.push_back(previous);
          if (prefix.size() < 2 || (prefix.back() - prefix.front()).norm() < .05) prefix.clear();
          return prefix;
        }
        previous = point;
      }
      prefix.push_back(path[i]);
    }
    return prefix;
  }

  // Validate only the untraveled suffix; old cells behind the robot may have
  // changed after a pose update and must not invalidate a safe route ahead.
  std::vector<Eigen::Vector2d> remainingPath(const std::vector<Eigen::Vector2d>& path,
                                           const Eigen::Vector2d& xy) {
    if (path.size() < 2) return path;
    double best = std::numeric_limits<double>::infinity();
    size_t segment = 0;
    Eigen::Vector2d projection = path.front();
    for (size_t i = 0; i + 1 < path.size(); ++i) {
      Eigen::Vector2d delta = path[i + 1] - path[i];
      double weight = std::max(0., std::min(1., (xy-path[i]).dot(delta) / std::max(delta.squaredNorm(), 1e-12)));
      Eigen::Vector2d point = path[i] + weight * delta;
      double distance = (xy-point).norm();
      if (distance < best) { best = distance; segment = i; projection = point; }
    }
    if (best > .20) return {};
    std::vector<Eigen::Vector2d> result{xy};
    if ((projection-xy).norm() > 1e-6) result.push_back(projection);
    result.insert(result.end(), path.begin() + segment + 1, path.end());
    return result;
  }

  void snapshots(kitchen_planner::GetPlan::Response& res, bool include_maps) {
    auto map = manager_->sdf_map_;
    auto ed = manager_->ed_;
    for (const auto& center : ed->frontier_averages_) {
      geometry_msgs::Point point; point.x = center.x(); point.y = center.y();
      res.frontier_centers.push_back(point);
    }
    if (!include_maps) return;
    Eigen::Vector2d origin, size;
    map->getRegion(origin, size);
    res.map_resolution_m = map->getResolution();
    res.map_width = int(std::ceil(size.x() / res.map_resolution_m));
    res.map_height = int(std::ceil(size.y() / res.map_resolution_m));
    res.map_origin.x = origin.x(); res.map_origin.y = origin.y();
    for (int i = 0; i < map->getVoxelNum(); ++i) {
      auto index = map->addressToIdx(i);
      res.map_occupancy.push_back(map->getOccupancy(index));
      res.map_inflated.push_back(map->getInflateOccupancy(index));
    }
  }

  bool plan(kitchen_planner::GetPlan::Request& req, kitchen_planner::GetPlan::Response& res) {
    if (req.reset || !manager_) {
      manager_.reset(new ExplorationManager);
      manager_->initialize(nh_);
      last_sequence_ = 0;
      committed_path_.clear();
      committed_path_complete_ = false;
      committed_target_ = false;
      committed_active_frontier_ = false;
      path_version_ = 0;
    }
    if (req.sequence <= last_sequence_ || req.predicted_depth.width != 640 ||
        req.predicted_depth.height != 480 || req.predicted_depth.encoding != "32FC1" ||
        req.predicted_depth.step != 640 * sizeof(float) ||
        req.predicted_depth.data.size() != 640 * 480 * sizeof(float) ||
        !std::isfinite(req.itm_score) || req.confidence_threshold <= 0. || req.confidence_threshold > 1.)
      return false;
    last_sequence_ = req.sequence;
    res.sequence = req.sequence;
    const auto& pos = req.predicted_base_pose.pose.pose.position;
    const auto& q = req.predicted_base_pose.pose.pose.orientation;
    double yaw = tf::getYaw(q);
    Eigen::Vector3d xyz(pos.x, pos.y, pos.z);
    Eigen::Vector2d xy(pos.x, pos.y);
    if (!std::isfinite(xyz.sum()) || !std::isfinite(yaw) || !manager_->sdf_map_->isInMap(xy))
      return false;
    std::vector<double> bounds;
    nh_.getParam("robot_footprint_xy", bounds);
    if (bounds.size() != 4) return false;
    manager_->sdf_map_->clearRobotFootprint(xy, yaw,
      Eigen::Vector2d(bounds[0], bounds[1]), Eigen::Vector2d(bounds[2], bounds[3]));
    manager_->object_map2d_->setConfidenceThreshold(req.confidence_threshold);
    manager_->sdf_map_->rosInterface()->ingestObservation(
      boost::make_shared<sensor_msgs::Image>(req.predicted_depth),
      boost::make_shared<nav_msgs::Odometry>(req.predicted_camera_pose),
      boost::make_shared<plan_env::MultipleMasksWithConfidence>(req.objects), req.itm_score);
    auto frontier = manager_->frontier_map2d_;
    auto ed = manager_->ed_;
    frontier->searchFrontiers();
    frontier->dormantSeenFrontiers(xy, yaw);
    if (req.release_path) committed_path_.clear();
    if (req.avoid_frontier) {
      Eigen::Vector2d avoid(req.avoid_frontier_point.x, req.avoid_frontier_point.y);
      if (!std::isfinite(avoid.sum()) || !manager_->sdf_map_->isInMap(avoid)) return false;
      std::vector<std::vector<Eigen::Vector2d>> clusters;
      std::vector<Eigen::Vector2d> centers;
      frontier->getFrontiers(clusters, centers);
      const Eigen::Vector2d requested = avoid;
      double closest = 1.;
      for (const auto& center : centers) {
        double distance = (center-requested).norm();
        if (distance < closest) { closest = distance; avoid = center; }
      }
      if (closest < 1.) frontier->setForceDormantFrontier(avoid);
    }
    frontier->getFrontiers(ed->frontiers_, ed->frontier_averages_);
    frontier->getDormantFrontiers(ed->dormant_frontiers_, ed->dormant_frontier_averages_);
    manager_->object_map2d_->getObjects(ed->objects_, ed->object_averages_, ed->object_labels_);
    res.exploration_result = manager_->planNextBestPoint(xyz, yaw);
    const int raw_result = res.exploration_result;
    res.path.header = req.predicted_base_pose.header;
    res.path.header.frame_id = "episode";
    bool path_complete = false;
    auto safe_path = safePrefix(ed->next_best_path_, path_complete);
    bool keep = false;
    const bool target = ed->selected_object_reliable_;
    const bool frontier_active = !committed_active_frontier_ ||
      kitchen_planner::frontierStillActive(committed_frontier_, ed->frontier_averages_, frontier_match_);
    const bool compatible = target == committed_target_ && (target || frontier_active) &&
      (!target || (ed->selected_object_center_-committed_target_center_).norm() <= target_shift_);
    res.path_event = req.release_path ? "recovery_release" : (!frontier_active ? "frontier_retired" : "new_path");
    // Both exploration and approach paths are committed. A reliable target
    // preempts exploration; a changed target or new obstacle releases the path.
    if (compatible && !committed_path_.empty() &&
        (committed_path_.back() - xy).norm() > waypoint_tolerance_) {
      bool still_complete = false;
      auto previous = safePrefix(remainingPath(committed_path_, xy), still_complete);
      if (!previous.empty() &&
          (previous.back() - committed_path_.back()).norm() < 1e-6) {
        safe_path = previous;
        path_complete = committed_path_complete_ && still_complete;
        keep = true;
        res.path_event = "committed_path";
        if (!target) res.exploration_result = EXPLORATION;
      } else {
        res.path_event = "obstacle_or_route_invalidated";
      }
    }
    // Keep the terminal endpoint stable during final heading and confirmation.
    if (compatible && committed_target_ && committed_path_complete_ &&
        !committed_path_.empty() && (committed_path_.back()-xy).norm() <= waypoint_tolerance_ &&
        free(committed_path_.back())) {
      bool complete = false;
      auto terminal = safePrefix({xy, committed_path_.back()}, complete);
      if (complete && !terminal.empty()) {
        safe_path = terminal; path_complete = true; keep = true;
        res.path_event = "committed_terminal";
      }
    }
    if (!keep) ++path_version_;
    if (!safe_path.empty()) {
      committed_path_ = safe_path;
      committed_path_complete_ = path_complete;
      if (!keep) committed_target_center_ = ed->selected_object_center_;
      if (!keep) {
        committed_frontier_ = ed->next_pos_;
        committed_active_frontier_ = !target && raw_result == EXPLORATION &&
          kitchen_planner::frontierStillActive(committed_frontier_, ed->frontier_averages_, .075);
      }
      committed_target_ = target;
    } else {
      committed_path_.clear();
    }
    res.path_version = path_version_;
    res.path_complete = path_complete;
    if (!safe_path.empty()) {
      for (const auto& point : safe_path) {
        geometry_msgs::PoseStamped pose;
        pose.header = res.path.header;
        pose.pose.position.x = point.x(); pose.pose.position.y = point.y();
        pose.pose.orientation.w = 1.;
        res.path.poses.push_back(pose);
      }
    }
    res.target_reliable = ed->selected_object_reliable_;
    auto center = keep && target ? committed_target_center_ : ed->selected_object_center_;
    res.target_center.x = center.x();
    res.target_center.y = center.y();
    res.clearance_forward_m = clearance(xy, yaw, 1.);
    res.clearance_backward_m = clearance(xy, yaw, -1.);
    // Like ApexNav's observation scans, rotation can acquire unknown views.
    // This means no known obstacle in the inflated swept disk, not guaranteed
    // clearance in unseen space. Actual contact/overlap still fails evaluation.
    res.rotation_safe = free(xy);
    res.obstacle_distance_m = manager_->sdf_map_->getDistance(xy);
    snapshots(res, req.include_maps);
    if (!ed->next_best_path_.empty() && res.exploration_result == EXPLORATION &&
        (ed->next_best_path_.back() - xy).norm() < .15)
      frontier->setForceDormantFrontier(ed->next_best_path_.back());
    return true;
  }

public:
  KitchenPlanner() {
    nh_.param("robot_radius", radius_, .3756144965253605);
    nh_.param("safety_margin", margin_, .05);
    nh_.param("waypoint_tolerance_m", waypoint_tolerance_, .045);
    nh_.param("path_commit_target_shift_m", target_shift_, .20);
    nh_.param("frontier_commit_match_m", frontier_match_, .20);
    service_ = nh_.advertiseService("get_plan", &KitchenPlanner::plan, this);
  }
};

int main(int argc, char** argv) {
  ros::init(argc, argv, "kitchen_planner");
  KitchenPlanner planner;
  ros::spin();
  return 0;
}
