#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <vector>

namespace kitchen_planner {
// Map safety alone does not establish that an exploration goal still offers
// information: the associated frontier may have been observed or retired.
inline bool frontierStillActive(const Eigen::Vector2d& selected,
                               const std::vector<Eigen::Vector2d>& active,
                               double tolerance) {
  return std::any_of(active.begin(), active.end(), [&](const Eigen::Vector2d& center) {
    return (center-selected).norm() <= tolerance;
  });
}
}  // namespace kitchen_planner
