#pragma once

#include <opencv2/opencv.hpp>

#include <map>
#include <string>
#include <vector>

namespace weapon_tip_detector
{

// Legacy type name retained to minimize migration risk.
// The implementation is now generic for palm and fist reference fallback.
struct PalmReferenceSlotParams
{
  std::string empty_rgb_path;
  std::string empty_depth_path;
  std::string candidate_mask_mode{"rgb_or_depth"};

  int dark_gray_threshold{90};
  int rgb_diff_threshold{35};
  double depth_delta{0.04};
  bool allow_depth_hole{true};

  int min_area{300};
  int min_width{40};
  int min_height{10};
  double min_aspect_ratio{0.35};
  double min_fill_ratio{0.05};
  double max_area_ratio{1.0};

  double center_x_min{0.0};
  double center_x_max{1.0};
  double center_y_min{0.0};
  double center_y_max{1.0};

  bool enable_ignore_mask{false};
  std::vector<cv::Rect2d> ignore_rects;
  int stable_required_frames{3};
};

struct PalmReferenceResult
{
  bool raw_present{false};
  cv::Mat candidate_mask;
  cv::Mat rgb_diff_mask;
  cv::Mat depth_diff_mask;
  cv::Rect best_bbox;
  int best_area{0};
  int raw_component_count{0};
  int rgb_diff_pixels{0};
  int depth_diff_pixels{0};
  double final_score{0.0};
  std::string rejected_reason{"not_evaluated"};
};

class PalmReferenceDetector
{
public:
  PalmReferenceDetector() = default;
  ~PalmReferenceDetector() = default;

  bool loadReference(int slot_id, const PalmReferenceSlotParams & params);

  PalmReferenceResult evaluate(
    int slot_id,
    const cv::Mat & rgb,
    const cv::Mat & depth,
    const cv::Rect & detect_roi);

private:
  struct ReferenceFrame
  {
    cv::Mat rgb_gray;
    cv::Mat depth;
  };

  std::map<int, ReferenceFrame> references_;
  std::map<int, PalmReferenceSlotParams> params_;
};

}  // namespace weapon_tip_detector
