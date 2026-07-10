#include "weapon_tip_detector/palm_reference_detector.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace weapon_tip_detector
{

bool PalmReferenceDetector::loadReference(
  const int slot_id,
  const PalmReferenceSlotParams & param)
{
  ReferenceFrame ref;

  const cv::Mat rgb = cv::imread(param.empty_rgb_path, cv::IMREAD_COLOR);
  if (rgb.empty()) {
    references_.erase(slot_id);
    params_.erase(slot_id);
    return false;
  }
  cv::cvtColor(rgb, ref.rgb_gray, cv::COLOR_BGR2GRAY);

  const cv::Mat depth = cv::imread(param.empty_depth_path, cv::IMREAD_UNCHANGED);
  if (!depth.empty()) {
    if (depth.type() == CV_32FC1) {
      ref.depth = depth.clone();
    } else if (depth.type() == CV_16UC1) {
      depth.convertTo(ref.depth, CV_32FC1, 0.001);
    }
  }

  if (param.candidate_mask_mode == "rgb_and_depth" && ref.depth.empty()) {
    references_.erase(slot_id);
    params_.erase(slot_id);
    return false;
  }

  references_[slot_id] = ref;
  params_[slot_id] = param;
  return true;
}

PalmReferenceResult PalmReferenceDetector::evaluate(
  const int slot_id,
  const cv::Mat & rgb,
  const cv::Mat & depth,
  const cv::Rect & detect_roi)
{
  PalmReferenceResult result;

  const auto reference_it = references_.find(slot_id);
  const auto params_it = params_.find(slot_id);
  if (reference_it == references_.end() || params_it == params_.end()) {
    result.rejected_reason = "reference_not_loaded";
    return result;
  }
  if (rgb.empty()) {
    result.rejected_reason = "current_rgb_empty";
    return result;
  }

  const auto & ref = reference_it->second;
  const auto & param = params_it->second;

  cv::Mat gray;
  cv::cvtColor(rgb, gray, cv::COLOR_BGR2GRAY);
  if (gray.size() != ref.rgb_gray.size()) {
    result.rejected_reason = "reference_rgb_size_mismatch";
    return result;
  }

  const cv::Rect roi = detect_roi & cv::Rect(0, 0, gray.cols, gray.rows);
  if (roi.area() <= 0) {
    result.rejected_reason = "invalid_detect_roi";
    return result;
  }

  cv::Mat rgb_absdiff;
  cv::absdiff(gray(roi), ref.rgb_gray(roi), rgb_absdiff);

  cv::Mat dark_roi;
  cv::threshold(gray(roi), dark_roi, param.dark_gray_threshold, 255, cv::THRESH_BINARY_INV);

  cv::Mat changed_roi;
  cv::threshold(rgb_absdiff, changed_roi, param.rgb_diff_threshold, 255, cv::THRESH_BINARY);

  cv::Mat rgb_diff_roi;
  cv::bitwise_and(dark_roi, changed_roi, rgb_diff_roi);

  cv::Mat depth_diff_roi = cv::Mat::zeros(roi.height, roi.width, CV_8UC1);
  const bool depth_compatible =
    !ref.depth.empty() && !depth.empty() &&
    ref.depth.size() == depth.size() &&
    ref.depth.type() == CV_32FC1 && depth.type() == CV_32FC1;

  if (depth_compatible) {
    const cv::Mat now_depth = depth(roi);
    const cv::Mat ref_depth = ref.depth(roi);

    for (int y = 0; y < roi.height; ++y) {
      const float * now_ptr = now_depth.ptr<float>(y);
      const float * ref_ptr = ref_depth.ptr<float>(y);
      uint8_t * mask_ptr = depth_diff_roi.ptr<uint8_t>(y);

      for (int x = 0; x < roi.width; ++x) {
        const float now_z = now_ptr[x];
        const float ref_z = ref_ptr[x];
        const bool now_valid = std::isfinite(now_z) && now_z > 0.05F;
        const bool ref_valid = std::isfinite(ref_z) && ref_z > 0.05F;
        const bool nearer =
          now_valid && ref_valid &&
          static_cast<double>(now_z) < static_cast<double>(ref_z) - param.depth_delta;
        const bool hole = param.allow_depth_hole && ref_valid && !now_valid;
        mask_ptr[x] = (nearer || hole) ? 255 : 0;
      }
    }
  } else if (param.candidate_mask_mode == "rgb_and_depth") {
    result.rejected_reason = "reference_depth_unavailable";
    return result;
  }

  if (param.enable_ignore_mask) {
    for (const cv::Rect2d & normalized : param.ignore_rects) {
      cv::Rect ignored(
        static_cast<int>(std::lround(normalized.x * roi.width)),
        static_cast<int>(std::lround(normalized.y * roi.height)),
        static_cast<int>(std::lround(normalized.width * roi.width)),
        static_cast<int>(std::lround(normalized.height * roi.height)));
      ignored &= cv::Rect(0, 0, roi.width, roi.height);
      if (ignored.area() > 0) {
        rgb_diff_roi(ignored).setTo(0);
        depth_diff_roi(ignored).setTo(0);
      }
    }
  }

  result.rgb_diff_pixels = cv::countNonZero(rgb_diff_roi);
  result.depth_diff_pixels = cv::countNonZero(depth_diff_roi);

  cv::Mat candidate_roi;
  if (param.candidate_mask_mode == "rgb_and_depth") {
    cv::bitwise_and(rgb_diff_roi, depth_diff_roi, candidate_roi);
  } else if (param.candidate_mask_mode == "rgb_or_depth") {
    cv::bitwise_or(rgb_diff_roi, depth_diff_roi, candidate_roi);
  } else {
    result.rejected_reason = "invalid_candidate_mask_mode";
    return result;
  }

  const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
  cv::morphologyEx(candidate_roi, candidate_roi, cv::MORPH_CLOSE, kernel);

  result.rgb_diff_mask = cv::Mat::zeros(gray.size(), CV_8UC1);
  result.depth_diff_mask = cv::Mat::zeros(gray.size(), CV_8UC1);
  result.candidate_mask = cv::Mat::zeros(gray.size(), CV_8UC1);
  rgb_diff_roi.copyTo(result.rgb_diff_mask(roi));
  depth_diff_roi.copyTo(result.depth_diff_mask(roi));
  candidate_roi.copyTo(result.candidate_mask(roi));

  cv::Mat labels;
  cv::Mat stats;
  cv::Mat centroids;
  const int component_count = cv::connectedComponentsWithStats(
    candidate_roi, labels, stats, centroids, 8, CV_32S);
  result.raw_component_count = std::max(0, component_count - 1);

  int best_idx = -1;
  double best_score = 0.0;
  const double roi_area = static_cast<double>(std::max(1, roi.area()));

  for (int i = 1; i < component_count; ++i) {
    const int area = stats.at<int>(i, cv::CC_STAT_AREA);
    const int left = stats.at<int>(i, cv::CC_STAT_LEFT);
    const int top = stats.at<int>(i, cv::CC_STAT_TOP);
    const int width = stats.at<int>(i, cv::CC_STAT_WIDTH);
    const int height = stats.at<int>(i, cv::CC_STAT_HEIGHT);

    const double aspect = static_cast<double>(width) / std::max(1, height);
    const double fill = static_cast<double>(area) / std::max(1, width * height);
    const double area_ratio = static_cast<double>(area) / roi_area;
    const double center_x = (left + width * 0.5) / std::max(1, roi.width);
    const double center_y = (top + height * 0.5) / std::max(1, roi.height);

    if (area < param.min_area || width < param.min_width || height < param.min_height) {
      continue;
    }
    if (aspect < param.min_aspect_ratio || fill < param.min_fill_ratio ||
        area_ratio > param.max_area_ratio)
    {
      continue;
    }
    if (center_x < param.center_x_min || center_x > param.center_x_max ||
        center_y < param.center_y_min || center_y > param.center_y_max)
    {
      continue;
    }

    const double score = static_cast<double>(area) + aspect * 10.0 + fill * 100.0;
    if (score > best_score) {
      best_score = score;
      best_idx = i;
    }
  }

  if (best_idx < 0) {
    result.rejected_reason = "no_candidate_passes_thresholds";
    return result;
  }

  result.raw_present = true;
  result.final_score = best_score;
  result.rejected_reason = "accepted_reference_fallback";
  result.best_bbox = cv::Rect(
    roi.x + stats.at<int>(best_idx, cv::CC_STAT_LEFT),
    roi.y + stats.at<int>(best_idx, cv::CC_STAT_TOP),
    stats.at<int>(best_idx, cv::CC_STAT_WIDTH),
    stats.at<int>(best_idx, cv::CC_STAT_HEIGHT));
  result.best_area = stats.at<int>(best_idx, cv::CC_STAT_AREA);
  return result;
}

}  // namespace weapon_tip_detector
