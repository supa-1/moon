// ROS 2 read-only example: print the atomic JSON message without a JSON dependency.
// This executable creates no command publisher and calls no enable service.
#include <memory>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

class IntentReader final : public rclcpp::Node {
public:
  IntentReader() : Node("navi_intent_reader_cpp") {
    subscription_ = create_subscription<std_msgs::msg::String>(
      "/navi/intent", rclcpp::QoS(1).reliable().durability_volatile(),
      [this](std_msgs::msg::String::ConstSharedPtr message) {
        RCLCPP_INFO(get_logger(), "%s", message->data.c_str());
      });
    RCLCPP_INFO(get_logger(), "Reading /navi/intent only; no command publisher is created.");
  }

private:
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr subscription_;
};

int main(int argc, char ** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<IntentReader>());
  rclcpp::shutdown();
  return 0;
}
