#ifndef NAVI_IMU_INGRESS_HPP
#define NAVI_IMU_INGRESS_HPP

#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace navi_imu_ingress {

// Transfer ownership at the receiver boundary. Estimator state stays with
// the consumer; neither reception nor a diagnostic snapshot changes it.
template<class MessagePtr>
class Buffer {
public:
    struct Record {
        MessagePtr message;
        double source_stamp_s;
        double receipt_ros_s;
        double receipt_steady_s;
        std::uint64_t sequence;
    };

    struct Snapshot {
        std::size_t pending = 0;
        std::uint64_t received = 0;
        bool overflow = false;
        bool receiver_failed = false;
        double last_source_stamp_s = std::numeric_limits<double>::quiet_NaN();
        double last_receipt_ros_s = std::numeric_limits<double>::quiet_NaN();
        double last_receipt_steady_s = std::numeric_limits<double>::quiet_NaN();
    };

    explicit Buffer(std::size_t capacity = 2000) : capacity_(capacity) {
        if (capacity_ == 0) {
            throw std::invalid_argument("IMU ingress capacity must be nonzero");
        }
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    // The receive sequence counts every attempt, including rejected records.
    // A capacity breach is a durable fault, never a rolling-history eviction.
    bool push(MessagePtr message, double source, double ros, double steady) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++status_.received;
        status_.last_source_stamp_s = source;
        status_.last_receipt_ros_s = ros;
        status_.last_receipt_steady_s = steady;
        if (status_.overflow || status_.receiver_failed) {
            return false;
        }
        if (records_.size() >= capacity_) {
            status_.overflow = true;
            return false;
        }
        records_.push_back(Record{std::move(message), source, ros, steady,
                                  status_.received});
        status_.pending = records_.size();
        return true;
    }

    std::deque<Record> take_all() {
        std::deque<Record> result;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            result.swap(records_);
            status_.pending = 0;
        }
        return result;
    }

    Snapshot snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return status_;
    }

    void mark_receiver_failed() {
        std::lock_guard<std::mutex> lock(mutex_);
        status_.receiver_failed = true;
    }

private:
    const std::size_t capacity_;
    mutable std::mutex mutex_;
    std::deque<Record> records_;
    Snapshot status_;
};

}  // namespace navi_imu_ingress

#endif  // NAVI_IMU_INGRESS_HPP
