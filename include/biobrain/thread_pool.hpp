#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace bio {

class ThreadPool {
public:
    explicit ThreadPool(int threads) {
        if (threads < 1) threads = 1;
        n_ = threads;
        for (int i = 0; i < n_; ++i) workers_.emplace_back([this, i]() { worker_loop(i); });
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
            ++generation_;
        }
        cv_start_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
    }

    int size() const { return n_; }

    void parallel_for(int tasks, const std::function<void(int)>& fn) {
        if (tasks <= 1 || n_ <= 1) {
            for (int t = 0; t < tasks; ++t) fn(t);
            return;
        }
        std::unique_lock<std::mutex> lk(m_);
        job_ = &fn;
        tasks_ = tasks;
        pending_ = n_;
        next_task_.store(0);
        ++generation_;
        cv_start_.notify_all();
        cv_done_.wait(lk, [this]() { return pending_ == 0; });
        job_ = nullptr;
    }

private:
    void worker_loop(int) {
        int seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(m_);
            cv_start_.wait(lk, [this, seen]() { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            const std::function<void(int)>* job = job_;
            int total = tasks_;
            lk.unlock();
            for (;;) {
                int t = next_task_.fetch_add(1);
                if (t >= total) break;
                (*job)(t);
            }
            lk.lock();
            if (--pending_ == 0) cv_done_.notify_one();
        }
    }

    int n_ = 1;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    const std::function<void(int)>* job_ = nullptr;
    int tasks_ = 0;
    int pending_ = 0;
    int generation_ = 0;
    bool stop_ = false;
    std::atomic<int> next_task_{0};
};

}
