/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file cuda_timer.hpp
 *
 *  \brief Timer for CUDA kernels.
 */

#ifndef __CUDA_TIMER_HPP__
#define __CUDA_TIMER_HPP__

#include <map>
#include <vector>
#include <string>
#include <stdio.h>

namespace sirius {

class CUDA_timers_wrapper
{
  private:
    std::map<std::string, std::vector<float>> cuda_timers_;

  public:
    void
    add_measurment(std::string const& label, float value)
    {
        cuda_timers_[label].push_back(value / 1000);
    }

    void
    print()
    {
        std::printf("\n");
        std::printf("CUDA timers \n");
        for (int i = 0; i < 115; i++)
            std::printf("-");
        std::printf("\n");
        std::printf("name                                                              count      total        min     "
                    "   max    average\n");
        for (int i = 0; i < 115; i++)
            std::printf("-");
        std::printf("\n");

        std::map<std::string, std::vector<float>>::iterator it;
        for (it = cuda_timers_.begin(); it != cuda_timers_.end(); it++) {
            int count    = (int)it->second.size();
            double total = 0.0;
            float minval = 1e10;
            float maxval = 0.0;
            for (int i = 0; i < count; i++) {
                total += it->second[i];
                minval = std::min(minval, it->second[i]);
                maxval = std::max(maxval, it->second[i]);
            }
            double average = (count == 0) ? 0.0 : total / count;
            if (count == 0) {
                minval = 0.0;
            }

            std::printf("%-60s :    %5i %10.4f %10.4f %10.4f %10.4f\n", it->first.c_str(), count, total, minval, maxval,
                        average);
        }
    }
};

class CUDA_timer
{
  private:
#if defined(SIRIUS_CUDA)
    cudaEvent_t e_start_;
    cudaEvent_t e_stop_;
#elif defined(SIRIUS_MUSA)
    musaEvent_t e_start_;
    musaEvent_t e_stop_;
#endif
    bool active_;
    std::string label_;

    void
    start()
    {
#if defined(SIRIUS_CUDA)
        cudaEventCreate(&e_start_);
        cudaEventCreate(&e_stop_);
        cudaEventRecord(e_start_, 0);
#elif defined(SIRIUS_MUSA)
        musaEventCreate(&e_start_);
        musaEventCreate(&e_stop_);
        musaEventRecord(e_start_, 0);
#endif
    }

    void
    stop()
    {
        float time;
#if defined(SIRIUS_CUDA)
        cudaEventRecord(e_stop_, 0);
        cudaEventSynchronize(e_stop_);
        cudaEventElapsedTime(&time, e_start_, e_stop_);
        cudaEventDestroy(e_start_);
        cudaEventDestroy(e_stop_);
#elif defined(SIRIUS_MUSA)
        musaEventRecord(e_stop_, 0);
        musaEventSynchronize(e_stop_);
        musaEventElapsedTime(&time, e_start_, e_stop_);
        musaEventDestroy(e_start_);
        musaEventDestroy(e_stop_);
#endif
        cuda_timers_wrapper().add_measurment(label_, time);
        active_ = false;
    }

  public:
    CUDA_timer(std::string const& label__)
        : label_(label__)
        , active_(false)
    {
        start();
    }

    ~CUDA_timer()
    {
        stop();
    }

    static CUDA_timers_wrapper&
    cuda_timers_wrapper()
    {
        static CUDA_timers_wrapper cuda_timers_wrapper_;
        return cuda_timers_wrapper_;
    }
};

} // namespace sirius

#endif
