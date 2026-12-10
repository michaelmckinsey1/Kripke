//
// Copyright (c) 2014-26, Lawrence Livermore National Security, LLC
// and Kripke project contributors. See the Kripke/COPYRIGHT file for details.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//

#ifndef KRIPKE_ARCH_LPLUSTIMES
#define KRIPKE_ARCH_LPLUSTIMES

#include <Kripke.h>
#include <Kripke/VarTypes.h>

namespace Kripke {
namespace Arch {


template<typename AL>
struct Policy_LPlusTimes;

template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_Sequential, LayoutT_DGZ>> {
  using ExecPolicy =
    KernelPolicy<
      For<0, seq_exec, // Direction
        For<1, seq_exec, // Moment
          For<2, seq_exec, // Group
            For<3, seq_exec, // Zone
              Lambda<0>
            >
          >
        >
      >
    >;
};

template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_Sequential, LayoutT_DZG>> {
  using ExecPolicy =
    KernelPolicy<
      For<0, seq_exec, // Direction
        For<1, seq_exec, // Moment
          For<3, seq_exec, // Zone
            For<2, seq_exec, // Group
              Lambda<0>
            >
          >
        >
      >
    >;
};

template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_Sequential, LayoutT_GDZ>> {
  using ExecPolicy =
    KernelPolicy<
      For<2, seq_exec, // Group
        For<0, seq_exec, // Direction
          For<1, seq_exec, // Moment
            For<3, seq_exec, // Zone
              Lambda<0>
            >
          >
        >
      >
    >;
};


template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_Sequential, LayoutT_GZD>> {
  using ExecPolicy =
    KernelPolicy<
      For<2, seq_exec, // Group
        For<3, seq_exec, // Zone
          For<0, seq_exec, // Direction
            For<1, seq_exec, // Moment
              Lambda<0>
            >
          >
        >
      >
    >;
};

template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_Sequential, LayoutT_ZDG>> {
  using ExecPolicy =
    KernelPolicy<
      For<3, seq_exec, // Zone
        For<0, seq_exec, // Direction
          For<1, seq_exec, // Moment
            For<2, seq_exec, // Group
              Lambda<0>
            >
          >
        >
      >
    >;
};



template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_Sequential, LayoutT_ZGD>> {
  using ExecPolicy =
    KernelPolicy<
      For<3, seq_exec, // Zone
        For<2, seq_exec, // Group
          For<0, seq_exec, // Direction
            For<1, seq_exec, // Moment
              Lambda<0>
            >
          >
        >
      >
    >;
};



#ifdef KRIPKE_USE_OPENMP

template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_OpenMP, LayoutT_DGZ>> {
  using ExecPolicy =
    KernelPolicy<
      Collapse<omp_parallel_collapse_exec, ArgList<0,2>, // Direction, Group
        For<1, seq_exec, // Moment
          For<3, seq_exec, // Zone
            Lambda<0>
          >
        >
      >
    >;
};

template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_OpenMP, LayoutT_DZG>> {
  using ExecPolicy =
    KernelPolicy<
      Collapse<omp_parallel_collapse_exec, ArgList<0,3>, // Direction, Zone
        For<1, seq_exec, // Moment
          For<2, seq_exec, // Group
            Lambda<0>
          >
        >
      >
    >;
};

template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_OpenMP, LayoutT_GDZ>> {
  using ExecPolicy =
    KernelPolicy<
      Collapse<omp_parallel_collapse_exec, ArgList<2,0>, // Group, Direciton
        For<1, seq_exec, // Moment
          For<3, seq_exec, // Zone
            Lambda<0>
          >
        >
      >
    >;
};


template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_OpenMP, LayoutT_GZD>> {
  using ExecPolicy =
    KernelPolicy<
      Collapse<omp_parallel_collapse_exec, ArgList<2,3,0>, // Group, Zone, Direciton
        For<1, seq_exec, // Moment
          Lambda<0>
        >
      >
    >;
};

template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_OpenMP, LayoutT_ZDG>> {
  using ExecPolicy =
    KernelPolicy<
      Collapse<omp_parallel_collapse_exec, ArgList<3,0>, // Zone, Direction
        For<1, seq_exec, // Moment
          For<2, seq_exec, // Group
            Lambda<0>
          >
        >
      >
    >;
};



template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_OpenMP, LayoutT_ZGD>> {
  using ExecPolicy =
    KernelPolicy<
      Collapse<omp_parallel_collapse_exec, ArgList<3,2,0>, // Zone, Group, Direction
        For<1, seq_exec, // Moment
          Lambda<0>
        >
      >
    >;
};
#endif // KRIPKE_USE_OPENMP



#ifdef KRIPKE_USE_CUDA

template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_CUDA, LayoutT_DGZ>> {
  using AccumPolicy =
    KernelPolicy<
      RAJA::statement::CudaKernelFixed<256,
        For<0, RAJA::cuda_block_z_loop, // Direction
          For<1, RAJA::cuda_block_y_loop, // group
            For<2, RAJA::cuda_global_size_x_direct<256>, // zone
              Lambda<0>
            >
          >
        >
      >
    >;
};

template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_CUDA, LayoutT_DZG>> {
    using AccumPolicy =
      KernelPolicy<
        CudaKernel<
          For<0, cuda_block_x_loop, // Direction
            For<2, cuda_block_y_loop, // zone
              For<1, cuda_thread_x_loop, // group
                Lambda<0>
              >
            >
          >
        >
      >;
};

template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_CUDA, LayoutT_GDZ>> {
    using AccumPolicy =
      KernelPolicy<
        RAJA::statement::CudaKernelFixed<256,
          For<1, RAJA::cuda_block_z_loop, // group
            For<0, RAJA::cuda_block_y_loop, // direction
              For<2, RAJA::cuda_global_size_x_direct<256>, // zone
                Lambda<0>
              >
            >
          >
        >
      >;
};


template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_CUDA, LayoutT_GZD>> {
    using AccumPolicy =
      KernelPolicy<
        CudaKernel<
          For<1, cuda_block_x_loop, // group
            For<2, cuda_block_y_loop, // zone
              For<0, cuda_thread_x_loop, // direction
                Lambda<0>
              >
            >
          >
        >
      >;
    // Threads on direction (stride 1) are idle when a direction set holds
    // few directions; then spread zones (next-innermost) over a full grid.
    using AccumPolicyShortInner =
      KernelPolicy<
        RAJA::statement::CudaKernelFixed<256,
          For<0, RAJA::cuda_block_z_loop, // direction
            For<1, RAJA::cuda_block_y_loop, // group
              For<2, RAJA::cuda_global_size_x_direct<256>, // zone
                Lambda<0>
              >
            >
          >
        >
      >;
};

template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_CUDA, LayoutT_ZDG>> {
    using AccumPolicy =
      KernelPolicy<
        CudaKernel<
          For<2, cuda_block_x_loop, // zone
            For<0, cuda_block_y_loop, // direction
              For<1, cuda_thread_x_loop, // group
                Lambda<0>
              >
            >
          >
        >
      >;
};



template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_CUDA, LayoutT_ZGD>> {
    using AccumPolicy =
      KernelPolicy<
        CudaKernel<
          For<2, cuda_block_x_loop, // zone
            For<1, cuda_block_y_loop, // group
              For<0, cuda_thread_x_loop, // direction
                Lambda<0>
              >
            >
          >
        >
      >;
    // Threads on direction (stride 1) are idle when a direction set holds
    // few directions; then put groups (next-innermost) on the threads.
    using AccumPolicyShortInner =
      KernelPolicy<
        CudaKernel<
          For<2, cuda_block_x_loop, // zone
            For<0, cuda_block_y_loop, // direction
              For<1, cuda_thread_x_loop, // group
                Lambda<0>
              >
            >
          >
        >
      >;
};

#endif // KRIPKE_USE_CUDA


#ifdef KRIPKE_USE_HIP

template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_HIP, LayoutT_DGZ>> {
  using AccumPolicy =
    KernelPolicy<
      RAJA::statement::HipKernelFixed<256,
        For<0, RAJA::hip_block_z_loop, // Direction
          For<1, RAJA::hip_block_y_loop, // group
            For<2, RAJA::hip_global_size_x_direct<256>, // zone
              Lambda<0>
            >
          >
        >
      >
    >;
};

template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_HIP, LayoutT_DZG>> {
    using AccumPolicy =
      KernelPolicy<
        HipKernel<
          For<0, hip_block_x_loop, // Direction
            For<2, hip_block_y_loop, // zone
              For<1, hip_thread_x_loop, // group
                Lambda<0>
              >
            >
          >
        >
      >;
};

template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_HIP, LayoutT_GDZ>> {
    using AccumPolicy =
      KernelPolicy<
        RAJA::statement::HipKernelFixed<256,
          For<1, RAJA::hip_block_z_loop, // group
            For<0, RAJA::hip_block_y_loop, // direction
              For<2, RAJA::hip_global_size_x_direct<256>, // zone
                Lambda<0>
              >
            >
          >
        >
      >;
};


template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_HIP, LayoutT_GZD>> {
    using AccumPolicy =
      KernelPolicy<
        HipKernel<
          For<1, hip_block_x_loop, // group
            For<2, hip_block_y_loop, // zone
              For<0, hip_thread_x_loop, // direction
                Lambda<0>
              >
            >
          >
        >
      >;
    // Threads on direction (stride 1) are idle when a direction set holds
    // few directions; then spread zones (next-innermost) over a full grid.
    using AccumPolicyShortInner =
      KernelPolicy<
        RAJA::statement::HipKernelFixed<256,
          For<0, RAJA::hip_block_z_loop, // direction
            For<1, RAJA::hip_block_y_loop, // group
              For<2, RAJA::hip_global_size_x_direct<256>, // zone
                Lambda<0>
              >
            >
          >
        >
      >;
};

template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_HIP, LayoutT_ZDG>> {
    using AccumPolicy =
      KernelPolicy<
        HipKernel<
          For<2, hip_block_x_loop, // zone
            For<0, hip_block_y_loop, // direction
              For<1, hip_thread_x_loop, // group
                Lambda<0>
              >
            >
          >
        >
      >;
};



template<>
struct Policy_LPlusTimes<ArchLayoutT<ArchT_HIP, LayoutT_ZGD>> {
    using AccumPolicy =
      KernelPolicy<
        HipKernel<
          For<2, hip_block_x_loop, // zone
            For<1, hip_block_y_loop, // group
              For<0, hip_thread_x_loop, // direction
                Lambda<0>
              >
            >
          >
        >
      >;
    // Threads on direction (stride 1) are idle when a direction set holds
    // few directions; then put groups (next-innermost) on the threads.
    using AccumPolicyShortInner =
      KernelPolicy<
        HipKernel<
          For<2, hip_block_x_loop, // zone
            For<0, hip_block_y_loop, // direction
              For<1, hip_thread_x_loop, // group
                Lambda<0>
              >
            >
          >
        >
      >;
};

#endif // KRIPKE_USE_HIP
}
}
#endif
