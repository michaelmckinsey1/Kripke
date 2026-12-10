//
// Copyright (c) 2014-26, Lawrence Livermore National Security, LLC
// and Kripke project contributors. See the Kripke/COPYRIGHT file for details.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//

#include <Kripke/SweepSolver.h>

#include <Kripke.h>
#include <Kripke/Kernel.h>
#include <Kripke/ParallelComm.h>
#include <Kripke/Timing.h>
#include <Kripke/VarTypes.h>
#include <algorithm>
#include <vector>
#include <stdio.h>

using namespace Kripke;

/**
  Perform full parallel sweep algorithm on subset of subdomains.
*/
void Kripke::SweepSolver (Kripke::Core::DataStore &data_store, std::vector<SdomId> subdomain_list, bool block_jacobi)
{
  KRIPKE_TIMER(data_store, SweepSolver);

  // Initialize plane data
  Kripke::Kernel::kConst(data_store.getVariable<Field_IPlane>("i_plane"), 0.0);
  Kripke::Kernel::kConst(data_store.getVariable<Field_JPlane>("j_plane"), 0.0);
  Kripke::Kernel::kConst(data_store.getVariable<Field_KPlane>("k_plane"), 0.0);

  // Create a new sweep communicator object
  ParallelComm *comm = NULL;
  if(block_jacobi){
    comm = new BlockJacobiComm(data_store);
  }
  else {
    comm = new SweepComm(data_store);
  }

  // Add all subdomains in our list
  for(size_t i = 0;i < subdomain_list.size();++ i){
//    Kripke::Core::Comm default_comm;
//    printf("SweepSolver: rank=%d, sdom=%d\n", (int)default_comm.rank(), (int)*subdomain_list[i]);
    SdomId sdom_id = subdomain_list[i];
    comm->addSubdomain(data_store, sdom_id);
  }

  auto &field_upwind = data_store.getVariable<Field_Adjacency>("upwind");

  /* Loop until we have finished all of our work */
  while(comm->workRemaining()) {
    std::vector<SdomId> sdom_ready;
    sdom_ready = comm->readySubdomains();

    // The subdomains of a ready list are mutually independent.  Each sweep
    // kernel only fills a fraction of the GPU (one block per group), so
    // launch the whole ready list concurrently on a pool of streams, then
    // complete them (markComplete does host copies and MPI sends).
    //
    // Boundary clears run on the default stream; the pooled streams wait on
    // an event recorded after them.  A device synchronize separates the
    // sweeps from markComplete and from the next ready list.
    for (auto ii = 0; ii < sdom_ready.size(); ++ii) {
      SdomId sdom_id = sdom_ready[ii];

      auto upwind = field_upwind.getView(sdom_id);

      // Clear boundary conditions
      if(upwind(Dimension{0}) == -1){
        Kripke::Kernel::kConst(data_store.getVariable<Field_IPlane>("i_plane"), sdom_id, 0.0);
      }
      if(upwind(Dimension{1}) == -1){
        Kripke::Kernel::kConst(data_store.getVariable<Field_JPlane>("j_plane"), sdom_id, 0.0);
      }
      if(upwind(Dimension{2}) == -1){
        Kripke::Kernel::kConst(data_store.getVariable<Field_KPlane>("k_plane"), sdom_id, 0.0);
      }
    }

#if defined(KRIPKE_USE_HIP)
    constexpr int num_sweep_streams = 16;  // camp's HIP stream pool size
    int const num_used = std::min<int>(num_sweep_streams, sdom_ready.size());
    if(num_used > 1){
      // CHAI moves a chunk host->device (asynchronously, on the default
      // stream) the first time a device pointer is requested after it was
      // last touched on the host: planes received by host MPI, and on first
      // use the quadrature/mesh fields generated on the host.  Do every move
      // the ready list's sweeps need now, then synchronize, so that no
      // pooled-stream sweep can race with a move or with the boundary clears.
      for (auto ii = 0; ii < sdom_ready.size(); ++ii) {
        SdomId sd = sdom_ready[ii];
        data_store.getVariable<Field_IPlane>("i_plane").getDeviceData(sd);
        data_store.getVariable<Field_JPlane>("j_plane").getDeviceData(sd);
        data_store.getVariable<Field_KPlane>("k_plane").getDeviceData(sd);
        data_store.getVariable<Field_Direction2Double>("quadrature/xcos").getDeviceData(sd);
        data_store.getVariable<Field_Direction2Double>("quadrature/ycos").getDeviceData(sd);
        data_store.getVariable<Field_Direction2Double>("quadrature/zcos").getDeviceData(sd);
        data_store.getVariable<Field_ZoneI2Double>("dx").getDeviceData(sd);
        data_store.getVariable<Field_ZoneJ2Double>("dy").getDeviceData(sd);
        data_store.getVariable<Field_ZoneK2Double>("dz").getDeviceData(sd);
        data_store.getVariable<Field_SigmaTZonal>("sigt_zonal").getDeviceData(sd);
        data_store.getVariable<Field_Flux>("psi").getDeviceData(sd);
        data_store.getVariable<Field_Flux>("rhs").getDeviceData(sd);
      }
      RAJA::synchronize<RAJA::hip_synchronize>();
    }
#endif

#if defined(KRIPKE_USE_HIP)
    // Subdomains of the ready list that share sizes and traversal direction
    // are swept together, several per launch (subdomain on block.z), which
    // fills the GPU beyond what the hardware queues allow concurrent
    // single-subdomain launches to.  Launches go round robin over the stream
    // pool; subdomains that cannot be batched are launched singly.
    std::vector<SdomId> pooled = sdom_ready;
    std::vector<std::vector<SdomId>> chunks;
    std::vector<RAJA::resources::HipEvent> chunk_done;
    if(num_used > 1){
      std::vector<SdomId> rest;
      Kripke::Kernel::sweepSubdomainsBatched(data_store, sdom_ready, rest,
                                             0, &chunks,
                                             num_sweep_streams, &chunk_done);
      pooled = rest;
    }

    std::vector<RAJA::resources::HipEvent> sweep_done;
    sweep_done.reserve(pooled.size());
    for (auto ii = 0; ii < pooled.size(); ++ii) {
      // Perform subdomain sweep (continuing the stream round robin)
      int const slot = (num_used > 1) ? (int)((chunks.size() + ii) % num_sweep_streams) : -1;
      Kripke::Kernel::sweepSubdomain(data_store, pooled[ii], slot);
      if(num_used > 1){
        sweep_done.push_back(RAJA::resources::Hip(slot).get_event());
      }
    }

    // Mark as complete (and do any communication).  Complete each launch's
    // subdomains as soon as that launch has finished, so their downwind
    // sends leave while the rest of the ready list still runs.
    for (size_t c = 0; c < chunks.size(); ++ c){
      chunk_done[c].wait();
      for (SdomId s : chunks[c]){
        comm->markComplete(s);
      }
    }
    for (auto ii = 0; ii < pooled.size(); ++ii) {
      if(num_used > 1){
        sweep_done[ii].wait();
      }
      comm->markComplete(pooled[ii]);
    }
#else
    for (auto ii = 0; ii < sdom_ready.size(); ++ii) {
      Kripke::Kernel::sweepSubdomain(data_store, sdom_ready[ii]);
    }
    for (auto ii = 0; ii < sdom_ready.size(); ++ii) {
      comm->markComplete(sdom_ready[ii]);
    }
#endif
  }

// async execution needs synchronization
#if defined(KRIPKE_USE_CUDA)
  RAJA::synchronize<RAJA::cuda_synchronize>();
#elif defined(KRIPKE_USE_HIP)
  RAJA::synchronize<RAJA::hip_synchronize>();
#endif

  delete comm;

//  printf("\nAfter sweep psi:\n");
//  data_store.getVariable<Field_Flux>("psi").dump();

}


