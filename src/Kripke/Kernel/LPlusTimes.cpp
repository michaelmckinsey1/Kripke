//
// Copyright (c) 2014-26, Lawrence Livermore National Security, LLC
// and Kripke project contributors. See the Kripke/COPYRIGHT file for details.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//

#include <Kripke.h>
#include <Kripke/Arch/LPlusTimes.h>
#include <Kripke/Kernel.h>
#include <Kripke/Timing.h>
#include <Kripke/VarTypes.h>
#include <Kripke/Core/MemoryManager.h>
#include <map>
#include <vector>

using namespace Kripke;
using namespace Kripke::Core;

struct LPlusTimesSdom {

  static const std::string KernelName;

  template<typename AL>
  void operator()(AL al, 
                  Kripke::SdomId sdom_id,
                  Set const       &set_dir,
                  Set const       &set_group,
                  Set const       &set_zone,
                  Set const       &set_moment,
                  Field_Moments   &field_phi_out,
                  Field_Flux      &field_rhs,
                  Field_EllPlus   &field_ell_plus) const
  {
    
    using ExecPolicy = typename Kripke::Arch::Policy_LPlusTimes<AL>::ExecPolicy;

    auto sdom_al = getSdomAL(al, sdom_id);

    // Get dimensioning
    int num_directions = set_dir.size(sdom_id);
    int num_groups =     set_group.size(sdom_id);
    int num_moments =    set_moment.size(sdom_id);
    int num_zones =      set_zone.size(sdom_id);

    // Get views
    auto phi_out  = sdom_al.getView(field_phi_out);
    auto rhs      = sdom_al.getView(field_rhs);
    auto ell_plus = sdom_al.getView(field_ell_plus); 

    // Compute:  rhs =  ell_plus * phi_out
    RAJA::kernel<ExecPolicy>(
        camp::make_tuple(
            RAJA::TypedRangeSegment<Direction>(0, num_directions),
            RAJA::TypedRangeSegment<Moment>(0, num_moments),
            RAJA::TypedRangeSegment<Group>(0, num_groups),
            RAJA::TypedRangeSegment<Zone>(0, num_zones) ),
        KRIPKE_LAMBDA (Direction d, Moment nm, Group g, Zone z) {

            rhs(d,g,z) += ell_plus(d, nm) * phi_out(nm, g, z);

        }
    );
  }

};

const std::string LPlusTimesSdom::KernelName =  "LPlusTimes";



#if defined(KRIPKE_USE_HIP)
namespace {

/*
 * HIP/GDZ LPlusTimes fused over the direction-set subdomains that read the
 * same phi_out chunk.  The per-subdomain version re-reads all of phi_out
 * (moments x groups x zones) once per direction set.  Here each thread owns a
 * (group, zone), loads its phi_out moments into registers once, and produces
 * rhs(d,g,z) for every direction of every subdomain.  Each rhs element still
 * receives its moment contributions in the original order (nm ascending,
 * starting from the current rhs value), so results are bitwise identical.
 *
 * Returns false (caller falls back) if a chunk's subdomains differ in size or
 * there are more moments than the register buffer holds.
 */
constexpr int kMaxFusedMoments = 64;

bool lplusTimesFusedHipGDZ(Set const &set_dir, Set const &set_group,
                           Set const &set_zone, Set const &set_moment,
                           Field_Moments &field_phi_out, Field_Flux &field_rhs,
                           Field_EllPlus &field_ell_plus)
{
  using AL = ArchLayoutT<ArchT_HIP, LayoutT_GDZ>;

  std::vector<std::vector<Kripke::SdomId>> groups;
  {
    std::map<double *, size_t> key_to_group;
    for (Kripke::SdomId sdom_id : field_rhs.getWorkList()){
      double *key = field_phi_out.getDeviceData(sdom_id);
      auto it = key_to_group.find(key);
      if(it == key_to_group.end()){
        it = key_to_group.emplace(key, groups.size()).first;
        groups.emplace_back();
      }
      groups[it->second].push_back(sdom_id);
    }
  }

  for(auto const &sdoms : groups){
    Kripke::SdomId s0 = sdoms[0];
    if((int)set_moment.size(s0) > kMaxFusedMoments){ return false; }
    for(Kripke::SdomId s : sdoms){
      if(set_dir.size(s) != set_dir.size(s0) ||
         set_group.size(s) != set_group.size(s0) ||
         set_zone.size(s) != set_zone.size(s0) ||
         set_moment.size(s) != set_moment.size(s0)){
        return false;
      }
    }
  }

  // Device-resident pointer table (rhs, ell_plus per subdomain), cached and
  // re-uploaded only when it changes.
  static std::vector<double *> host_table;
  static double **dev_table = nullptr;
  static size_t dev_table_len = 0;

  std::vector<double *> table;
  for(auto const &sdoms : groups){
    for(Kripke::SdomId s : sdoms){ table.push_back(field_rhs.getDeviceData(s)); }
    for(Kripke::SdomId s : sdoms){ table.push_back(field_ell_plus.getDeviceData(s)); }
  }
  hipStream_t stream = RAJA::resources::Hip::get_default().get_stream();
  if(table.size() > dev_table_len){
    auto alloc = Kripke::Core::MemoryManager::getDeviceAllocator();
    if(dev_table != nullptr){
      RAJA::synchronize<RAJA::hip_synchronize>();
      alloc.deallocate(dev_table);
    }
    dev_table = static_cast<double **>(alloc.allocate(table.size()*sizeof(double*)));
    dev_table_len = table.size();
    host_table.clear();
  }
  if(table != host_table){
    // Copy on the kernels' stream (camp default, not the HIP null stream).
    if(hipMemcpyAsync(dev_table, table.data(), table.size()*sizeof(double*),
                      hipMemcpyHostToDevice, stream) != hipSuccess ||
       hipStreamSynchronize(stream) != hipSuccess){
      KRIPKE_ABORT("LPlusTimes: copy of pointer table failed\n");
    }
    host_table = table;
  }

  using namespace Kripke::Arch;
  using ExecPolicy =
    KernelPolicy<
      RAJA::statement::HipKernelFixed<256,
        For<0, RAJA::hip_block_y_loop, // group
          For<1, RAJA::hip_global_size_x_direct<256>, // zone
            Lambda<0>
          >
        >
      >
    >;

  size_t offset = 0;
  for(auto const &sdoms : groups){
    Kripke::SdomId s0 = sdoms[0];
    auto sdom_al = getSdomAL(AL{}, s0);

    int num_directions = set_dir.size(s0);
    int num_groups =     set_group.size(s0);
    int num_moments =    set_moment.size(s0);
    int num_zones =      set_zone.size(s0);
    int num_sdoms =      sdoms.size();

    auto phi_out  = sdom_al.getView(field_phi_out);
    auto rhs0     = sdom_al.getView(field_rhs);
    auto ell0     = sdom_al.getView(field_ell_plus);
    double * const *rhs_ptrs = dev_table + offset;
    double * const *ell_ptrs = dev_table + offset + num_sdoms;
    offset += 2*num_sdoms;

    RAJA::kernel<ExecPolicy>(
        camp::make_tuple(
            RAJA::TypedRangeSegment<Group>(0, num_groups),
            RAJA::TypedRangeSegment<Zone>(0, num_zones) ),
        KRIPKE_LAMBDA (Group g, Zone z) {
          double phi_nm[kMaxFusedMoments];
          for(Moment nm{0}; nm < num_moments; ++ nm){
            phi_nm[*nm] = phi_out(nm, g, z);
          }
          for(int s = 0; s < num_sdoms; ++ s){
            auto rhs = rhs0;
            auto ell_plus = ell0;
            rhs.set_data(rhs_ptrs[s]);
            ell_plus.set_data(ell_ptrs[s]);
            for(Direction d{0}; d < num_directions; ++ d){
              double result = rhs(d, g, z);
              // Unrolled so the independent loads issue ahead of the
              // (in-order) FMA chain instead of one memory latency per term.
#pragma unroll 8
              for(Moment nm{0}; nm < num_moments; ++ nm){
                result += ell_plus(d, nm) * phi_nm[*nm];
              }
              rhs(d, g, z) = result;
            }
          }
        }
    );
  }
  return true;
}

} // namespace
#endif

void Kripke::Kernel::LPlusTimes(Kripke::Core::DataStore &data_store)
{
  KRIPKE_TIMER(data_store, LPlusTimes);

  Set const &set_dir    = data_store.getVariable<Set>("Set/Direction");
  Set const &set_group  = data_store.getVariable<Set>("Set/Group");
  Set const &set_zone   = data_store.getVariable<Set>("Set/Zone");
  Set const &set_moment = data_store.getVariable<Set>("Set/Moment");

  auto &field_phi_out =   data_store.getVariable<Field_Moments>("phi_out");
  auto &field_rhs =       data_store.getVariable<Field_Flux>("rhs");
  auto &field_ell_plus =  data_store.getVariable<Field_EllPlus>("ell_plus");

  ArchLayoutV al_v = data_store.getVariable<ArchLayout>("al").al_v;

#if defined(KRIPKE_USE_HIP)
  if(al_v.arch_v == ArchV_HIP && al_v.layout_v == LayoutV_GDZ &&
     lplusTimesFusedHipGDZ(set_dir, set_group, set_zone, set_moment,
                           field_phi_out, field_rhs, field_ell_plus)){
    return;
  }
#endif

  // Loop over Subdomains
  for (Kripke::SdomId sdom_id : field_rhs.getWorkList()){

    Kripke::dispatch(al_v, LPlusTimesSdom{}, sdom_id,
                     set_dir, set_group, set_zone, set_moment,
                     field_phi_out, field_rhs, field_ell_plus);

  }

}
