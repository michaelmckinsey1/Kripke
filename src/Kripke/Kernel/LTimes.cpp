//
// Copyright (c) 2014-26, Lawrence Livermore National Security, LLC
// and Kripke project contributors. See the Kripke/COPYRIGHT file for details.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//

#include <Kripke.h>
#include <Kripke/Arch/LTimes.h>
#include <Kripke/Core/VarLayout.h>
#include <Kripke/Kernel.h>
#include <Kripke/Timing.h>
#include <Kripke/VarTypes.h>
#include <Kripke/Core/MemoryManager.h>
#include <map>
#include <type_traits>
#include <vector>

#include<utility>

using namespace Kripke;
using namespace Kripke::Core;


struct LTimesSdom {

  static const std::string KernelName;

  template<typename AL>
  RAJA_INLINE
  void operator()(AL al, 
                  Kripke::SdomId sdom_id,
                  Set const       &set_dir,
                  Set const       &set_group,
                  Set const       &set_zone,
                  Set const       &set_moment,
                  Field_Flux      &field_psi,
                  Field_Moments   &field_phi,
                  Field_Ell       &field_ell) const
  {

    using ExecPolicy = typename Kripke::Arch::Policy_LTimes<AL>::ExecPolicy;

    auto sdom_al = getSdomAL(al, sdom_id);
 
    // Get dimensioning
    int num_directions = set_dir.size(sdom_id);
    int num_groups =     set_group.size(sdom_id);
    int num_moments =    set_moment.size(sdom_id);
    int num_zones =      set_zone.size(sdom_id);

    // Get pointers
    auto psi = sdom_al.getView(field_psi);
    auto phi = sdom_al.getView(field_phi);
    auto ell = sdom_al.getView(field_ell);

    // Compute:  phi =  ell * psi
    RAJA::kernel<ExecPolicy>(
        camp::make_tuple(
            RAJA::TypedRangeSegment<Moment>(0, num_moments),
            RAJA::TypedRangeSegment<Direction>(0, num_directions),
            RAJA::TypedRangeSegment<Group>(0, num_groups),
            RAJA::TypedRangeSegment<Zone>(0, num_zones) ),
        KRIPKE_LAMBDA (Moment nm, Direction d, Group g, Zone z) {

           phi(nm,g,z) += ell(nm, d) * psi(d, g, z);

        }
    );


  }

};

const std::string LTimesSdom::KernelName = "LTimes";







#if defined(KRIPKE_USE_HIP) && defined(KRIPKE_USE_UMPIRE)
namespace {

/*
 * HIP/GDZ LTimes fused over the direction-set subdomains that share a phi
 * chunk.  The per-subdomain version re-reads and re-writes all of phi once per
 * direction set; here each thread owns one phi(nm,g,z) for the whole sum.
 * Contributions are added in exactly the original order (psi work-list order,
 * then directions), so the result is bitwise identical.
 *
 * Returns false (caller falls back) if the subdomains of a phi chunk do not
 * all have the same dimensions.
 */
bool ltimesFusedHipGDZ(Set const &set_dir, Set const &set_group,
                       Set const &set_zone, Set const &set_moment,
                       Field_Flux &field_psi, Field_Moments &field_phi,
                       Field_Ell &field_ell)
{
  using AL = ArchLayoutT<ArchT_HIP, LayoutT_GDZ>;

  // Group psi subdomains by the phi chunk they accumulate into, keeping
  // work-list order within each group.
  std::vector<double *> phi_keys;
  std::vector<std::vector<Kripke::SdomId>> groups;
  {
    std::map<double *, size_t> key_to_group;
    for (Kripke::SdomId sdom_id : field_psi.getWorkList()){
      double *key = field_phi.getDeviceData(sdom_id);
      auto it = key_to_group.find(key);
      if(it == key_to_group.end()){
        key_to_group[key] = groups.size();
        phi_keys.push_back(key);
        groups.emplace_back();
        it = key_to_group.find(key);
      }
      groups[it->second].push_back(sdom_id);
    }
  }

  // Validate dimensions before launching anything.
  for(auto const &sdoms : groups){
    Kripke::SdomId s0 = sdoms[0];
    for(Kripke::SdomId s : sdoms){
      if(set_dir.size(s) != set_dir.size(s0) ||
         set_group.size(s) != set_group.size(s0) ||
         set_zone.size(s) != set_zone.size(s0) ||
         set_moment.size(s) != set_moment.size(s0)){
        return false;
      }
    }
  }

  // Device-resident pointer tables (psi, ell per subdomain), cached across
  // calls and only re-uploaded when a pointer changes.
  static std::vector<double const *> host_table;
  static double const **dev_table = nullptr;
  static size_t dev_table_len = 0;

  std::vector<double const *> table;
  for(auto const &sdoms : groups){
    for(Kripke::SdomId s : sdoms){ table.push_back(field_psi.getDeviceData(s)); }
    for(Kripke::SdomId s : sdoms){ table.push_back(field_ell.getDeviceData(s)); }
  }
  if(table.size() > dev_table_len){
    auto alloc = Kripke::Core::MemoryManager::getDeviceAllocator();
    if(dev_table != nullptr){
      RAJA::synchronize<RAJA::hip_synchronize>();
      alloc.deallocate(dev_table);
    }
    dev_table = static_cast<double const **>(alloc.allocate(table.size()*sizeof(double*)));
    dev_table_len = table.size();
    host_table.clear();
  }
  if(table != host_table){
    RAJA::synchronize<RAJA::hip_synchronize>();
    // table lives in unregistered host memory, which Umpire's copy rejects.
    // Copy on the stream the kernels below run on (camp's default stream,
    // not the HIP null stream) so the table is in place before they read it.
    hipStream_t stream = RAJA::resources::Hip::get_default().get_stream();
    if(hipMemcpyAsync(dev_table, table.data(), table.size()*sizeof(double*),
                      hipMemcpyHostToDevice, stream) != hipSuccess ||
       hipStreamSynchronize(stream) != hipSuccess){
      KRIPKE_ABORT("LTimes: copy of pointer table failed\n");
    }
    host_table = table;
  }

  using namespace Kripke::Arch;
  using ExecPolicy =
    KernelPolicy<
      RAJA::statement::HipKernelFixed<256,
        For<1, RAJA::hip_block_z_loop, // group
          For<0, RAJA::hip_block_y_loop, // moment
            For<2, RAJA::hip_global_size_x_direct<256>, // zone
              Lambda<0>
            >
          >
        >
      >
    >;

  size_t offset = 0;
  for(size_t gi = 0; gi < groups.size(); ++ gi){
    auto const &sdoms = groups[gi];
    Kripke::SdomId s0 = sdoms[0];
    auto sdom_al = getSdomAL(AL{}, s0);

    int num_directions = set_dir.size(s0);
    int num_groups =     set_group.size(s0);
    int num_moments =    set_moment.size(s0);
    int num_zones =      set_zone.size(s0);
    int num_sdoms =      sdoms.size();

    // Views of the first subdomain give the (shared) layouts; the data
    // pointer is re-targeted per subdomain on the device.
    auto psi0 = sdom_al.getView(field_psi);
    auto ell0 = sdom_al.getView(field_ell);
    auto phi  = sdom_al.getView(field_phi);
    double const * const *psi_ptrs = dev_table + offset;
    double const * const *ell_ptrs = dev_table + offset + num_sdoms;
    offset += 2*num_sdoms;

    RAJA::kernel<ExecPolicy>(
        camp::make_tuple(
            RAJA::TypedRangeSegment<Moment>(0, num_moments),
            RAJA::TypedRangeSegment<Group>(0, num_groups),
            RAJA::TypedRangeSegment<Zone>(0, num_zones) ),
        KRIPKE_LAMBDA (Moment nm, Group g, Zone z) {
          double result = phi(nm, g, z);
          for(int s = 0; s < num_sdoms; ++ s){
            auto psi = psi0;
            auto ell = ell0;
            psi.set_data(const_cast<double *>(psi_ptrs[s]));
            ell.set_data(const_cast<double *>(ell_ptrs[s]));
            for(Direction d{0}; d < num_directions; ++ d){
              result += ell(nm, d) * psi(d, g, z);
            }
          }
          phi(nm, g, z) = result;
        }
    );
  }
  return true;
}

} // namespace
#endif

void Kripke::Kernel::LTimes(Kripke::Core::DataStore &data_store)
{
  KRIPKE_TIMER(data_store, LTimes);

  ArchLayoutV al_v = data_store.getVariable<ArchLayout>("al").al_v;

  Set const &set_dir    = data_store.getVariable<Set>("Set/Direction");
  Set const &set_group  = data_store.getVariable<Set>("Set/Group");
  Set const &set_zone   = data_store.getVariable<Set>("Set/Zone");
  Set const &set_moment = data_store.getVariable<Set>("Set/Moment");

  auto &field_psi =       data_store.getVariable<Field_Flux>("psi");
  auto &field_phi =       data_store.getVariable<Field_Moments>("phi");
  auto &field_ell =       data_store.getVariable<Field_Ell>("ell");

#if defined(KRIPKE_USE_HIP) && defined(KRIPKE_USE_UMPIRE)
  if(al_v.arch_v == ArchV_HIP && al_v.layout_v == LayoutV_GDZ &&
     ltimesFusedHipGDZ(set_dir, set_group, set_zone, set_moment,
                       field_psi, field_phi, field_ell)){
    return;
  }
#endif

  // Loop over Subdomains
  for (Kripke::SdomId sdom_id : field_psi.getWorkList()){


    Kripke::dispatch(al_v, LTimesSdom{}, sdom_id,
                     set_dir, set_group, set_zone, set_moment,
                     field_psi, field_phi, field_ell);


  }

}


