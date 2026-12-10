//
// Copyright (c) 2014-26, Lawrence Livermore National Security, LLC
// and Kripke project contributors. See the Kripke/COPYRIGHT file for details.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//

#include <Kripke/Kernel.h>

#include <Kripke.h>
#include <Kripke/Arch/SweepSubdomains.h>
#include <Kripke/Timing.h>
#include <Kripke/VarTypes.h>
#include <type_traits>
#include <Kripke/Core/MemoryManager.h>
#include <map>
#include <tuple>
#include <vector>

using namespace Kripke;
using namespace Kripke::Core;



struct SweepSdom {

  static const std::string KernelName;

  template<typename AL>
  RAJA_INLINE
  void operator()(AL al, Kripke::Core::DataStore &data_store,
                  Kripke::SdomId              sdom_id,
                  int                         stream_slot) const
  {

    using ExecPolicy = typename Kripke::Arch::Policy_SweepSubdomains<AL>::ExecPolicy;
  
    auto sdom_al = getSdomAL(al, sdom_id);

    int num_directions = data_store.getVariable<Set>("Set/Direction").size(sdom_id);
    int num_groups = data_store.getVariable<Set>("Set/Group").size(sdom_id);
    int local_imax = data_store.getVariable<Set>("Set/ZoneI").size(sdom_id);
    int local_jmax = data_store.getVariable<Set>("Set/ZoneJ").size(sdom_id);
    int local_kmax = data_store.getVariable<Set>("Set/ZoneK").size(sdom_id);

    auto xcos = sdom_al.getView(data_store.getVariable<Field_Direction2Double>("quadrature/xcos"));
    auto ycos = sdom_al.getView(data_store.getVariable<Field_Direction2Double>("quadrature/ycos"));
    auto zcos = sdom_al.getView(data_store.getVariable<Field_Direction2Double>("quadrature/zcos"));
    auto view_id = data_store.getVariable<Field_Direction2Int>("quadrature/id").getView(sdom_id);
    auto view_jd = data_store.getVariable<Field_Direction2Int>("quadrature/jd").getView(sdom_id);
    auto view_kd = data_store.getVariable<Field_Direction2Int>("quadrature/kd").getView(sdom_id);

    auto dx = sdom_al.getView(data_store.getVariable<Field_ZoneI2Double>("dx"));
    auto dy = sdom_al.getView(data_store.getVariable<Field_ZoneJ2Double>("dy"));
    auto dz = sdom_al.getView(data_store.getVariable<Field_ZoneK2Double>("dz"));

    auto sigt = sdom_al.getView(data_store.getVariable<Kripke::Field_SigmaTZonal>("sigt_zonal"));
    auto psi = sdom_al.getView(data_store.getVariable<Kripke::Field_Flux>("psi"));
    auto rhs = sdom_al.getView(data_store.getVariable<Kripke::Field_Flux>("rhs"));

    auto psi_lf = sdom_al.getView(data_store.getVariable<Field_IPlane>("i_plane"));
    auto psi_fr = sdom_al.getView(data_store.getVariable<Field_JPlane>("j_plane"));
    auto psi_bo = sdom_al.getView(data_store.getVariable<Field_KPlane>("k_plane"));

    // Assumption: all directions in this sdom have same mesh traversal

    Direction d0{0};
    int id = view_id(d0);
    int jd = view_jd(d0);
    int kd = view_kd(d0);

    ZoneI start_i((id>0) ? 0 : local_imax-1);
    ZoneJ start_j((jd>0) ? 0 : local_jmax-1);
    ZoneK start_k((kd>0) ? 0 : local_kmax-1);

    ZoneI end_i((id>0) ? local_imax : -1);
    ZoneJ end_j((jd>0) ? local_jmax : -1);
    ZoneK end_k((kd>0) ? local_kmax : -1);

    auto zone_layout = data_store.getVariable<ProductSet<3>>("Set/Zone").getLayout(sdom_id);

    auto segments = camp::make_tuple(
            RAJA::TypedRangeSegment<Direction>(0, num_directions),
            RAJA::TypedRangeSegment<Group>(0, num_groups),
            RAJA::TypedRangeStrideSegment<ZoneK>(*start_k, *end_k, kd),
            RAJA::TypedRangeStrideSegment<ZoneJ>(*start_j, *end_j, jd),
            RAJA::TypedRangeStrideSegment<ZoneI>(*start_i, *end_i, id));

    auto body = KRIPKE_LAMBDA (Direction d, Group g, ZoneK k, ZoneJ j, ZoneI i) {

            double xcos_dxi = 2.0 * xcos(d) / dx(i);
            double ycos_dyj = 2.0 * ycos(d) / dy(j);
            double zcos_dzk = 2.0 * zcos(d) / dz(k);

            Zone z(zone_layout(*k, *j, *i));

            /* Calculate new zonal flux */
            double psi_d_g_z = (rhs(d,g,z)
                + psi_lf(d, g, j, k) * xcos_dxi
                + psi_fr(d, g, i, k) * ycos_dyj
                + psi_bo(d, g, i, j) * zcos_dzk)
                / (xcos_dxi + ycos_dyj + zcos_dzk + sigt(g, z));

            psi(d, g, z) = psi_d_g_z;

            /* Apply diamond-difference relationships */
            psi_lf(d, g, j, k) = 2.0 * psi_d_g_z - psi_lf(d, g, j, k);
            psi_fr(d, g, i, k) = 2.0 * psi_d_g_z - psi_fr(d, g, i, k);
            psi_bo(d, g, i, j) = 2.0 * psi_d_g_z - psi_bo(d, g, i, j);

        };

#if defined(KRIPKE_USE_HIP)
    if constexpr(std::is_same<typename AL::arch_t, ArchT_HIP>::value){
      if(stream_slot >= 0){
        RAJA::kernel_resource<ExecPolicy>(segments,
            RAJA::resources::Hip(stream_slot), body);
        return;
      }
    }
#endif
    (void)stream_slot;
    RAJA::kernel<ExecPolicy>(segments, body);
  }
};

const std::string SweepSdom::KernelName = "sweepSubdomain";

void Kripke::Kernel::sweepSubdomain(Kripke::Core::DataStore &data_store,
    Kripke::SdomId sdom_id, int stream_slot)
{
  KRIPKE_TIMER(data_store, SweepSubdomain);

  ArchLayoutV al_v = data_store.getVariable<ArchLayout>("al").al_v;

  Kripke::dispatch(al_v, SweepSdom{}, data_store, sdom_id, stream_slot);

}


#if defined(KRIPKE_USE_HIP)
namespace {

// Per-subdomain device pointers consumed by the batched sweep kernel.
enum SweepPtr {
  SP_XCOS, SP_YCOS, SP_ZCOS, SP_DX, SP_DY, SP_DZ, SP_SIGT,
  SP_PSI, SP_RHS, SP_IPLANE, SP_JPLANE, SP_KPLANE, SP_NUM
};

/*
 * Sweep one batch of subdomains that share sizes, layouts and traversal
 * direction, with the subdomain index on block.z.  Each subdomain's views are
 * re-targeted to its own chunks; per-zone arithmetic and the order of zones
 * within a subdomain are exactly those of SweepSdom.
 */
void sweepBatchHipGDZ(Kripke::Core::DataStore &data_store,
                      std::vector<Kripke::SdomId> const &batch,
                      double * const *dev_ptrs,
                      RAJA::resources::Hip res)
{
  using AL = ArchLayoutT<ArchT_HIP, LayoutT_GDZ>;
  using namespace Kripke::Arch;

  Kripke::SdomId sdom_id = batch[0];
  auto sdom_al = getSdomAL(AL{}, sdom_id);

  int num_sdoms = batch.size();
  int num_directions = data_store.getVariable<Set>("Set/Direction").size(sdom_id);
  int num_groups = data_store.getVariable<Set>("Set/Group").size(sdom_id);
  int local_imax = data_store.getVariable<Set>("Set/ZoneI").size(sdom_id);
  int local_jmax = data_store.getVariable<Set>("Set/ZoneJ").size(sdom_id);
  int local_kmax = data_store.getVariable<Set>("Set/ZoneK").size(sdom_id);

  // Views of the first subdomain provide the (shared) layouts.
  auto xcos0 = sdom_al.getView(data_store.getVariable<Field_Direction2Double>("quadrature/xcos"));
  auto ycos0 = sdom_al.getView(data_store.getVariable<Field_Direction2Double>("quadrature/ycos"));
  auto zcos0 = sdom_al.getView(data_store.getVariable<Field_Direction2Double>("quadrature/zcos"));
  auto view_id = data_store.getVariable<Field_Direction2Int>("quadrature/id").getView(sdom_id);
  auto view_jd = data_store.getVariable<Field_Direction2Int>("quadrature/jd").getView(sdom_id);
  auto view_kd = data_store.getVariable<Field_Direction2Int>("quadrature/kd").getView(sdom_id);
  auto dx0 = sdom_al.getView(data_store.getVariable<Field_ZoneI2Double>("dx"));
  auto dy0 = sdom_al.getView(data_store.getVariable<Field_ZoneJ2Double>("dy"));
  auto dz0 = sdom_al.getView(data_store.getVariable<Field_ZoneK2Double>("dz"));
  auto sigt0 = sdom_al.getView(data_store.getVariable<Kripke::Field_SigmaTZonal>("sigt_zonal"));
  auto psi0 = sdom_al.getView(data_store.getVariable<Kripke::Field_Flux>("psi"));
  auto rhs0 = sdom_al.getView(data_store.getVariable<Kripke::Field_Flux>("rhs"));
  auto psi_lf0 = sdom_al.getView(data_store.getVariable<Field_IPlane>("i_plane"));
  auto psi_fr0 = sdom_al.getView(data_store.getVariable<Field_JPlane>("j_plane"));
  auto psi_bo0 = sdom_al.getView(data_store.getVariable<Field_KPlane>("k_plane"));

  Direction d0{0};
  int id = view_id(d0);
  int jd = view_jd(d0);
  int kd = view_kd(d0);

  ZoneI start_i((id>0) ? 0 : local_imax-1);
  ZoneJ start_j((jd>0) ? 0 : local_jmax-1);
  ZoneK start_k((kd>0) ? 0 : local_kmax-1);
  ZoneI end_i((id>0) ? local_imax : -1);
  ZoneJ end_j((jd>0) ? local_jmax : -1);
  ZoneK end_k((kd>0) ? local_kmax : -1);

  auto zone_layout = data_store.getVariable<ProductSet<3>>("Set/Zone").getLayout(sdom_id);

  // Same mapping as Policy_SweepSubdomains<HIP, GDZ>, plus the subdomain
  // index on block.z.
  using ExecPolicy =
    KernelPolicy<
      HipKernelAsync<
        For<5, hip_block_z_loop,   // subdomain within the batch
          For<0, hip_block_x_loop,
            For<1, hip_block_y_loop,
              For<3, hip_thread_syncable_y_loop,
                For<4, hip_thread_syncable_x_loop,
                  Hyperplane<
                    2, seq_exec, ArgList<3, 4>,
                    Lambda<0>,
                    HipSyncThreads
                  >
                >
              >
            >
          >
        >
      >
    >;

  RAJA::kernel_resource<ExecPolicy>(
      camp::make_tuple(
          RAJA::TypedRangeSegment<Direction>(0, num_directions),
          RAJA::TypedRangeSegment<Group>(0, num_groups),
          RAJA::TypedRangeStrideSegment<ZoneK>(*start_k, *end_k, kd),
          RAJA::TypedRangeStrideSegment<ZoneJ>(*start_j, *end_j, jd),
          RAJA::TypedRangeStrideSegment<ZoneI>(*start_i, *end_i, id),
          RAJA::RangeSegment(0, num_sdoms)),
      res,
      KRIPKE_LAMBDA (Direction d, Group g, ZoneK k, ZoneJ j, ZoneI i, RAJA::Index_type s) {
          double * const *p = dev_ptrs + s*SP_NUM;
          auto xcos = xcos0;   xcos.set_data(p[SP_XCOS]);
          auto ycos = ycos0;   ycos.set_data(p[SP_YCOS]);
          auto zcos = zcos0;   zcos.set_data(p[SP_ZCOS]);
          auto dx = dx0;       dx.set_data(p[SP_DX]);
          auto dy = dy0;       dy.set_data(p[SP_DY]);
          auto dz = dz0;       dz.set_data(p[SP_DZ]);
          auto sigt = sigt0;   sigt.set_data(p[SP_SIGT]);
          auto psi = psi0;     psi.set_data(p[SP_PSI]);
          auto rhs = rhs0;     rhs.set_data(p[SP_RHS]);
          auto psi_lf = psi_lf0; psi_lf.set_data(p[SP_IPLANE]);
          auto psi_fr = psi_fr0; psi_fr.set_data(p[SP_JPLANE]);
          auto psi_bo = psi_bo0; psi_bo.set_data(p[SP_KPLANE]);

          double xcos_dxi = 2.0 * xcos(d) / dx(i);
          double ycos_dyj = 2.0 * ycos(d) / dy(j);
          double zcos_dzk = 2.0 * zcos(d) / dz(k);

          Zone z(zone_layout(*k, *j, *i));

          /* Calculate new zonal flux */
          double psi_d_g_z = (rhs(d,g,z)
              + psi_lf(d, g, j, k) * xcos_dxi
              + psi_fr(d, g, i, k) * ycos_dyj
              + psi_bo(d, g, i, j) * zcos_dzk)
              / (xcos_dxi + ycos_dyj + zcos_dzk + sigt(g, z));

          psi(d, g, z) = psi_d_g_z;

          /* Apply diamond-difference relationships */
          psi_lf(d, g, j, k) = 2.0 * psi_d_g_z - psi_lf(d, g, j, k);
          psi_fr(d, g, i, k) = 2.0 * psi_d_g_z - psi_fr(d, g, i, k);
          psi_bo(d, g, i, j) = 2.0 * psi_d_g_z - psi_bo(d, g, i, j);
      }
  );
}

} // namespace
#endif

int Kripke::Kernel::sweepSubdomainsBatched(Kripke::Core::DataStore &data_store,
    std::vector<Kripke::SdomId> const &sdoms,
    std::vector<Kripke::SdomId> &rest,
    int max_batch,
    std::vector<std::vector<Kripke::SdomId>> *launched,
    int num_streams,
    std::vector<RAJA::resources::HipEvent> *done)
{
  rest.clear();
  if(launched){ launched->clear(); }
#if defined(KRIPKE_USE_HIP)
  ArchLayoutV al_v = data_store.getVariable<ArchLayout>("al").al_v;
  if(al_v.arch_v != ArchV_HIP || al_v.layout_v != LayoutV_GDZ){
    rest = sdoms;
    return 0;
  }
  KRIPKE_TIMER(data_store, SweepSubdomain);

  auto &set_dir = data_store.getVariable<Set>("Set/Direction");
  auto &set_group = data_store.getVariable<Set>("Set/Group");
  auto &set_i = data_store.getVariable<Set>("Set/ZoneI");
  auto &set_j = data_store.getVariable<Set>("Set/ZoneJ");
  auto &set_k = data_store.getVariable<Set>("Set/ZoneK");
  auto &f_id = data_store.getVariable<Field_Direction2Int>("quadrature/id");
  auto &f_jd = data_store.getVariable<Field_Direction2Int>("quadrature/jd");
  auto &f_kd = data_store.getVariable<Field_Direction2Int>("quadrature/kd");

  // Batch key: everything that fixes the views' layouts and the traversal.
  using Key = std::tuple<int,int,int,int,int,int,int,int>;
  std::map<Key, std::vector<Kripke::SdomId>> batches;
  std::vector<Key> order;
  for(Kripke::SdomId s : sdoms){
    Direction d0{0};
    Key key{(int)set_dir.size(s), (int)set_group.size(s),
            (int)set_i.size(s), (int)set_j.size(s), (int)set_k.size(s),
            f_id.getView(s)(d0), f_jd.getView(s)(d0), f_kd.getView(s)(d0)};
    auto it = batches.find(key);
    if(it == batches.end()){
      order.push_back(key);
      it = batches.emplace(key, std::vector<Kripke::SdomId>{}).first;
    }
    it->second.push_back(s);
  }

  // Pointer table for every subdomain of the list (one upload per call).
  // The caller synchronizes the device between ready lists, so the table is
  // never overwritten while a kernel reads it.
  std::vector<double *> table;
  std::vector<std::vector<Kripke::SdomId>> launch;
  for(Key const &key : order){
    auto const &all = batches[key];
    if(all.size() < 2){
      rest.push_back(all[0]);
      continue;
    }
    // Split into launches (ready-list order), so earlier subdomains can be
    // completed while later ones run.  By default spread the group over the
    // stream pool: ceil(size / num_streams) subdomains per launch.
    size_t step = all.size();
    if(max_batch > 0){
      step = (size_t)max_batch;
    }
    else if(num_streams > 0){
      step = (all.size() + num_streams - 1) / num_streams;
    }
    for(size_t b0 = 0; b0 < all.size(); b0 += step){
      launch.emplace_back(all.begin()+b0, all.begin()+std::min(all.size(), b0+step));
    }
  }
  for(auto const &b : launch){
    for(Kripke::SdomId s : b){
      table.push_back(data_store.getVariable<Field_Direction2Double>("quadrature/xcos").getDeviceData(s));
      table.push_back(data_store.getVariable<Field_Direction2Double>("quadrature/ycos").getDeviceData(s));
      table.push_back(data_store.getVariable<Field_Direction2Double>("quadrature/zcos").getDeviceData(s));
      table.push_back(data_store.getVariable<Field_ZoneI2Double>("dx").getDeviceData(s));
      table.push_back(data_store.getVariable<Field_ZoneJ2Double>("dy").getDeviceData(s));
      table.push_back(data_store.getVariable<Field_ZoneK2Double>("dz").getDeviceData(s));
      table.push_back(data_store.getVariable<Kripke::Field_SigmaTZonal>("sigt_zonal").getDeviceData(s));
      table.push_back(data_store.getVariable<Kripke::Field_Flux>("psi").getDeviceData(s));
      table.push_back(data_store.getVariable<Kripke::Field_Flux>("rhs").getDeviceData(s));
      table.push_back(data_store.getVariable<Field_IPlane>("i_plane").getDeviceData(s));
      table.push_back(data_store.getVariable<Field_JPlane>("j_plane").getDeviceData(s));
      table.push_back(data_store.getVariable<Field_KPlane>("k_plane").getDeviceData(s));
    }
  }
  if(launch.empty()){
    return 0;
  }

  static double **dev_table = nullptr;
  static size_t dev_table_len = 0;
  hipStream_t stream = RAJA::resources::Hip::get_default().get_stream();
  if(table.size() > dev_table_len){
    auto alloc = Kripke::Core::MemoryManager::getDeviceAllocator();
    if(dev_table != nullptr){
      RAJA::synchronize<RAJA::hip_synchronize>();
      alloc.deallocate(dev_table);
    }
    dev_table = static_cast<double **>(alloc.allocate(table.size()*sizeof(double*)));
    dev_table_len = table.size();
  }
  if(hipMemcpyAsync(dev_table, table.data(), table.size()*sizeof(double*),
                    hipMemcpyHostToDevice, stream) != hipSuccess ||
     hipStreamSynchronize(stream) != hipSuccess){
    KRIPKE_ABORT("sweep: copy of pointer table failed\n");
  }

  // Launch chunk c on pooled stream (c % num_streams); record its event.
  size_t offset = 0;
  if(done){ done->clear(); }
  for(size_t c = 0; c < launch.size(); ++ c){
    RAJA::resources::Hip res(num_streams > 0 ? (int)(c % num_streams) : 0);
    sweepBatchHipGDZ(data_store, launch[c], dev_table + offset, res);
    if(done){ done->push_back(res.get_event()); }
    offset += launch[c].size()*SP_NUM;
  }
  if(launched){ *launched = launch; }
  return (int)launch.size();
#else
  rest = sdoms;
  return 0;
#endif
}
