// This file is part of FMCA, the Fast Multiresolution Covariance Analysis
// package.
//
// Copyright (c) 2022, Michael Multerer
//
// All rights reserved.
//
// This source code is subject to the GNU Affero General Public License v3.0
// license and without any warranty, see <https://github.com/muchip/FMCA>
// for further information.
//
#ifndef FMCA_H2MATRIX_COMPUTEVARIABLEORDERCLUSTERBASESIMPL_H_
#define FMCA_H2MATRIX_COMPUTEVARIABLEORDERCLUSTERBASESIMPL_H_

namespace FMCA {
namespace internal {

/**
 * \ingroup internal
 * \brief Removed the type checker here as this is in any case an internal
 *        method. This way, we can reuse it for the H2SampletTree. At the
 *        moment there is no more elegant solution to avoid the diamond
 *        when inheriting from H2ClusterTreeBase and SampletTreeBase
 **/
struct compute_variable_order_cluster_bases_impl {
  compute_variable_order_cluster_bases_impl() {}

  template <typename Derived, typename Moments>
  static void compute(TreeBase<Derived> &CT, const Moments &mom) {
    Derived &H2T = CT.derived();
    H2T.V().resize(0, 0);
    H2T.Es().clear();

    if (H2T.nSons()) {
      for (auto i = 0; i < H2T.nSons(); ++i) compute(H2T.sons(i), mom);
      // compute transfer matrices
      const Matrix &Xi_dad = mom.interp(H2T.level()).Xi();
      const Vector inv_scale =
          (H2T.bb().col(2).array().cwiseAbs() > 100 * FMCA_ZERO_TOLERANCE)
              .select(1.0 / H2T.bb().col(2).array(), 0.0);
      for (auto i = 0; i < H2T.nSons(); ++i) {
        const Matrix &Xi_son = mom.interp(H2T.sons(i).level()).Xi();
        Matrix E(Xi_dad.cols(), Xi_son.cols());
        E.setZero();
        if (H2T.sons(i).block_size())
          for (auto j = 0; j < E.cols(); ++j)
            E.col(j) =
                mom.interp(H2T.level())
                    .evalPolynomials(
                        inv_scale.asDiagonal() *
                        (Xi_son.col(j).cwiseProduct(H2T.sons(i).bb().col(2)) +
                         (H2T.sons(i).bb().col(0) - H2T.bb().col(0))));
        E = E * mom.interp(H2T.sons(i).level()).invV().transpose();
        H2T.Es().emplace_back(std::move(E));
      }
    } else
      // compute leaf bases
      H2T.V() = mom.moment_matrix(H2T);

    return;
  }
  //////////////////////////////////////////////////////////////////////////////
  template <typename Derived, typename Moments>
  static int check_transfer_matrices(TreeBase<Derived> &CT,
                                     const Moments &mom) {
    Derived &H2T = CT.derived();
    if (H2T.nSons()) {
      // check transfer matrices of sons first
      for (auto i = 0; i < H2T.nSons(); ++i)
        check_transfer_matrices(H2T.sons(i), mom);
      // now check own transfer matrices using the moment matrices of the sons
      const Matrix V = mom.moment_matrix(H2T);
      const auto &idcs_dad = mom.interp(H2T.level()).idcs().index_set();
      Index offset = 0;
      for (auto i = 0; i < H2T.nSons(); ++i)
        if (H2T.sons(i).block_size()) {
          const auto &idcs_son =
              mom.interp(H2T.sons(i).level()).idcs().index_set();
          const Matrix EV = H2T.Es()[i] * mom.moment_matrix(H2T.sons(i));
          Scalar err = 0;
          Scalar nrm = 0;
          Index k = 0;
          for (const auto &it : idcs_dad) {
            if (idcs_son.find(it) != idcs_son.end()) {
              err +=
                  (V.block(k, offset, 1, EV.cols()) - EV.row(k)).squaredNorm();
              nrm += V.block(k, offset, 1, EV.cols()).squaredNorm();
            }
            ++k;
          }
          offset += H2T.sons(i).block_size();
          nrm = sqrt(err / nrm);
          if (nrm >= 1e-13) std::cout << nrm << std::endl;
        }
    }
    return 0;
  }
};

}  // namespace internal

}  // namespace FMCA

#endif
