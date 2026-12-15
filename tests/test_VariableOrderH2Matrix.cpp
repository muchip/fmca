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
#include <FMCA/src/util/Tictoc.h>

#include <FMCA/H2Matrix>
#include <FMCA/Kernel>

#define NPTS 100000
#define DIM 2

using Interpolator = FMCA::TotalDegreeInterpolator;
using Moments = FMCA::VariableOrderNystromMoments<Interpolator>;
using MatrixEvaluator =
    FMCA::unsymmetricVariableOrderNystromEvaluator<Moments,
                                                   FMCA::CovarianceKernel>;
using H2ClusterTree = FMCA::VariableOrderH2ClusterTree<FMCA::KDTree>;
using H2Matrix = FMCA::H2Matrix<H2ClusterTree>;

int main() {
  FMCA::Tictoc T;
  const FMCA::CovarianceKernel function("EXPONENTIAL", 2.);
  const FMCA::Scalar eta = 0.5;
  std::cout
      << "Cluster splitter:             "
      << FMCA::internal::traits<FMCA::ClusterTree>::Splitter::splitterName()
      << std::endl;
  std::cout << "eta:                          " << eta << std::endl;
  std::cout << std::string(60, '-') << std::endl;
  for (FMCA::Index npts = 100; npts <= NPTS; npts *= 2) {
    std::cout << "M:                            " << 2 * npts << std::endl;
    std::cout << "N:                            " << npts << std::endl;
    const FMCA::Matrix Pr =
        0.5 * FMCA::Matrix::Random(DIM, 2 * npts).array() + 0.5;
    const FMCA::Matrix Pc = 0.5 * FMCA::Matrix::Random(DIM, npts).array() + 0.5;

    FMCA::ClusterTree rct(Pr, 2);
    FMCA::ClusterTree cct(Pc, 2);

    FMCA::Index rmaxlevel = 0;
    for (const auto &node : rct)
      rmaxlevel = rmaxlevel > node.level() ? rmaxlevel : node.level();
    std::cout << "maximum row tree level:       " << rmaxlevel << std::endl;
    FMCA::Index cmaxlevel = 0;
    for (const auto &node : cct)
      cmaxlevel = cmaxlevel > node.level() ? cmaxlevel : node.level();
    std::cout << "maximum col tree level:       " << cmaxlevel << std::endl;
    const FMCA::Index maxlevel = cmaxlevel > rmaxlevel ? cmaxlevel : rmaxlevel;
    FMCA::iVector degs(maxlevel + 1);
    for (FMCA::Index i = 0; i <= maxlevel; ++i)
      degs(i) = std::floor(FMCA::Scalar(maxlevel - i) / DIM);

    const Moments momr(Pr, degs);
    const Moments momc(Pc, degs);
    T.tic();
    H2ClusterTree ctr(momr, std::move(rct));
    H2ClusterTree ctc(momc, std::move(cct));
    T.toc("H2 cluster tree:             ");
    FMCA::internal::compute_variable_order_cluster_bases_impl::
        check_transfer_matrices(ctr, momr);
    FMCA::internal::compute_variable_order_cluster_bases_impl::
        check_transfer_matrices(ctc, momc);
    const MatrixEvaluator mat_eval(momr, momc, function);
    T.tic();
    H2Matrix hmat;
    hmat.computePattern(ctr, ctc, eta);
    T.toc("H2 matrix:                   ");
    hmat.statistics();
    {
      FMCA::Matrix X(npts, 10), Y1(2 * npts, 10), Y2(2 * npts, 10);
      X.setZero();
      X.setZero();
      for (auto i = 0; i < 10; ++i) {
        FMCA::Index index = rand() % Pc.cols();
        FMCA::Vector col = function.eval(Pr, Pc.col(ctc.indices()[index]));
        Y1.col(i) = col(
            Eigen::Map<const FMCA::iVector>(ctr.indices(), ctr.block_size()));
        X(index, i) = 1;
      }
      T.tic();
      Y2 = hmat.action(mat_eval, X);
      FMCA::Scalar err = (Y1 - Y2).norm() / Y1.norm();
      std::cout << "compression error:            " << err << std::endl;
    }
    std::cout << std::string(60, '-') << std::endl;
  }
  return 0;
}
