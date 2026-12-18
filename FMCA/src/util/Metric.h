// This file is part of FMCA, the Fast Multiresolution Covariance Analysis
// package.
//
// Copyright (c) 2026, Michael Multerer
//
// All rights reserved.
//
// This source code is subject to the GNU Affero General Public License v3.0
// license and without any warranty, see <https://github.com/muchip/FMCA>
// for further information.
//
#ifndef FMCA_UTIL_METRIC_H_
#define FMCA_UTIL_METRIC_H_

#include "Macros.h"
namespace FMCA {
namespace Metric {

/**
 *  \brief Euclidean metric. Exposes d(x,y)=\|x-y\|_2 and s(x,y)=d(x,y)^2.
 **/
struct Euclidean {
  template <typename Derived, typename otherDerived>
  static Scalar s(const MatrixBase<Derived> &x,
                  const MatrixBase<otherDerived> &y) {
    return (x - y).squaredNorm();
  }
  template <typename Derived, typename otherDerived>
  static Scalar d(const MatrixBase<Derived> &x,
                  const MatrixBase<otherDerived> &y) {
    return (x - y).norm();
  }
};

/**
 *  \brief Anisotropic euclidean metric. Exposes d(x,y)=\|\sqrt(A)(x-y)\|_2 and
 *         s(x,y)=d(x,y)^2. (not stateless)
 **/
struct AnisotropicEuclidean {
  AnisotropicEuclidean() {}
  explicit AnisotropicEuclidean(const Matrix &A) : A_(A) {}
  template <typename Derived, typename otherDerived>
  Scalar s(const MatrixBase<Derived> &x,
           const MatrixBase<otherDerived> &y) const {
    const Vector diff = x - y;
    return diff.dot(A_ * diff);
  }
  template <typename Derived, typename otherDerived>
  Scalar d(const MatrixBase<Derived> &x,
           const MatrixBase<otherDerived> &y) const {
    return std::sqrt(s(x, y));
  }
  Matrix A_;
};

/**
 *  \brief geodesic distance on the unit sphere d = acos(x^Ty) and
 *         s(x,y)=d(x,y)^2.
 *  **/
struct GeodesicSphere {
  template <typename Derived, typename otherDerived>
  static Scalar d(const MatrixBase<Derived> &x,
                  const MatrixBase<otherDerived> &y) {
    const Scalar clamped_dot = std::min(1., std::max(-1., x.dot(y)));
    return std::acos(clamped_dot);
  }
  template <typename Derived, typename otherDerived>
  static Scalar s(const MatrixBase<Derived> &x,
                  const MatrixBase<otherDerived> &y) {
    const Scalar dist = d(x, y);
    return dist * dist;
  }
};

/**
 *  \brief geodesic distance on the unit circle in terms of the angle,
 *         i.e., for parameters x,y from an interval of length 2pi it is
 *         d(x,y) = min(|x-y|, 2pi-|x-y|) = acos(cos(x-y)), s(x,y)=d(x,y)^2.
 **/
struct GeodesicCircle {
  template <typename Derived, typename otherDerived>
  static Scalar d(const MatrixBase<Derived> &x,
                  const MatrixBase<otherDerived> &y) {
    const Scalar r = std::abs(x(0) - y(0));
    return r < FMCA_PI ? r : 2. * FMCA_PI - r;
  }
  template <typename Derived, typename otherDerived>
  static Scalar s(const MatrixBase<Derived> &x,
                  const MatrixBase<otherDerived> &y) {
    const Scalar dist = d(x, y);
    return dist * dist;
  }
};

}  // namespace Metric
}  // namespace FMCA

#endif
