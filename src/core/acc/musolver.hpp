#ifndef __MUSOLVER_HPP__
#define __MUSOLVER_HPP__

#include <musolverDn.h>
#include "acc.hpp"
#include "core/memory.hpp"

namespace sirius {

namespace acc {

namespace cusolver {

inline void
error_message(musolverStatus_t status)
{
    switch (status) {
        case MUSOLVER_STATUS_NOT_INITIALIZED: {
            std::printf("the MUSA Runtime initialization failed\n");
            break;
        }
        case MUSOLVER_STATUS_ALLOC_FAILED: {
            std::printf("the resources could not be allocated\n");
            break;
        }
        case MUSOLVER_STATUS_ARCH_MISMATCH: {
            std::printf("the device does not support the requested compute capability\n");
            break;
        }
        case MUSOLVER_STATUS_INVALID_VALUE: {
            std::printf("An unsupported value or parameter was passed to the function\n");
            break;
        }
        case MUSOLVER_STATUS_EXECUTION_FAILED: {
            std::printf("The GPU program failed to execute.\n");
            break;
        }
        case MUSOLVER_STATUS_INTERNAL_ERROR: {
            std::printf("An internal musolver operation failed.\n");
            break;
        }
        case MUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED: {
            std::printf("The matrix type is not supported by this function.\n");
            break;
        }
        default: {
            std::printf("musolver status unknown\n");
        }
    }
}

#define CALL_CUSOLVER(func__, args__)                                                                                  \
    {                                                                                                                  \
        musolverStatus_t status;                                                                                       \
        if ((status = func__ args__) != MUSOLVER_STATUS_SUCCESS) {                                                     \
            acc::cusolver::error_message(status);                                                                      \
            char nm[1024];                                                                                             \
            gethostname(nm, 1024);                                                                                     \
            std::printf("hostname: %s\n", nm);                                                                         \
            std::printf("Error in %s at line %i of file %s\n", #func__, __LINE__, __FILE__);                           \
            acc::stack_backtrace();                                                                                    \
        }                                                                                                              \
    }

musolverDnHandle_t&
cusolver_handle();
void
create_handle();
void
destroy_handle();

template <typename T>
int
potrf(int n__, T* A__, int lda__);

template <>
inline int
potrf<float>(int n__, float* A__, int lda__)
{
    mublasFillMode_t uplo = MUBLAS_FILL_MODE_UPPER;
    int lwork{0};
    CALL_CUSOLVER(musolverDnSpotrf_bufferSize, (cusolver_handle(), uplo, n__, A__, lda__, &lwork));
    auto d_work = get_memory_pool(memory_t::device).get_unique_ptr<float>(lwork);
    int* devInfo = acc::allocate<int>(1);
    CALL_CUSOLVER(musolverDnSpotrf, (cusolver_handle(), uplo, n__, A__, lda__, d_work.get(), lwork, devInfo));
    int info_val;
    acc::copyout(&info_val, devInfo, 1);
    acc::deallocate(devInfo);
    return info_val;
}

template <>
inline int
potrf<double>(int n__, double* A__, int lda__)
{
    mublasFillMode_t uplo = MUBLAS_FILL_MODE_UPPER;
    int lwork{0};
    CALL_CUSOLVER(musolverDnDpotrf_bufferSize, (cusolver_handle(), uplo, n__, A__, lda__, &lwork));
    auto d_work = get_memory_pool(memory_t::device).get_unique_ptr<double>(lwork);
    int* devInfo = acc::allocate<int>(1);
    CALL_CUSOLVER(musolverDnDpotrf, (cusolver_handle(), uplo, n__, A__, lda__, d_work.get(), lwork, devInfo));
    int info_val;
    acc::copyout(&info_val, devInfo, 1);
    acc::deallocate(devInfo);
    return info_val;
}

template <>
inline int
potrf<std::complex<float>>(int n__, std::complex<float>* A__, int lda__)
{
    mublasFillMode_t uplo = MUBLAS_FILL_MODE_UPPER;
    int lwork{0};
    auto A_mu = reinterpret_cast<muComplex*>(A__);
    CALL_CUSOLVER(musolverDnCpotrf_bufferSize, (cusolver_handle(), uplo, n__, A_mu, lda__, &lwork));
    auto d_work = get_memory_pool(memory_t::device).get_unique_ptr<muComplex>(lwork);
    int* devInfo = acc::allocate<int>(1);
    CALL_CUSOLVER(musolverDnCpotrf, (cusolver_handle(), uplo, n__, A_mu, lda__, d_work.get(), lwork, devInfo));
    int info_val;
    acc::copyout(&info_val, devInfo, 1);
    acc::deallocate(devInfo);
    return info_val;
}

template <>
inline int
potrf<std::complex<double>>(int n__, std::complex<double>* A__, int lda__)
{
    mublasFillMode_t uplo = MUBLAS_FILL_MODE_UPPER;
    int lwork{0};
    auto A_mu = reinterpret_cast<muDoubleComplex*>(A__);
    CALL_CUSOLVER(musolverDnZpotrf_bufferSize, (cusolver_handle(), uplo, n__, A_mu, lda__, &lwork));
    auto d_work = get_memory_pool(memory_t::device).get_unique_ptr<muDoubleComplex>(lwork);
    int* devInfo = acc::allocate<int>(1);
    CALL_CUSOLVER(musolverDnZpotrf, (cusolver_handle(), uplo, n__, A_mu, lda__, d_work.get(), lwork, devInfo));
    int info_val;
    acc::copyout(&info_val, devInfo, 1);
    acc::deallocate(devInfo);
    return info_val;
}

template <typename T>
int
trtri(int n__, T* A__, int lda__);

template <>
inline int
trtri<float>(int n__, float* A__, int lda__)
{
    int* devInfo = acc::allocate<int>(1);
    CALL_CUSOLVER(musolverDnStrtri, (cusolver_handle(), MUBLAS_FILL_MODE_UPPER, MUBLAS_DIAG_NON_UNIT, n__, A__, lda__, devInfo));
    int info_val;
    acc::copyout(&info_val, devInfo, 1);
    acc::deallocate(devInfo);
    return info_val;
}

template <>
inline int
trtri<double>(int n__, double* A__, int lda__)
{
    int* devInfo = acc::allocate<int>(1);
    CALL_CUSOLVER(musolverDnDtrtri, (cusolver_handle(), MUBLAS_FILL_MODE_UPPER, MUBLAS_DIAG_NON_UNIT, n__, A__, lda__, devInfo));
    int info_val;
    acc::copyout(&info_val, devInfo, 1);
    acc::deallocate(devInfo);
    return info_val;
}

template <>
inline int
trtri<std::complex<float>>(int n__, std::complex<float>* A__, int lda__)
{
    auto A_mu = reinterpret_cast<muComplex*>(A__);
    int* devInfo = acc::allocate<int>(1);
    CALL_CUSOLVER(musolverDnCtrtri, (cusolver_handle(), MUBLAS_FILL_MODE_UPPER, MUBLAS_DIAG_NON_UNIT, n__, A_mu, lda__, devInfo));
    int info_val;
    acc::copyout(&info_val, devInfo, 1);
    acc::deallocate(devInfo);
    return info_val;
}

template <>
inline int
trtri<std::complex<double>>(int n__, std::complex<double>* A__, int lda__)
{
    auto A_mu = reinterpret_cast<muDoubleComplex*>(A__);
    int* devInfo = acc::allocate<int>(1);
    CALL_CUSOLVER(musolverDnZtrtri, (cusolver_handle(), MUBLAS_FILL_MODE_UPPER, MUBLAS_DIAG_NON_UNIT, n__, A_mu, lda__, devInfo));
    int info_val;
    acc::copyout(&info_val, devInfo, 1);
    acc::deallocate(devInfo);
    return info_val;
}

} // namespace cusolver

} // namespace acc

} // namespace sirius

#endif
