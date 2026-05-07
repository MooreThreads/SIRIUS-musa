#ifdef SIRIUS_MUSA
#include "musolver.hpp"

namespace sirius {
namespace acc {
namespace cusolver {

musolverDnHandle_t&
cusolver_handle()
{
    static musolverDnHandle_t handle;
    return handle;
}

void
create_handle()
{
    CALL_CUSOLVER(musolverDnCreate, (&cusolver_handle()));
}

void
destroy_handle()
{
    CALL_CUSOLVER(musolverDnDestroy, (cusolver_handle()));
}

} // namespace cusolver
} // namespace acc
} // namespace sirius

#endif
