/*************************************************************************
 * See LICENSE.txt for license information
 ************************************************************************/
#pragma once

#include <cstddef>
#include <functional>

// One group per benchmark host thread. The reduction must include every
// participant, even on setup failure. Only the benchmark thread calls it.
using CongestionMax = std::function<long long(long long)>;
int startCongestion(int proc, int thread, int nGpus, const int* gpus, bool leader, CongestionMax maximum);
int stopCongestion(int result);
void congestionPhase(const char* phase, bool previousCase = false);
void beginCongestionSample();
void endCongestionSample();
void reportCongestionSample(size_t bytes, size_t actual, int inPlace, double latencyUs, int type, int op, int root);

#ifdef MPI_SUPPORT
#include <mpi.h>
// Standalone MPI harnesses have one GPU per process and no threadArgs.
inline void startMpiCongestion(int rank, int device) {
  int rc = startCongestion(rank, 0, 1, &device, rank == 0, [](long long value) {
    if (MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD) != MPI_SUCCESS)
      MPI_Abort(MPI_COMM_WORLD, 1);
    return value;
  });
  if (rc) MPI_Abort(MPI_COMM_WORLD, rc);
}
inline void stopMpiCongestion() {
  int rc = stopCongestion(0);
  if (rc) MPI_Abort(MPI_COMM_WORLD, rc);
}
#endif
